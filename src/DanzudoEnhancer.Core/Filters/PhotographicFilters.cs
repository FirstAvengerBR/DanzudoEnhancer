using System;
using System.Collections.Concurrent;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Configuration;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Filters;

/// <summary>
/// High-performance, leak-free photographic and restoration filters with calibrated color science.
/// All per-pixel passes use parallel unsafe row pointers with Step() stride handling.
/// </summary>
public static class PhotographicFilters
{
    private static readonly ConcurrentDictionary<int, byte[]> GammaLutCache = new();

    /// <summary>
    /// Native-resolution bilateral denoise with continuous strength scaling and edge preservation.
    /// </summary>
    public static Mat ApplyDenoise(Mat src, double strength = 0.10)
    {
        if (src.Empty() || strength <= 0.0)
            return src.Clone();

        strength = Math.Clamp(strength, 0.0, 1.0);
        Mat bgr = FilterMatHelper.EnsureBgr8(src, out bool disposeBgr);

        try
        {
            // Continuous parameters starting smoothly from 0 without destructive downscaling
            int d = strength > 0.45 ? 7 : 5;
            double sigmaColor = Math.Max(1.0, strength * 68.0);
            double sigmaSpace = 4.0 + (strength * 24.0);

            using Mat filtered = new Mat();
            Cv2.BilateralFilter(bgr, filtered, d, sigmaColor, sigmaSpace);

            // Smooth blend so very low strength values remain continuous near 0
            double blend = Math.Clamp(strength * 1.4, 0.0, 1.0);
            Mat dst = new Mat();
            Cv2.AddWeighted(filtered, blend, bgr, 1.0 - blend, 0.0, dst);
            return dst;
        }
        finally
        {
            if (disposeBgr) bgr.Dispose();
        }
    }

    /// <summary>
    /// Luminance-only (YCrCb) edge-aware unsharp mask with flat-region noise suppression and anti-halo overshoot clamping.
    /// </summary>
    public static Mat ApplySharpen(Mat src, double amount = 0.35, double edgeThreshold = 10.0)
    {
        if (src.Empty() || amount <= 0.0)
            return src.Clone();

        amount = Math.Clamp(amount, 0.0, 1.5);
        Mat bgr = FilterMatHelper.EnsureBgr8(src, out bool disposeBgr);

        try
        {
            int h = bgr.Height;
            int w = bgr.Width;

            using Mat ycrcb = new Mat();
            Cv2.CvtColor(bgr, ycrcb, ColorConversionCodes.BGR2YCrCb);

            Mat[]? channels = null;
            try
            {
                channels = Cv2.Split(ycrcb);
                Mat yChan = channels[0];

                using Mat yBlur = new Mat();
                Cv2.GaussianBlur(yChan, yBlur, new Size(0, 0), 1.15);

                using Mat yOut = new Mat(h, w, MatType.CV_8UC1);

                IntPtr yPtr = yChan.Data;
                long yStep = yChan.Step();
                IntPtr bPtr = yBlur.Data;
                long bStep = yBlur.Step();
                IntPtr outPtr = yOut.Data;
                long outStep = yOut.Step();

                float amt = (float)amount;
                float thresh = (float)Math.Max(1.0, edgeThreshold);
                float maxHalo = 22.0f + (18.0f * amt); // caps extreme bright/dark ringing

                Parallel.For(0, h, y =>
                {
                    unsafe
                    {
                        byte* sRow = (byte*)yPtr.ToPointer() + y * yStep;
                        byte* blRow = (byte*)bPtr.ToPointer() + y * bStep;
                        byte* dRow = (byte*)outPtr.ToPointer() + y * outStep;

                        for (int x = 0; x < w; x++)
                        {
                            float orig = sRow[x];
                            float diff = orig - blRow[x];
                            float absDiff = MathF.Abs(diff);

                            // Smoothly suppress noise in flat regions (< threshold)
                            float noiseGate = Math.Clamp((absDiff - (thresh * 0.25f)) / thresh, 0f, 1f);
                            // Soft-clip extreme edge deltas to prevent ringing halos
                            float delta = diff * amt * noiseGate;
                            float softDelta = maxHalo * MathF.Tanh(delta / maxHalo);

                            dRow[x] = (byte)Math.Clamp(orig + softDelta, 0f, 255f);
                        }
                    }
                });

                yOut.CopyTo(channels[0]);

                using Mat merged = new Mat();
                Cv2.Merge(channels, merged);

                Mat dst = new Mat();
                Cv2.CvtColor(merged, dst, ColorConversionCodes.YCrCb2BGR);
                return dst;
            }
            finally
            {
                FilterMatHelper.DisposeAll(channels);
            }
        }
        finally
        {
            if (disposeBgr) bgr.Dispose();
        }
    }

    /// <summary>
    /// Safe Drago tone mapping with NaN protection and hue-preserving highlight rolloff.
    /// </summary>
    public static Mat ApplyTonemap(Mat src, double strength = 0.15)
    {
        if (src.Empty() || strength <= 0.0)
            return src.Clone();

        strength = Math.Clamp(strength, 0.0, 1.0);
        Mat bgr = FilterMatHelper.EnsureBgr8(src, out bool disposeBgr);

        try
        {
            int h = bgr.Height;
            int w = bgr.Width;

            // Avoid NaN in OpenCV TonemapDrago when image is completely black
            Cv2.MinMaxLoc(bgr.Reshape(1), out _, out double maxPixelVal);
            if (maxPixelVal < 1.0)
                return bgr.Clone();

            using Mat srcFloat = new Mat();
            bgr.ConvertTo(srcFloat, MatType.CV_32FC3, 1.0 / 255.0);

            // Convert approximate sRGB to linear light before Drago HDR tone mapping
            using Mat linear = new Mat();
            Cv2.Pow(srcFloat, 2.2, linear);

            using var tonemap = TonemapDrago.Create(gamma: 2.2f, saturation: 1.0f, bias: 0.85f);
            using Mat mapped = new Mat();
            tonemap.Process(linear, mapped);

            Mat dst = new Mat(h, w, MatType.CV_8UC3);

            IntPtr origPtr = srcFloat.Data;
            long origStep = srcFloat.Step();
            IntPtr mapPtr = mapped.Data;
            long mapStep = mapped.Step();
            IntPtr dstPtr = dst.Data;
            long dstStep = dst.Step();

            float strF = (float)strength;
            float invStr = 1.0f - strF;

            Parallel.For(0, h, y =>
            {
                unsafe
                {
                    float* oRow = (float*)((byte*)origPtr.ToPointer() + y * origStep);
                    float* mRow = (float*)((byte*)mapPtr.ToPointer() + y * mapStep);
                    byte* dRow = (byte*)dstPtr.ToPointer() + y * dstStep;

                    for (int x = 0; x < w; x++)
                    {
                        int fIdx = x * 3;
                        float oB = oRow[fIdx];
                        float oG = oRow[fIdx + 1];
                        float oR = oRow[fIdx + 2];

                        float mB = mRow[fIdx];
                        float mG = mRow[fIdx + 1];
                        float mR = mRow[fIdx + 2];

                        if (!float.IsFinite(mB)) mB = oB;
                        if (!float.IsFinite(mG)) mG = oG;
                        if (!float.IsFinite(mR)) mR = oR;

                        mB = Math.Clamp(mB, 0f, 1f);
                        mG = Math.Clamp(mG, 0f, 1f);
                        mR = Math.Clamp(mR, 0f, 1f);

                        // Hue-preserving highlight rolloff (scales all 3 channels proportionally)
                        float luma = 0.0722f * mB + 0.7152f * mG + 0.2126f * mR;
                        if (luma > 0.80f)
                        {
                            float excess = luma - 0.80f;
                            float targetLuma = 0.80f + (excess / (1.0f + excess * 2.5f));
                            float ratio = targetLuma / Math.Max(luma, 1e-5f);
                            mB *= ratio;
                            mG *= ratio;
                            mR *= ratio;
                        }

                        float fB = (oB * invStr + mB * strF) * 255f;
                        float fG = (oG * invStr + mG * strF) * 255f;
                        float fR = (oR * invStr + mR * strF) * 255f;

                        dRow[fIdx] = (byte)Math.Clamp(fB, 0f, 255f);
                        dRow[fIdx + 1] = (byte)Math.Clamp(fG, 0f, 255f);
                        dRow[fIdx + 2] = (byte)Math.Clamp(fR, 0f, 255f);
                    }
                }
            });

            return dst;
        }
        finally
        {
            if (disposeBgr) bgr.Dispose();
        }
    }

    /// <summary>
    /// Continuous local clarity / mid-frequency microcontrast enhancement.
    /// </summary>
    public static Mat ApplyClarity(Mat src, double strength = 0.20)
    {
        if (src.Empty() || strength <= 0.0)
            return src.Clone();

        strength = Math.Clamp(strength, 0.0, 1.0);
        Mat bgr = FilterMatHelper.EnsureBgr8(src, out bool disposeBgr);

        try
        {
            using Mat srcFloat = new Mat();
            bgr.ConvertTo(srcFloat, MatType.CV_32FC3, 1.0 / 255.0);

            using Mat blur = new Mat();
            Cv2.GaussianBlur(srcFloat, blur, new Size(0, 0), 4.0);

            using Mat detail = new Mat();
            Cv2.Subtract(srcFloat, blur, detail);

            using Mat enhanced = new Mat();
            double factor = strength * 1.8; // continuous from 0.0
            Cv2.AddWeighted(detail, factor, srcFloat, 1.0, 0.0, enhanced);

            Mat dst = new Mat();
            enhanced.ConvertTo(dst, MatType.CV_8UC3, 255.0);
            return dst;
        }
        finally
        {
            if (disposeBgr) bgr.Dispose();
        }
    }

    /// <summary>
    /// Color correction via CLAHE on the L channel in LAB color space.
    /// </summary>
    public static Mat ApplyColorCorrection(Mat src, double strength = 0.22)
    {
        if (src.Empty() || strength <= 0.0)
            return src.Clone();

        strength = Math.Clamp(strength, 0.0, 1.0);
        Mat bgr = FilterMatHelper.EnsureBgr8(src, out bool disposeBgr);

        try
        {
            using Mat lab = new Mat();
            Cv2.CvtColor(bgr, lab, ColorConversionCodes.BGR2Lab);

            Mat[]? labChannels = null;
            try
            {
                labChannels = Cv2.Split(lab);
                using var clahe = Cv2.CreateCLAHE(clipLimit: 2.0, tileGridSize: new Size(8, 8));
                using Mat claheL = new Mat();
                clahe.Apply(labChannels[0], claheL);

                using Mat blendedL = new Mat();
                Cv2.AddWeighted(claheL, strength, labChannels[0], 1.0 - strength, 0, blendedL);
                blendedL.CopyTo(labChannels[0]);

                using Mat mergedLab = new Mat();
                Cv2.Merge(labChannels, mergedLab);

                Mat dst = new Mat();
                Cv2.CvtColor(mergedLab, dst, ColorConversionCodes.Lab2BGR);
                return dst;
            }
            finally
            {
                FilterMatHelper.DisposeAll(labChannels);
            }
        }
        finally
        {
            if (disposeBgr) bgr.Dispose();
        }
    }

    /// <summary>
    /// Zero-leak, single-pass parallel White Balance adjustment (Temperature &amp; Tint).
    /// </summary>
    public static Mat ApplyWhiteBalance(Mat src, double temperature = 0.0, double tint = 0.0)
    {
        if (src.Empty() || (Math.Abs(temperature) < 1e-4 && Math.Abs(tint) < 1e-4))
            return src.Clone();

        Mat bgr = FilterMatHelper.EnsureBgr8(src, out bool disposeBgr);

        try
        {
            int h = bgr.Height;
            int w = bgr.Width;

            float tempF = (float)Math.Clamp(temperature, -1.0, 1.0);
            float tintF = (float)Math.Clamp(tint, -1.0, 1.0);

            float rMult = 1.0f + (tempF * 0.18f);
            float bMult = 1.0f - (tempF * 0.18f);
            float gMult = 1.0f + (tintF * 0.15f);

            Mat dst = new Mat(h, w, MatType.CV_8UC3);

            IntPtr srcPtr = bgr.Data;
            long srcStep = bgr.Step();
            IntPtr dstPtr = dst.Data;
            long dstStep = dst.Step();

            Parallel.For(0, h, y =>
            {
                unsafe
                {
                    byte* sRow = (byte*)srcPtr.ToPointer() + y * srcStep;
                    byte* dRow = (byte*)dstPtr.ToPointer() + y * dstStep;

                    for (int x = 0; x < w; x++)
                    {
                        int idx = x * 3;
                        dRow[idx] = (byte)Math.Clamp(sRow[idx] * bMult, 0f, 255f);
                        dRow[idx + 1] = (byte)Math.Clamp(sRow[idx + 1] * gMult, 0f, 255f);
                        dRow[idx + 2] = (byte)Math.Clamp(sRow[idx + 2] * rMult, 0f, 255f);
                    }
                }
            });

            return dst;
        }
        finally
        {
            if (disposeBgr) bgr.Dispose();
        }
    }

    /// <summary>
    /// Global look adjustments: thread-safe Gamma LUT, neutral-safe Vibrance &amp; Saturation in HSV, Centered Contrast.
    /// </summary>
    public static Mat ApplyLookAdjustments(
        Mat src,
        double gamma = 1.0,
        double saturation = 1.0,
        double contrast = 1.0,
        double vibrance = 0.0)
    {
        if (src.Empty())
            return src.Clone();

        Mat bgr = FilterMatHelper.EnsureBgr8(src, out bool disposeBgr);
        Mat current = bgr.Clone();

        try
        {
            // 1. Gamma via thread-safe cached LUT
            if (Math.Abs(gamma - 1.0) > 1e-4)
            {
                byte[] lut = GetOrCreateGammaLut(gamma);
                using Mat lutMat = new Mat(1, 256, MatType.CV_8UC1);
                Marshal.Copy(lut, 0, lutMat.Data, 256);

                Mat gammaApplied = new Mat();
                Cv2.LUT(current, lutMat, gammaApplied);
                current.Dispose();
                current = gammaApplied;
            }

            // 2. Saturation & neutral-safe Vibrance in HSV (parallel unsafe pointer pass)
            if (Math.Abs(saturation - 1.0) > 1e-4 || Math.Abs(vibrance) > 1e-4)
            {
                using Mat hsv = new Mat();
                Cv2.CvtColor(current, hsv, ColorConversionCodes.BGR2HSV);

                int h = hsv.Height;
                int w = hsv.Width;
                float satFactor = (float)Math.Clamp(saturation, 0.0, 2.5);
                float vibFactor = (float)Math.Clamp(vibrance, -1.0, 1.0);

                IntPtr hsvPtr = hsv.Data;
                long hsvStep = hsv.Step();

                Parallel.For(0, h, y =>
                {
                    unsafe
                    {
                        byte* row = (byte*)hsvPtr.ToPointer() + y * hsvStep;
                        for (int x = 0; x < w; x++)
                        {
                            int sIdx = x * 3 + 1;
                            float s = row[sIdx] / 255.0f;

                            // Protect true neutral grays/whites (s near 0) from false color tinting
                            float neutralGuard = Math.Clamp(s / 0.08f, 0f, 1f);
                            float vibWeight = MathF.Pow(1.0f - s, 1.5f) * neutralGuard;

                            float sNew = (s * satFactor) + (vibFactor * 0.35f * vibWeight);
                            row[sIdx] = (byte)Math.Clamp(MathF.Round(sNew * 255.0f), 0f, 255f);
                        }
                    }
                });

                Mat bgrFromHsv = new Mat();
                Cv2.CvtColor(hsv, bgrFromHsv, ColorConversionCodes.HSV2BGR);
                current.Dispose();
                current = bgrFromHsv;
            }

            // 3. Centered Contrast
            if (Math.Abs(contrast - 1.0) > 1e-4)
            {
                double clampedContrast = Math.Clamp(contrast, 0.2, 2.5);
                double offset = 127.5 * (1.0 - clampedContrast);
                Mat contrastApplied = new Mat();
                current.ConvertTo(contrastApplied, MatType.CV_8UC3, clampedContrast, offset);

                current.Dispose();
                current = contrastApplied;
            }

            return current;
        }
        catch
        {
            current.Dispose();
            throw;
        }
        finally
        {
            if (disposeBgr) bgr.Dispose();
        }
    }

    /// <summary>
    /// Organic midtone-weighted monochrome film grain synthesis (avoids overly plastic post-upscale surfaces).
    /// </summary>
    public static Mat ApplyFilmGrain(Mat src, double strength = 0.08, int seed = 42)
    {
        if (src.Empty() || strength <= 0.0)
            return src.Clone();

        strength = Math.Clamp(strength, 0.0, 1.0);
        Mat bgr = FilterMatHelper.EnsureBgr8(src, out bool disposeBgr);

        try
        {
            int h = bgr.Height;
            int w = bgr.Width;

            // Deterministic zero-mean Gaussian noise smoothed slightly to emulate film silver halides
            using Mat noise = new Mat(h, w, MatType.CV_32FC1);
            long nStep = noise.Step();
            IntPtr nPtr = noise.Data;

            Parallel.For(0, h, y =>
            {
                var rng = new Random(HashCode.Combine(seed, y));
                unsafe
                {
                    float* nRow = (float*)((byte*)nPtr.ToPointer() + y * nStep);
                    for (int x = 0; x < w; x++)
                    {
                        // Approximate Gaussian via Irwin-Hall (sum of 3 uniforms centered at 0)
                        float g = (float)((rng.NextDouble() + rng.NextDouble() + rng.NextDouble()) - 1.5);
                        nRow[x] = g;
                    }
                }
            });

            using Mat softNoise = new Mat();
            Cv2.GaussianBlur(noise, softNoise, new Size(3, 3), 0.65);

            Mat dst = new Mat(h, w, MatType.CV_8UC3);
            IntPtr sPtr = bgr.Data;
            long sStep = bgr.Step();
            IntPtr snPtr = softNoise.Data;
            long snStep = softNoise.Step();
            IntPtr dPtr = dst.Data;
            long dStep = dst.Step();

            float amp = (float)(strength * 42.0);

            Parallel.For(0, h, y =>
            {
                unsafe
                {
                    byte* sRow = (byte*)sPtr.ToPointer() + y * sStep;
                    float* gnRow = (float*)((byte*)snPtr.ToPointer() + y * snStep);
                    byte* dRow = (byte*)dPtr.ToPointer() + y * dStep;

                    for (int x = 0; x < w; x++)
                    {
                        int idx = x * 3;
                        float b = sRow[idx];
                        float g = sRow[idx + 1];
                        float r = sRow[idx + 2];

                        // Peak grain in midtones, gently roll off in deep shadows & pure highlights
                        float luma = (0.0722f * b + 0.7152f * g + 0.2126f * r) / 255.0f;
                        float midWeight = 0.25f + 0.75f * (4.0f * luma * (1.0f - luma));
                        float delta = gnRow[x] * amp * midWeight;

                        dRow[idx] = (byte)Math.Clamp(b + delta, 0f, 255f);
                        dRow[idx + 1] = (byte)Math.Clamp(g + delta, 0f, 255f);
                        dRow[idx + 2] = (byte)Math.Clamp(r + delta, 0f, 255f);
                    }
                }
            });

            return dst;
        }
        finally
        {
            if (disposeBgr) bgr.Dispose();
        }
    }

    /// <summary>
    /// Single-pass parallel optical lens vignette simulation (zero intermediate mask allocation).
    /// </summary>
    public static Mat ApplyVignette(Mat src, double strength = 0.20)
    {
        if (src.Empty() || strength <= 0.0)
            return src.Clone();

        strength = Math.Clamp(strength, 0.0, 1.0);
        Mat bgr = FilterMatHelper.EnsureBgr8(src, out bool disposeBgr);

        try
        {
            int h = bgr.Height;
            int w = bgr.Width;
            Mat dst = new Mat(h, w, MatType.CV_8UC3);

            float cx = w * 0.5f;
            float cy = h * 0.5f;
            float invCx = cx > 0 ? 1.0f / cx : 0f;
            float invCy = cy > 0 ? 1.0f / cy : 0f;
            float strF = (float)strength;

            IntPtr srcPtr = bgr.Data;
            long srcStep = bgr.Step();
            IntPtr dstPtr = dst.Data;
            long dstStep = dst.Step();

            Parallel.For(0, h, y =>
            {
                float dy = (y - cy) * invCy;
                float dy2 = dy * dy;

                unsafe
                {
                    byte* sRow = (byte*)srcPtr.ToPointer() + y * srcStep;
                    byte* dRow = (byte*)dstPtr.ToPointer() + y * dstStep;

                    for (int x = 0; x < w; x++)
                    {
                        float dx = (x - cx) * invCx;
                        float dist2 = (dx * dx + dy2) * 0.5f; // normalized [0..1]
                        float falloff = Math.Clamp(1.0f - (strF * dist2), 0f, 1f);

                        int idx = x * 3;
                        dRow[idx] = (byte)(sRow[idx] * falloff);
                        dRow[idx + 1] = (byte)(sRow[idx + 1] * falloff);
                        dRow[idx + 2] = (byte)(sRow[idx + 2] * falloff);
                    }
                }
            });

            return dst;
        }
        finally
        {
            if (disposeBgr) bgr.Dispose();
        }
    }

    /// <summary>
    /// Fast face enhancement fallback via Haar Cascades + feathered elliptical blending when neural models are unavailable.
    /// </summary>
    public static Mat ApplyFaceEnhanceFallback(Mat src, double strength = 0.50, AssetPaths? assetPaths = null)
    {
        if (src.Empty() || strength <= 0.0)
            return src.Clone();

        Mat bgr = FilterMatHelper.EnsureBgr8(src, out bool disposeBgr);
        Mat dst = bgr.Clone();

        try
        {
            var paths = assetPaths ?? AssetPaths.Default;
            string? cascadePath = paths.FindModelFile("face", "haarcascade_frontalface_default.xml");
            if (string.IsNullOrEmpty(cascadePath) || !File.Exists(cascadePath))
                return dst;

            using Mat gray = new Mat();
            Cv2.CvtColor(bgr, gray, ColorConversionCodes.BGR2GRAY);

            using var cascade = new CascadeClassifier();
            if (!cascade.Load(cascadePath))
                return dst;

            Rect[] faces = cascade.DetectMultiScale(gray, 1.1, 4, HaarDetectionTypes.ScaleImage, new Size(32, 32));
            float alphaMax = (float)(0.30 + 0.40 * Math.Clamp(strength, 0.0, 1.0));

            foreach (var face in faces)
            {
                int x0 = Math.Max(0, face.X - (int)(0.10 * face.Width));
                int y0 = Math.Max(0, face.Y - (int)(0.12 * face.Height));
                int x1 = Math.Min(dst.Width, face.X + face.Width + (int)(0.10 * face.Width));
                int y1 = Math.Min(dst.Height, face.Y + face.Height + (int)(0.12 * face.Height));
                int rw = x1 - x0;
                int rh = y1 - y0;
                if (rw < 16 || rh < 16) continue;

                Rect roiRect = new Rect(x0, y0, rw, rh);
                using Mat roi = new Mat(dst, roiRect);
                using Mat enhanced = ApplyColorCorrection(roi, 0.35);
                using Mat sharpened = ApplySharpen(enhanced, 0.35);

                // Feathered elliptical mask to avoid visible rectangular seams
                using Mat mask = new Mat(rh, rw, MatType.CV_32FC1, Scalar.All(0));
                Cv2.Ellipse(mask, new Point(rw / 2, rh / 2), new Size((int)(rw * 0.42), (int)(rh * 0.44)), 0, 0, 360, Scalar.All(1.0), -1);
                Cv2.GaussianBlur(mask, mask, new Size(0, 0), Math.Max(3.0, Math.Min(rw, rh) * 0.08));

                IntPtr roiPtr = roi.Data;
                long roiStep = roi.Step();
                IntPtr shpPtr = sharpened.Data;
                long shpStep = sharpened.Step();
                IntPtr mskPtr = mask.Data;
                long mskStep = mask.Step();

                unsafe
                {
                    for (int y = 0; y < rh; y++)
                    {
                        byte* rRow = (byte*)roiPtr.ToPointer() + y * roiStep;
                        byte* sRow = (byte*)shpPtr.ToPointer() + y * shpStep;
                        float* mRow = (float*)((byte*)mskPtr.ToPointer() + y * mskStep);

                        for (int x = 0; x < rw; x++)
                        {
                            float wAlpha = Math.Clamp(mRow[x] * alphaMax, 0f, 1f);
                            float inv = 1f - wAlpha;
                            int idx = x * 3;
                            rRow[idx] = (byte)(rRow[idx] * inv + sRow[idx] * wAlpha);
                            rRow[idx + 1] = (byte)(rRow[idx + 1] * inv + sRow[idx + 1] * wAlpha);
                            rRow[idx + 2] = (byte)(rRow[idx + 2] * inv + sRow[idx + 2] * wAlpha);
                        }
                    }
                }
            }

            return dst;
        }
        catch
        {
            return dst;
        }
        finally
        {
            if (disposeBgr) bgr.Dispose();
        }
    }

    private static byte[] GetOrCreateGammaLut(double gamma)
    {
        double clamped = Math.Clamp(gamma, 0.1, 4.0);
        int key = (int)Math.Round(clamped * 100.0);

        return GammaLutCache.GetOrAdd(key, static k =>
        {
            double g = k / 100.0;
            double invGamma = 1.0 / Math.Max(g, 1e-4);
            byte[] lut = new byte[256];
            for (int i = 0; i < 256; i++)
            {
                double v = Math.Pow(i / 255.0, invGamma);
                lut[i] = (byte)Math.Clamp((int)Math.Round(v * 255.0), 0, 255);
            }
            return lut;
        });
    }
}
