using System;
using System.Threading.Tasks;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Filters;

/// <summary>
/// Multi-layer Optical Disk Bokeh (Depth of Field simulation) using circular aperture kernels,
/// specular highlight bloom preservation, and foreground occlusion protection.
/// </summary>
public static class DepthDofFilter
{
    public static Mat ApplyDepthDof(Mat src, Mat depthMap, double strength = 0.40, double focusDepth = 0.5)
    {
        if (src.Empty() || depthMap.Empty() || strength <= 0.0)
            return src.Clone();

        strength = Math.Clamp(strength, 0.0, 1.0);
        Mat bgr = FilterMatHelper.EnsureBgr8(src, out bool disposeBgr);

        try
        {
            int h = bgr.Height;
            int w = bgr.Width;

            using Mat singleChannelDepth = new Mat();
            if (depthMap.Channels() == 3)
                Cv2.CvtColor(depthMap, singleChannelDepth, ColorConversionCodes.BGR2GRAY);
            else if (depthMap.Channels() == 4)
                Cv2.CvtColor(depthMap, singleChannelDepth, ColorConversionCodes.BGRA2GRAY);
            else
                depthMap.CopyTo(singleChannelDepth);

            using Mat resizedDepth = new Mat();
            if (singleChannelDepth.Width != w || singleChannelDepth.Height != h)
                Cv2.Resize(singleChannelDepth, resizedDepth, new Size(w, h), 0, 0, InterpolationFlags.Linear);
            else
                singleChannelDepth.CopyTo(resizedDepth);

            using Mat depthFloat = new Mat();
            if (resizedDepth.Type() == MatType.CV_32FC1)
                resizedDepth.CopyTo(depthFloat);
            else if (resizedDepth.Depth() == MatType.CV_16U)
                resizedDepth.ConvertTo(depthFloat, MatType.CV_32FC1, 1.0 / 65535.0);
            else
                resizedDepth.ConvertTo(depthFloat, MatType.CV_32FC1, 1.0 / 255.0);

            // Slight edge-preserving smoothing on depth map to prevent abrupt bokeh stair-stepping
            using Mat smoothDepth = new Mat();
            Cv2.GaussianBlur(depthFloat, smoothDepth, new Size(0, 0), 1.5);

            // Resolution-aware optical disk radii (soft / medium / strong circle-of-confusion)
            double resScale = Math.Clamp(Math.Max(w, h) / 1200.0, 0.5, 2.0);
            int rNear = Math.Clamp((int)Math.Round((2.0 + 4.0 * strength) * resScale), 2, 9);
            int rMid = Math.Clamp((int)Math.Round((4.0 + 8.0 * strength) * resScale), 4, 15);
            int rFar = Math.Clamp((int)Math.Round((6.0 + 13.0 * strength) * resScale), 6, 21);

            using Mat kNear = CreateApertureDiskKernel(rNear);
            using Mat kMid = CreateApertureDiskKernel(rMid);
            using Mat kFar = CreateApertureDiskKernel(rFar);

            using Mat bokehNear = new Mat();
            using Mat bokehMid = new Mat();
            using Mat bokehFar = new Mat();

            // Specular highlight emphasis: square luminance slightly in linear-ish boost for optical bokeh balls
            using Mat srcFloat = new Mat();
            bgr.ConvertTo(srcFloat, MatType.CV_32FC3, 1.0 / 255.0);
            using Mat specBoost = new Mat();
            Cv2.Pow(srcFloat, 1.45, specBoost);

            using Mat farBoost = new Mat();
            Cv2.Filter2D(bgr, bokehNear, MatType.CV_8UC3, kNear);
            Cv2.Filter2D(bgr, bokehMid, MatType.CV_8UC3, kMid);
            Cv2.Filter2D(specBoost, farBoost, MatType.CV_32FC3, kFar);
            Cv2.Pow(farBoost, 1.0 / 1.45, farBoost);
            farBoost.ConvertTo(bokehFar, MatType.CV_8UC3, 255.0);

            Mat dst = new Mat(h, w, MatType.CV_8UC3);

            IntPtr srcPtr = bgr.Data;
            long srcStep = bgr.Step();
            IntPtr nearPtr = bokehNear.Data;
            long nearStep = bokehNear.Step();
            IntPtr midPtr = bokehMid.Data;
            long midStep = bokehMid.Step();
            IntPtr farPtr = bokehFar.Data;
            long farStep = bokehFar.Step();
            IntPtr depthPtr = smoothDepth.Data;
            long depthStep = smoothDepth.Step();
            IntPtr dstPtr = dst.Data;
            long dstStep = dst.Step();

            float fDepth = (float)Math.Clamp(focusDepth, 0.0, 1.0);
            float strF = (float)strength;
            const float focusBand = 0.07f; // crisp depth-of-field zone around focal plane

            Parallel.For(0, h, y =>
            {
                unsafe
                {
                    byte* oRow = (byte*)srcPtr.ToPointer() + y * srcStep;
                    byte* nRow = (byte*)nearPtr.ToPointer() + y * nearStep;
                    byte* mRow = (byte*)midPtr.ToPointer() + y * midStep;
                    byte* fRow = (byte*)farPtr.ToPointer() + y * farStep;
                    float* dRow = (float*)((byte*)depthPtr.ToPointer() + y * depthStep);
                    byte* outRow = (byte*)dstPtr.ToPointer() + y * dstStep;

                    for (int x = 0; x < w; x++)
                    {
                        float d = Math.Clamp(dRow[x], 0f, 1f);
                        float rawDist = Math.Abs(d - fDepth);

                        // Foreground occlusion guard: keep objects within focus band razor-sharp
                        float coc = Math.Clamp((rawDist - focusBand) / (0.85f - focusBand), 0f, 1f);
                        coc = MathF.Pow(coc, 1.15f);

                        int idx = x * 3;
                        float oB = oRow[idx], oG = oRow[idx + 1], oR = oRow[idx + 2];
                        float outB, outG, outR;

                        if (coc <= 0.001f)
                        {
                            outB = oB; outG = oG; outR = oR;
                        }
                        else if (coc < 0.33f)
                        {
                            float t = coc / 0.33f;
                            float inv = 1f - t;
                            outB = oB * inv + nRow[idx] * t;
                            outG = oG * inv + nRow[idx + 1] * t;
                            outR = oR * inv + nRow[idx + 2] * t;
                        }
                        else if (coc < 0.66f)
                        {
                            float t = (coc - 0.33f) / 0.33f;
                            float inv = 1f - t;
                            outB = nRow[idx] * inv + mRow[idx] * t;
                            outG = nRow[idx + 1] * inv + mRow[idx + 1] * t;
                            outR = nRow[idx + 2] * inv + mRow[idx + 2] * t;
                        }
                        else
                        {
                            float t = (coc - 0.66f) / 0.34f;
                            float inv = 1f - t;
                            outB = mRow[idx] * inv + fRow[idx] * t;
                            outG = mRow[idx + 1] * inv + fRow[idx + 1] * t;
                            outR = mRow[idx + 2] * inv + fRow[idx + 2] * t;
                        }

                        // Subtle optical falloff on far background
                        float farDarken = 1.0f - (0.05f * strF * coc * coc);
                        outRow[idx] = (byte)Math.Clamp(outB * farDarken, 0f, 255f);
                        outRow[idx + 1] = (byte)Math.Clamp(outG * farDarken, 0f, 255f);
                        outRow[idx + 2] = (byte)Math.Clamp(outR * farDarken, 0f, 255f);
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

    private static Mat CreateApertureDiskKernel(int radius)
    {
        int r = Math.Max(1, radius);
        int size = r * 2 + 1;
        Mat kernel = new Mat(size, size, MatType.CV_32FC1, Scalar.All(0));
        double sum = 0.0;
        long step = kernel.Step();

        unsafe
        {
            byte* basePtr = (byte*)kernel.DataPointer;
            for (int y = -r; y <= r; y++)
            {
                float* row = (float*)(basePtr + (y + r) * step);
                for (int x = -r; x <= r; x++)
                {
                    float dist = MathF.Sqrt(x * x + y * y);
                    if (dist <= r + 0.5f)
                    {
                        // Smooth anti-aliased optical disk edge
                        float weight = dist <= r - 0.5f ? 1.0f : Math.Clamp((r + 0.5f) - dist, 0f, 1f);
                        row[x + r] = weight;
                        sum += weight;
                    }
                }
            }
        }

        if (sum > 0)
            kernel.ConvertTo(kernel, MatType.CV_32FC1, 1.0 / sum);

        return kernel;
    }
}
