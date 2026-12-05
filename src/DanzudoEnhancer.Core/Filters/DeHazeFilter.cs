using System;
using System.Threading.Tasks;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Filters;

/// <summary>
/// High-performance De-Haze (atmospheric haze and smoke removal)
/// based on Dark Channel Prior (DCP) with real O(N) Guided Filter edge-preserving refinement.
/// </summary>
public static class DeHazeFilter
{
    public static Mat ApplyDeHaze(
        Mat src,
        double strength = 0.5,
        double omega = 0.95,
        int patchSize = 15,
        TemporalFilterState? temporalState = null)
    {
        if (src.Empty() || strength <= 0.0)
            return src.Clone();

        strength = Math.Clamp(strength, 0.0, 1.0);
        omega = Math.Clamp(omega, 0.1, 0.98);

        Mat bgr = FilterMatHelper.EnsureBgr8(src, out bool disposeBgr);
        Mat? workOwned = null;
        Mat? fullTransmissionOwned = null;

        try
        {
            int width = bgr.Width;
            int height = bgr.Height;

            int maxDim = Math.Max(width, height);
            Mat work = bgr;
            if (maxDim > 1920)
            {
                double scale = 1920.0 / maxDim;
                int sw = Math.Max(64, (int)Math.Round(width * scale));
                int sh = Math.Max(64, (int)Math.Round(height * scale));
                workOwned = new Mat();
                Cv2.Resize(bgr, workOwned, new Size(sw, sh), 0, 0, InterpolationFlags.Area);
                work = workOwned;
            }

            int workW = work.Width;
            int workH = work.Height;

            // 1. Dark Channel: min across BGR channels, then morphological erosion
            using Mat minChannel = new Mat(workH, workW, MatType.CV_8UC1);
            Mat[]? workCh = null;
            try
            {
                workCh = Cv2.Split(work);
                using Mat tempMin = new Mat();
                Cv2.Min(workCh[0], workCh[1], tempMin);
                Cv2.Min(tempMin, workCh[2], minChannel);
            }
            finally
            {
                FilterMatHelper.DisposeAll(workCh);
            }

            int kernelSize = Math.Max(3, patchSize | 1);
            using Mat kernel = Cv2.GetStructuringElement(MorphShapes.Rect, new Size(kernelSize, kernelSize));
            using Mat darkChannel = new Mat();
            Cv2.Erode(minChannel, darkChannel, kernel);

            // 2. Estimate Atmospheric Light (A) using mean of top 0.1% brightest pixels in dark channel
            (float aB, float aG, float aR) = EstimateAtmosphericLight(work, darkChannel);
            if (temporalState != null)
            {
                (aB, aG, aR) = temporalState.SmoothAtmosphericLight(aB, aG, aR);
            }

            // 3. Raw Transmission Map: t(x) = 1 - omega * min_c(I_c(x) / A_c)
            using Mat normMin = new Mat();
            using Mat normDark = new Mat();
            Mat[]? normCh = null;
            try
            {
                normCh = Cv2.Split(work);
                using Mat normB = new Mat(), normG = new Mat(), normR = new Mat();
                normCh[0].ConvertTo(normB, MatType.CV_32F, 1.0 / aB);
                normCh[1].ConvertTo(normG, MatType.CV_32F, 1.0 / aG);
                normCh[2].ConvertTo(normR, MatType.CV_32F, 1.0 / aR);

                Cv2.Min(normB, normG, normMin);
                Cv2.Min(normMin, normR, normMin);
                Cv2.Erode(normMin, normDark, kernel);
            }
            finally
            {
                FilterMatHelper.DisposeAll(normCh);
            }

            using Mat scaledDark = new Mat();
            normDark.ConvertTo(scaledDark, MatType.CV_32F, -omega, 1.0);

            // 4. Real O(N) Guided Filter using grayscale guide in [0..1]
            using Mat grayGuideU8 = new Mat();
            using Mat grayGuideF = new Mat();
            Cv2.CvtColor(work, grayGuideU8, ColorConversionCodes.BGR2GRAY);
            grayGuideU8.ConvertTo(grayGuideF, MatType.CV_32F, 1.0 / 255.0);

            int guidedRadius = Math.Clamp(Math.Min(workW, workH) / 40, 8, 32);
            using Mat refinedTransmission = GuidedFilterGray(grayGuideF, scaledDark, guidedRadius, 1e-3);

            Mat fullTransmission = refinedTransmission;
            if (workOwned != null)
            {
                fullTransmissionOwned = new Mat();
                Cv2.Resize(refinedTransmission, fullTransmissionOwned, new Size(width, height), 0, 0, InterpolationFlags.Linear);
                fullTransmission = fullTransmissionOwned;
            }

            // 5. Recover Scene Radiance via parallel unsafe pointer pass (zero At/Set P/Invokes)
            const float t0 = 0.12f;
            Mat dst = new Mat(height, width, MatType.CV_8UC3);

            IntPtr srcPtr = bgr.Data;
            long srcStep = bgr.Step();
            IntPtr tPtr = fullTransmission.Data;
            long tStep = fullTransmission.Step();
            IntPtr dstPtr = dst.Data;
            long dstStep = dst.Step();

            float strengthF = (float)strength;
            float invStrength = 1.0f - strengthF;

            Parallel.For(0, height, y =>
            {
                unsafe
                {
                    byte* sRow = (byte*)srcPtr.ToPointer() + y * srcStep;
                    float* tRow = (float*)((byte*)tPtr.ToPointer() + y * tStep);
                    byte* dRow = (byte*)dstPtr.ToPointer() + y * dstStep;

                    for (int x = 0; x < width; x++)
                    {
                        int idx = x * 3;
                        float sB = sRow[idx];
                        float sG = sRow[idx + 1];
                        float sR = sRow[idx + 2];

                        float tVal = tRow[x];
                        if (tVal < t0) tVal = t0;
                        else if (tVal > 1.0f) tVal = 1.0f;

                        float invT = 1.0f / tVal;
                        float jB = (sB - aB) * invT + aB;
                        float jG = (sG - aG) * invT + aG;
                        float jR = (sR - aR) * invT + aR;

                        float fB = sB * invStrength + jB * strengthF;
                        float fG = sG * invStrength + jG * strengthF;
                        float fR = sR * invStrength + jR * strengthF;

                        dRow[idx] = (byte)Math.Clamp(fB, 0f, 255f);
                        dRow[idx + 1] = (byte)Math.Clamp(fG, 0f, 255f);
                        dRow[idx + 2] = (byte)Math.Clamp(fR, 0f, 255f);
                    }
                }
            });

            return dst;
        }
        finally
        {
            fullTransmissionOwned?.Dispose();
            workOwned?.Dispose();
            if (disposeBgr) bgr.Dispose();
        }
    }

    private static (float aB, float aG, float aR) EstimateAtmosphericLight(Mat bgr, Mat darkChannel)
    {
        int w = bgr.Width;
        int h = bgr.Height;
        int totalPixels = w * h;
        int topK = Math.Max(1, (int)(totalPixels * 0.001));

        int[] histogram = new int[256];
        IntPtr darkPtr = darkChannel.Data;
        long darkStep = darkChannel.Step();

        unsafe
        {
            for (int y = 0; y < h; y++)
            {
                byte* dRow = (byte*)darkPtr.ToPointer() + y * darkStep;
                for (int x = 0; x < w; x++)
                {
                    histogram[dRow[x]]++;
                }
            }
        }

        int accum = 0;
        byte thresholdVal = 255;
        for (int i = 255; i >= 0; i--)
        {
            accum += histogram[i];
            if (accum >= topK)
            {
                thresholdVal = (byte)i;
                break;
            }
        }

        double sumB = 0, sumG = 0, sumR = 0;
        int matched = 0;
        IntPtr bgrPtr = bgr.Data;
        long bgrStep = bgr.Step();

        unsafe
        {
            for (int y = 0; y < h; y++)
            {
                byte* dRow = (byte*)darkPtr.ToPointer() + y * darkStep;
                byte* sRow = (byte*)bgrPtr.ToPointer() + y * bgrStep;
                for (int x = 0; x < w; x++)
                {
                    if (dRow[x] >= thresholdVal)
                    {
                        int idx = x * 3;
                        sumB += sRow[idx];
                        sumG += sRow[idx + 1];
                        sumR += sRow[idx + 2];
                        matched++;
                    }
                }
            }
        }

        if (matched == 0)
            return (220f, 220f, 220f);

        float aB = Math.Clamp((float)(sumB / matched), 80f, 250f);
        float aG = Math.Clamp((float)(sumG / matched), 80f, 250f);
        float aR = Math.Clamp((float)(sumR / matched), 80f, 250f);
        return (aB, aG, aR);
    }

    /// <summary>
    /// Exact O(N) Guided Filter (He et al. 2013) implemented with OpenCV BoxFilter.
    /// </summary>
    private static Mat GuidedFilterGray(Mat guideI, Mat srcP, int radius, double eps)
    {
        int k = Math.Max(3, radius * 2 + 1);
        var ksize = new Size(k, k);

        using Mat meanI = new Mat();
        using Mat meanP = new Mat();
        using Mat corrI = new Mat();
        using Mat corrIP = new Mat();
        using Mat ii = new Mat();
        using Mat ip = new Mat();

        Cv2.BoxFilter(guideI, meanI, MatType.CV_32F, ksize);
        Cv2.BoxFilter(srcP, meanP, MatType.CV_32F, ksize);

        Cv2.Multiply(guideI, guideI, ii);
        Cv2.Multiply(guideI, srcP, ip);

        Cv2.BoxFilter(ii, corrI, MatType.CV_32F, ksize);
        Cv2.BoxFilter(ip, corrIP, MatType.CV_32F, ksize);

        using Mat meanI2 = new Mat();
        using Mat meanIMeanP = new Mat();
        using Mat varI = new Mat();
        using Mat covIP = new Mat();

        Cv2.Multiply(meanI, meanI, meanI2);
        Cv2.Multiply(meanI, meanP, meanIMeanP);

        Cv2.Subtract(corrI, meanI2, varI);
        Cv2.Subtract(corrIP, meanIMeanP, covIP);

        Cv2.Add(varI, new Scalar(eps), varI);

        using Mat a = new Mat();
        using Mat aMeanI = new Mat();
        using Mat b = new Mat();
        Cv2.Divide(covIP, varI, a);
        Cv2.Multiply(a, meanI, aMeanI);
        Cv2.Subtract(meanP, aMeanI, b);

        using Mat meanA = new Mat();
        using Mat meanB = new Mat();
        Cv2.BoxFilter(a, meanA, MatType.CV_32F, ksize);
        Cv2.BoxFilter(b, meanB, MatType.CV_32F, ksize);

        using Mat meanAI = new Mat();
        Cv2.Multiply(meanA, guideI, meanAI);

        Mat q = new Mat();
        Cv2.Add(meanAI, meanB, q);
        return q;
    }
}
