using System;
using System.Threading.Tasks;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Filters;

/// <summary>
/// Subject-aware focus enhancement using foreground segmentation masks (RMBG 1.4 / BiRefNet).
/// Sharpens the foreground subject while softly blurring and desaturating the background.
/// </summary>
public static class SubjectFocusFilter
{
    public static Mat ApplySubjectFocus(
        Mat src,
        Mat subjectMask,
        double subjectFocusStrength = 0.50,
        double backgroundBlurStrength = 0.25,
        double backgroundDesat = 0.10)
    {
        if (src.Empty() || subjectMask.Empty())
            return src.Clone();

        subjectFocusStrength = Math.Clamp(subjectFocusStrength, 0.0, 1.0);
        backgroundBlurStrength = Math.Clamp(backgroundBlurStrength, 0.0, 1.0);
        backgroundDesat = Math.Clamp(backgroundDesat, 0.0, 1.0);

        if (subjectFocusStrength <= 1e-4 && backgroundBlurStrength <= 1e-4 && backgroundDesat <= 1e-4)
            return src.Clone();

        Mat bgr = FilterMatHelper.EnsureBgr8(src, out bool disposeBgr);

        try
        {
            int h = bgr.Height;
            int w = bgr.Width;

            using Mat mask1Ch = new Mat();
            if (subjectMask.Channels() == 3)
                Cv2.CvtColor(subjectMask, mask1Ch, ColorConversionCodes.BGR2GRAY);
            else if (subjectMask.Channels() == 4)
                Cv2.CvtColor(subjectMask, mask1Ch, ColorConversionCodes.BGRA2GRAY);
            else
                subjectMask.CopyTo(mask1Ch);

            using Mat resizedMask = new Mat();
            if (mask1Ch.Width != w || mask1Ch.Height != h)
                Cv2.Resize(mask1Ch, resizedMask, new Size(w, h), 0, 0, InterpolationFlags.Linear);
            else
                mask1Ch.CopyTo(resizedMask);

            using Mat maskFloat = new Mat();
            if (resizedMask.Type() == MatType.CV_32FC1)
                resizedMask.CopyTo(maskFloat);
            else
                resizedMask.ConvertTo(maskFloat, MatType.CV_32FC1, 1.0 / 255.0);

            // Soft feathering along subject boundary
            Cv2.GaussianBlur(maskFloat, maskFloat, new Size(0, 0), 1.4);

            // Subject sharpened layer
            using Mat subjectSharp = subjectFocusStrength > 0.01
                ? PhotographicFilters.ApplySharpen(bgr, subjectFocusStrength * 0.65)
                : bgr.Clone();

            // Background blurred layer
            using Mat bgBlur = new Mat();
            if (backgroundBlurStrength > 0.01)
            {
                double sigma = 1.2 + (backgroundBlurStrength * 14.0);
                Cv2.GaussianBlur(bgr, bgBlur, new Size(0, 0), sigma, sigma);
            }
            else
            {
                bgr.CopyTo(bgBlur);
            }

            Mat dst = new Mat(h, w, MatType.CV_8UC3);

            IntPtr subjPtr = subjectSharp.Data;
            long subjStep = subjectSharp.Step();
            IntPtr bgPtr = bgBlur.Data;
            long bgStep = bgBlur.Step();
            IntPtr maskPtr = maskFloat.Data;
            long maskStep = maskFloat.Step();
            IntPtr dstPtr = dst.Data;
            long dstStep = dst.Step();

            float desatF = (float)backgroundDesat;

            Parallel.For(0, h, y =>
            {
                unsafe
                {
                    byte* sRow = (byte*)subjPtr.ToPointer() + y * subjStep;
                    byte* bRow = (byte*)bgPtr.ToPointer() + y * bgStep;
                    float* mRow = (float*)((byte*)maskPtr.ToPointer() + y * maskStep);
                    byte* dRow = (byte*)dstPtr.ToPointer() + y * dstStep;

                    for (int x = 0; x < w; x++)
                    {
                        float m = Math.Clamp(mRow[x], 0f, 1f);
                        float invM = 1f - m;
                        int idx = x * 3;

                        float bgB = bRow[idx];
                        float bgG = bRow[idx + 1];
                        float bgR = bRow[idx + 2];

                        if (desatF > 0.001f)
                        {
                            float luma = 0.0722f * bgB + 0.7152f * bgG + 0.2126f * bgR;
                            float keepSat = 1f - desatF;
                            bgB = bgB * keepSat + luma * desatF;
                            bgG = bgG * keepSat + luma * desatF;
                            bgR = bgR * keepSat + luma * desatF;
                        }

                        dRow[idx] = (byte)Math.Clamp(sRow[idx] * m + bgB * invM, 0f, 255f);
                        dRow[idx + 1] = (byte)Math.Clamp(sRow[idx + 1] * m + bgG * invM, 0f, 255f);
                        dRow[idx + 2] = (byte)Math.Clamp(sRow[idx + 2] * m + bgR * invM, 0f, 255f);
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
}
