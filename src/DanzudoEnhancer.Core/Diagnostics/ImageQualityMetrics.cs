using System;
using DanzudoEnhancer.Core.Filters;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Diagnostics;

/// <summary>
/// Objective image fidelity metrics (PSNR in dB and Wang et al. 2004 Gaussian-window SSIM)
/// used for QA verification, regression guards, and visual quality validation.
/// </summary>
public static class ImageQualityMetrics
{
    public static double ComputePsnr(Mat reference, Mat target)
    {
        if (reference.Empty() || target.Empty())
            throw new ArgumentException("As imagens de referência e destino não podem estar vazias.");
        if (reference.Width != target.Width || reference.Height != target.Height)
            throw new ArgumentException($"Dimensões incompatíveis para PSNR: {reference.Width}x{reference.Height} vs {target.Width}x{target.Height}.");

        Mat refBgr = FilterMatHelper.EnsureBgr8(reference, out bool disposeRef);
        Mat tgtBgr = FilterMatHelper.EnsureBgr8(target, out bool disposeTgt);

        try
        {
            using Mat refF = new Mat();
            using Mat tgtF = new Mat();
            using Mat diff = new Mat();
            using Mat sqDiff = new Mat();

            refBgr.ConvertTo(refF, MatType.CV_32FC3);
            tgtBgr.ConvertTo(tgtF, MatType.CV_32FC3);
            Cv2.Subtract(refF, tgtF, diff);
            Cv2.Multiply(diff, diff, sqDiff);

            Scalar meanSq = Cv2.Mean(sqDiff);
            double mse = (meanSq.Val0 + meanSq.Val1 + meanSq.Val2) / 3.0;

            if (mse <= 1e-12)
                return double.PositiveInfinity;

            return 10.0 * Math.Log10((255.0 * 255.0) / mse);
        }
        finally
        {
            if (disposeRef) refBgr.Dispose();
            if (disposeTgt) tgtBgr.Dispose();
        }
    }

    public static double ComputeSsim(Mat reference, Mat target)
    {
        if (reference.Empty() || target.Empty())
            throw new ArgumentException("As imagens de referência e destino não podem estar vazias.");
        if (reference.Width != target.Width || reference.Height != target.Height)
            throw new ArgumentException($"Dimensões incompatíveis para SSIM: {reference.Width}x{reference.Height} vs {target.Width}x{target.Height}.");

        Mat refBgr = FilterMatHelper.EnsureBgr8(reference, out bool disposeRef);
        Mat tgtBgr = FilterMatHelper.EnsureBgr8(target, out bool disposeTgt);

        try
        {
            const double c1 = 6.5025;   // (0.01 * 255)^2
            const double c2 = 58.5225;  // (0.03 * 255)^2

            using Mat gray1 = new Mat();
            using Mat gray2 = new Mat();
            using Mat i1 = new Mat();
            using Mat i2 = new Mat();

            Cv2.CvtColor(refBgr, gray1, ColorConversionCodes.BGR2GRAY);
            Cv2.CvtColor(tgtBgr, gray2, ColorConversionCodes.BGR2GRAY);
            gray1.ConvertTo(i1, MatType.CV_32F);
            gray2.ConvertTo(i2, MatType.CV_32F);

            using Mat i1Sq = new Mat();
            using Mat i2Sq = new Mat();
            using Mat i1I2 = new Mat();
            Cv2.Multiply(i1, i1, i1Sq);
            Cv2.Multiply(i2, i2, i2Sq);
            Cv2.Multiply(i1, i2, i1I2);

            var ksize = new Size(11, 11);
            using Mat mu1 = new Mat();
            using Mat mu2 = new Mat();
            Cv2.GaussianBlur(i1, mu1, ksize, 1.5);
            Cv2.GaussianBlur(i2, mu2, ksize, 1.5);

            using Mat mu1Sq = new Mat();
            using Mat mu2Sq = new Mat();
            using Mat mu1Mu2 = new Mat();
            Cv2.Multiply(mu1, mu1, mu1Sq);
            Cv2.Multiply(mu2, mu2, mu2Sq);
            Cv2.Multiply(mu1, mu2, mu1Mu2);

            using Mat sigma1Sq = new Mat();
            using Mat sigma2Sq = new Mat();
            using Mat sigma12 = new Mat();
            Cv2.GaussianBlur(i1Sq, sigma1Sq, ksize, 1.5);
            Cv2.Subtract(sigma1Sq, mu1Sq, sigma1Sq);

            Cv2.GaussianBlur(i2Sq, sigma2Sq, ksize, 1.5);
            Cv2.Subtract(sigma2Sq, mu2Sq, sigma2Sq);

            Cv2.GaussianBlur(i1I2, sigma12, ksize, 1.5);
            Cv2.Subtract(sigma12, mu1Mu2, sigma12);

            // Numerator: (2*mu1*mu2 + C1) * (2*sigma12 + C2)
            using Mat t1 = new Mat();
            using Mat t2 = new Mat();
            using Mat num = new Mat();
            Cv2.AddWeighted(mu1Mu2, 2.0, mu1Mu2, 0.0, c1, t1);
            Cv2.AddWeighted(sigma12, 2.0, sigma12, 0.0, c2, t2);
            Cv2.Multiply(t1, t2, num);

            // Denominator: (mu1^2 + mu2^2 + C1) * (sigma1^2 + sigma2^2 + C2)
            using Mat d1 = new Mat();
            using Mat d2 = new Mat();
            using Mat den = new Mat();
            Cv2.Add(mu1Sq, mu2Sq, d1);
            Cv2.Add(d1, new Scalar(c1), d1);

            Cv2.Add(sigma1Sq, sigma2Sq, d2);
            Cv2.Add(d2, new Scalar(c2), d2);
            Cv2.Multiply(d1, d2, den);

            using Mat ssimMap = new Mat();
            Cv2.Divide(num, den, ssimMap);
            return Math.Clamp(Cv2.Mean(ssimMap).Val0, -1.0, 1.0);
        }
        finally
        {
            if (disposeRef) refBgr.Dispose();
            if (disposeTgt) tgtBgr.Dispose();
        }
    }
}
