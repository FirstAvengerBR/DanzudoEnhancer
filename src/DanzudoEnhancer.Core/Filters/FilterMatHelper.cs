using System;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Filters;

internal static class FilterMatHelper
{
    /// <summary>
    /// Ensures the input Mat is 8-bit 3-channel BGR (CV_8UC3).
    /// Returns the original Mat when already CV_8UC3 (shouldDispose = false),
    /// or a newly allocated converted Mat (shouldDispose = true).
    /// </summary>
    public static Mat EnsureBgr8(Mat src, out bool shouldDispose)
    {
        if (src.Type() == MatType.CV_8UC3)
        {
            shouldDispose = false;
            return src;
        }

        shouldDispose = true;
        Mat? depthConverted = null;
        Mat current = src;

        try
        {
            if (src.Depth() != MatType.CV_8U)
            {
                depthConverted = new Mat();
                double scale = src.Depth() == MatType.CV_16U ? (1.0 / 257.0) :
                               (src.Depth() == MatType.CV_32F || src.Depth() == MatType.CV_64F) ? 255.0 : 1.0;
                src.ConvertTo(depthConverted, MatType.MakeType(MatType.CV_8U, src.Channels()), scale);
                current = depthConverted;
            }

            Mat result = new Mat();
            if (current.Channels() == 1)
            {
                Cv2.CvtColor(current, result, ColorConversionCodes.GRAY2BGR);
            }
            else if (current.Channels() == 4)
            {
                Cv2.CvtColor(current, result, ColorConversionCodes.BGRA2BGR);
            }
            else if (current.Channels() == 3)
            {
                current.CopyTo(result);
            }
            else
            {
                result.Dispose();
                throw new NotSupportedException($"Número de canais não suportado ({current.Channels()}).");
            }

            return result;
        }
        finally
        {
            depthConverted?.Dispose();
        }
    }

    public static void DisposeAll(Mat[]? mats)
    {
        if (mats == null) return;
        foreach (var m in mats)
            m?.Dispose();
    }
}
