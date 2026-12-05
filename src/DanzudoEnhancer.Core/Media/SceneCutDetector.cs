using System;
using DanzudoEnhancer.Core.Filters;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Media;

public readonly record struct FrameTransitionAnalysis(
    double CutScore,
    double MeanAbsDiff,
    bool IsSceneCut,
    bool IsNearDuplicate
);

/// <summary>
/// Compact downscaled thumbnail + normalized 2D HSV histogram signature for fast scene-cut and duplicate detection.
/// </summary>
public sealed class FrameSignature : IDisposable
{
    public Mat ThumbBgr { get; }
    public Mat HsHist { get; }

    public FrameSignature(Mat thumbBgr, Mat hsHist)
    {
        ThumbBgr = thumbBgr;
        HsHist = hsHist;
    }

    public void Dispose()
    {
        ThumbBgr.Dispose();
        HsHist.Dispose();
    }
}

/// <summary>
/// Fast scene-cut and static-frame detector combining HSV 2D histogram Bhattacharyya distance
/// with normalized thumbnail pixel delta (runs in &lt;0.3 ms per frame).
/// Prevents RIFE morphing/ghosting across hard scene transitions and resets temporal filters on cuts.
/// </summary>
public static class SceneCutDetector
{
    private const int ThumbWidth = 160;
    private const int ThumbHeight = 90;

    public static FrameSignature ComputeSignature(Mat bgr)
    {
        if (bgr.Empty())
            throw new ArgumentException("Quadro vazio fornecido ao detector de corte de cena.", nameof(bgr));

        Mat bgr8 = FilterMatHelper.EnsureBgr8(bgr, out bool disposeBgr);
        try
        {
            Mat thumb = new Mat();
            Cv2.Resize(bgr8, thumb, new Size(ThumbWidth, ThumbHeight), 0, 0, InterpolationFlags.Area);

            using Mat hsv = new Mat();
            Cv2.CvtColor(thumb, hsv, ColorConversionCodes.BGR2HSV);

            Mat hist = new Mat();
            int[] channels = { 0, 1 };
            int[] histSize = { 32, 32 };
            Rangef[] ranges = { new Rangef(0f, 180f), new Rangef(0f, 256f) };
            Cv2.CalcHist(new[] { hsv }, channels, null, hist, 2, histSize, ranges);
            Cv2.Normalize(hist, hist, 1.0, 0.0, NormTypes.L1);

            return new FrameSignature(thumb, hist);
        }
        finally
        {
            if (disposeBgr) bgr8.Dispose();
        }
    }

    public static FrameTransitionAnalysis EvaluateTransition(
        FrameSignature prev,
        FrameSignature curr,
        double sceneCutThreshold = 0.32)
    {
        double bhat = Cv2.CompareHist(prev.HsHist, curr.HsHist, HistCompMethods.Bhattacharyya);
        if (double.IsNaN(bhat) || double.IsInfinity(bhat))
            bhat = 0.0;
        bhat = Math.Clamp(bhat, 0.0, 1.0);

        using Mat diff = new Mat();
        Cv2.Absdiff(prev.ThumbBgr, curr.ThumbBgr, diff);
        Scalar meanDiff = Cv2.Mean(diff);
        double mad = (meanDiff.Val0 + meanDiff.Val1 + meanDiff.Val2) / (3.0 * 255.0);

        double cutScore = 0.65 * bhat + 0.35 * Math.Min(1.0, mad * 2.5);
        bool isSceneCut = sceneCutThreshold > 0.0 && cutScore >= sceneCutThreshold;
        bool isNearDuplicate = mad < 0.002;

        return new FrameTransitionAnalysis(cutScore, mad, isSceneCut, isNearDuplicate);
    }
}
