using System;
using DanzudoEnhancer.Core.Filters;
using OpenCvSharp;
using Xunit;

namespace DanzudoEnhancer.Tests;

public class FilterTests
{
    [Fact]
    public void ApplyWhiteBalance_ShouldAdjustChannelsWarmAndCold_WithoutLeaking()
    {
        using Mat src = new Mat(120, 120, MatType.CV_8UC3, new Scalar(120, 120, 120));

        // Stress loop to verify zero unmanaged memory blowup
        for (int i = 0; i < 30; i++)
        {
            using Mat warm = PhotographicFilters.ApplyWhiteBalance(src, temperature: 0.6, tint: 0.0);
            Vec3b center = warm.At<Vec3b>(60, 60);
            Assert.True(center.Item2 > center.Item0, $"Temperatura quente deve elevar R ({center.Item2}) sobre B ({center.Item0}).");
        }

        using Mat cool = PhotographicFilters.ApplyWhiteBalance(src, temperature: -0.6, tint: 0.0);
        Vec3b coolPix = cool.At<Vec3b>(60, 60);
        Assert.True(coolPix.Item0 > coolPix.Item2, $"Temperatura fria deve elevar B ({coolPix.Item0}) sobre R ({coolPix.Item2}).");
    }

    [Fact]
    public void DeHazeFilter_ShouldIncreaseContrastOnHazyImage_AndHandleNonContinuousSubMat()
    {
        // Create synthetic textured pattern veiled by dense haze: I = 0.4 * J + 0.6 * 225
        using Mat full = new Mat(220, 220, MatType.CV_8UC3);
        int fullH = full.Height;
        int fullW = full.Width;
        for (int y = 0; y < fullH; y++)
        {
            for (int x = 0; x < fullW; x++)
            {
                bool check = ((x / 16) + (y / 16)) % 2 == 0;
                byte jB = check ? (byte)30 : (byte)160;
                byte jG = check ? (byte)50 : (byte)180;
                byte jR = check ? (byte)40 : (byte)150;

                byte b = (byte)(jB * 0.4 + 225 * 0.6);
                byte g = (byte)(jG * 0.4 + 225 * 0.6);
                byte r = (byte)(jR * 0.4 + 225 * 0.6);
                full.Set(y, x, new Vec3b(b, g, r));
            }
        }

        // Sub-Mat is non-continuous (tests Step() safety)
        using Mat subMat = new Mat(full, new Rect(20, 20, 160, 160));
        Assert.False(subMat.IsContinuous());

        Cv2.MeanStdDev(subMat, out _, out Scalar stdBefore);
        using Mat result = DeHazeFilter.ApplyDeHaze(subMat, strength: 0.8);
        Cv2.MeanStdDev(result, out _, out Scalar stdAfter);

        Assert.Equal(160, result.Width);
        Assert.Equal(160, result.Height);
        Assert.True(stdAfter.Val0 > stdBefore.Val0, $"De-Haze deveria aumentar contraste: antes={stdBefore.Val0:0.00}, depois={stdAfter.Val0:0.00}");
    }

    [Fact]
    public void ApplyTonemap_ShouldNotProduceNaN_OnPureBlackAndPreserveYellowHue()
    {
        using Mat black = new Mat(64, 64, MatType.CV_8UC3, new Scalar(0, 0, 0));
        using Mat mappedBlack = PhotographicFilters.ApplyTonemap(black, strength: 0.4);
        Vec3b blackPx = mappedBlack.At<Vec3b>(32, 32);
        Assert.Equal(0, blackPx.Item0);
        Assert.Equal(0, blackPx.Item1);
        Assert.Equal(0, blackPx.Item2);

        // Bright saturated yellow (BGR = 10, 235, 245) should stay yellow (G, R >> B)
        using Mat yellow = new Mat(64, 64, MatType.CV_8UC3, new Scalar(10, 235, 245));
        using Mat mappedYellow = PhotographicFilters.ApplyTonemap(yellow, strength: 0.5);
        Vec3b yPx = mappedYellow.At<Vec3b>(32, 32);
        Assert.True(yPx.Item1 > yPx.Item0 + 100 && yPx.Item2 > yPx.Item0 + 100,
            $"Amarelo brilhante perdeu matiz no Tone Mapping: B={yPx.Item0}, G={yPx.Item1}, R={yPx.Item2}");
    }

    [Fact]
    public void ApplyLookAdjustments_VibranceShouldPreserveNeutralGray()
    {
        using Mat neutralGray = new Mat(64, 64, MatType.CV_8UC3, new Scalar(128, 128, 128));
        using Mat result = PhotographicFilters.ApplyLookAdjustments(
            neutralGray,
            gamma: 1.0,
            saturation: 1.0,
            contrast: 1.0,
            vibrance: 0.6);

        Vec3b px = result.At<Vec3b>(32, 32);
        Assert.Equal(px.Item0, px.Item1);
        Assert.Equal(px.Item1, px.Item2);
    }

    [Fact]
    public void ApplyClarity_ShouldBeContinuousNearZero()
    {
        using Mat src = CreateCheckerboard(96, 96);
        using Mat tiny = PhotographicFilters.ApplyClarity(src, strength: 0.001);
        using Mat diff = new Mat();
        Cv2.Absdiff(src, tiny, diff);
        Scalar meanDiff = Cv2.Mean(diff);

        Assert.True(meanDiff.Val0 < 1.0, $"Clarity deveria ser contínuo perto de 0, mas delta médio foi {meanDiff.Val0:0.00}.");
    }

    [Fact]
    public void DepthDofFilter_ShouldBlurFarRegionMoreThanFocusedRegion()
    {
        using Mat src = CreateCheckerboard(128, 128);
        using Mat depthMap = new Mat(128, 128, MatType.CV_32FC1);
        // Left half focused (0.1), right half far (0.9)
        depthMap[new Rect(0, 0, 64, 128)].SetTo(new Scalar(0.1));
        depthMap[new Rect(64, 0, 64, 128)].SetTo(new Scalar(0.9));

        using Mat result = DepthDofFilter.ApplyDepthDof(src, depthMap, strength: 0.8, focusDepth: 0.1);

        using Mat focusedRegion = new Mat(result, new Rect(8, 8, 48, 112));
        using Mat farRegion = new Mat(result, new Rect(72, 8, 48, 112));

        Cv2.MeanStdDev(focusedRegion, out _, out Scalar focusedStd);
        Cv2.MeanStdDev(farRegion, out _, out Scalar farStd);

        Assert.True(focusedStd.Val0 > farStd.Val0 + 5.0,
            $"Região focada ({focusedStd.Val0:0.0}) deve permanecer mais nítida que região desfocada ({farStd.Val0:0.0}).");
    }

    [Fact]
    public void AllFilters_ShouldHandleGrayscaleAndBgraInputsWithoutCrashing()
    {
        using Mat gray = new Mat(64, 64, MatType.CV_8UC1, new Scalar(140));
        using Mat bgra = new Mat(64, 64, MatType.CV_8UC4, new Scalar(100, 140, 180, 255));
        using Mat depth3Ch = new Mat(64, 64, MatType.CV_8UC3, new Scalar(200, 200, 200));

        foreach (var input in new[] { gray, bgra })
        {
            using var r1 = DeHazeFilter.ApplyDeHaze(input, 0.5);
            using var r2 = PhotographicFilters.ApplyDenoise(input, 0.2);
            using var r3 = PhotographicFilters.ApplySharpen(input, 0.4);
            using var r4 = PhotographicFilters.ApplyTonemap(input, 0.2);
            using var r5 = PhotographicFilters.ApplyClarity(input, 0.2);
            using var r6 = PhotographicFilters.ApplyColorCorrection(input, 0.2);
            using var r7 = PhotographicFilters.ApplyWhiteBalance(input, 0.2, -0.1);
            using var r8 = PhotographicFilters.ApplyLookAdjustments(input, 1.1, 1.1, 1.1, 0.2);
            using var r9 = PhotographicFilters.ApplyVignette(input, 0.25);
            using var r10 = DepthDofFilter.ApplyDepthDof(input, depth3Ch, 0.4, 0.5);

            Assert.Equal(64, r1.Width);
            Assert.Equal(64, r10.Height);
            Assert.Equal(3, r10.Channels());
        }
    }

    private static Mat CreateCheckerboard(int width, int height)
    {
        Mat m = new Mat(height, width, MatType.CV_8UC3);
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                bool white = ((x / 8) + (y / 8)) % 2 == 0;
                byte v = white ? (byte)230 : (byte)25;
                m.Set(y, x, new Vec3b(v, v, v));
            }
        }
        return m;
    }
}
