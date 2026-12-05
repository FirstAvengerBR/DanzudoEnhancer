using System;
using System.IO;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Filters;
using DanzudoEnhancer.Core.Media;
using DanzudoEnhancer.Core.Models;
using DanzudoEnhancer.Core.Pipelines;
using ImageMagick;
using OpenCvSharp;
using Xunit;

namespace DanzudoEnhancer.Tests;

public class PhotoPipelineProTests
{
    [Fact]
    public async Task ImageIoService_ShouldPreserveAlphaExifAndRgbOrder_AcrossFormats()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"danzudo_io_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        try
        {
            string srcPath = Path.Combine(tempDir, "source.png");
            // Create BGRA 80x60 image: R=220, G=90, B=30, A=128 (distinct R vs B to detect channel swap)
            byte[] srcBgra = new byte[80 * 60 * 4];
            for (int i = 0; i < 80 * 60; i++)
            {
                srcBgra[i * 4] = 30;      // B
                srcBgra[i * 4 + 1] = 90;  // G
                srcBgra[i * 4 + 2] = 220; // R
                srcBgra[i * 4 + 3] = 128; // A
            }

            using (var srcImg = new MagickImage())
            {
                srcImg.ReadPixels(srcBgra, new PixelReadSettings(80, 60, StorageType.Char, PixelMapping.BGRA));
                srcImg.Format = MagickFormat.Png32;
                var exif = new ExifProfile();
                exif.SetValue(ExifTag.Make, "DanzudoCamera");
                exif.SetValue(ExifTag.Model, "RTX5070");
                srcImg.SetProfile(exif);
                await srcImg.WriteAsync(srcPath);
            }

            var io = new ImageIoService();
            using var loaded = io.LoadImageWithMetadata(srcPath);

            Assert.True(loaded.Metadata.HadAlpha);
            Assert.NotNull(loaded.AlphaMat);
            Assert.NotNull(loaded.Metadata.ExifBytes);
            Assert.Equal(80, loaded.BgrMat.Width);
            Assert.Equal(60, loaded.BgrMat.Height);

            Vec3b bgrPx = loaded.BgrMat.At<Vec3b>(30, 40);
            Assert.Equal(30, bgrPx.Item0);
            Assert.Equal(90, bgrPx.Item1);
            Assert.Equal(220, bgrPx.Item2);
            Assert.Equal(128, loaded.AlphaMat!.At<byte>(30, 40));

            foreach (var fmt in new[] { ImageExportFormat.Png, ImageExportFormat.Png16, ImageExportFormat.WebP, ImageExportFormat.Tiff16, ImageExportFormat.Avif, ImageExportFormat.Jpeg })
            {
                var opts = new ImageProcessingOptions
                {
                    OutputPath = Path.Combine(tempDir, $"out_{fmt}.png"),
                    ExportFormat = fmt,
                    ExportQuality = 95,
                    PreserveMetadata = true,
                    PreserveAlpha = true
                };

                string saved = await io.SaveImageWithMetadataAsync(loaded.BgrMat, loaded.AlphaMat, loaded.Metadata, opts);
                Assert.True(File.Exists(saved), $"Arquivo não foi salvo para formato {fmt}.");

                using var checkImg = new MagickImage(saved);
                Assert.Equal(80u, checkImg.Width);
                Assert.Equal(60u, checkImg.Height);

                byte[] px = checkImg.GetPixelsUnsafe().ToByteArray(40, 30, 1, 1, PixelMapping.RGBA)!;
                Assert.True(px[0] > px[2] + 120, $"Canais R/B invertidos no formato {fmt}: R={px[0]}, G={px[1]}, B={px[2]}");

                if (fmt != ImageExportFormat.Jpeg)
                {
                    Assert.True(px[3] is >= 115 and <= 140, $"Alpha não preservado no formato {fmt}: esperado ~128, obtido {px[3]}");
                }

                var outExif = checkImg.GetExifProfile();
                if (fmt == ImageExportFormat.Tiff16)
                {
                    var outXmp = checkImg.GetXmpProfile();
                    string xmpText = outXmp != null ? System.Text.Encoding.UTF8.GetString(outXmp.ToByteArray()) : string.Empty;
                    string? tiffMake = outExif?.GetValue(ExifTag.Make)?.Value ?? checkImg.GetAttribute("tiff:make");
                    Assert.True(
                        string.Equals(tiffMake, "DanzudoCamera", StringComparison.Ordinal) ||
                        xmpText.Contains("<tiff:Make>DanzudoCamera</tiff:Make>", StringComparison.Ordinal),
                        $"Metadados de câmera não preservados no TIFF16 (tiff:make={tiffMake}, xmpLen={xmpText.Length}).");
                }
                else
                {
                    Assert.True(outExif != null, $"EXIF nulo no formato {fmt}.");
                    Assert.Equal("DanzudoCamera", outExif!.GetValue(ExifTag.Make)?.Value);
                }
            }
        }
        finally
        {
            try { if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public void SubjectFocusFilter_ShouldBlurAndDesaturateBackground_WhilePreservingSubject()
    {
        using Mat src = new Mat(128, 128, MatType.CV_8UC3);
        int h = src.Height;
        int w = src.Width;
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                bool check = ((x / 6) + (y / 6)) % 2 == 0;
                src.Set(y, x, check ? new Vec3b(20, 40, 235) : new Vec3b(230, 200, 20));
            }
        }

        using Mat mask = new Mat(128, 128, MatType.CV_32FC1);
        mask[new Rect(0, 0, 64, 128)].SetTo(new Scalar(1.0));
        mask[new Rect(64, 0, 64, 128)].SetTo(new Scalar(0.0));

        using Mat result = SubjectFocusFilter.ApplySubjectFocus(
            src, mask,
            subjectFocusStrength: 0.4,
            backgroundBlurStrength: 0.7,
            backgroundDesat: 0.8);

        using Mat subjRegion = new Mat(result, new Rect(8, 8, 44, 112));
        using Mat bgRegion = new Mat(result, new Rect(76, 8, 44, 112));

        Cv2.MeanStdDev(subjRegion, out _, out Scalar subjStd);
        Cv2.MeanStdDev(bgRegion, out _, out Scalar bgStd);

        Assert.True(subjStd.Val2 > bgStd.Val2 + 20.0,
            $"Sujeito ({subjStd.Val2:0.0}) deve ficar muito mais nítido que o fundo ({bgStd.Val2:0.0}).");

        using Mat subjHsv = new Mat();
        using Mat bgHsv = new Mat();
        Cv2.CvtColor(subjRegion, subjHsv, ColorConversionCodes.BGR2HSV);
        Cv2.CvtColor(bgRegion, bgHsv, ColorConversionCodes.BGR2HSV);
        Scalar subjMean = Cv2.Mean(subjHsv);
        Scalar bgMean = Cv2.Mean(bgHsv);

        Assert.True(subjMean.Val1 > bgMean.Val1 + 40.0,
            $"Fundo deveria perder saturação: sujeito S={subjMean.Val1:0.0}, fundo S={bgMean.Val1:0.0}.");
    }

    [Fact]
    public void DepthDofFilter_OpticalDiskBokeh_ShouldInvertFocusWhenFocusDepthChanges()
    {
        using Mat src = new Mat(128, 128, MatType.CV_8UC3);
        for (int y = 0; y < 128; y++)
        {
            for (int x = 0; x < 128; x++)
            {
                byte v = (((x / 8) + (y / 8)) % 2 == 0) ? (byte)235 : (byte)20;
                src.Set(y, x, new Vec3b(v, v, v));
            }
        }

        using Mat depth = new Mat(128, 128, MatType.CV_32FC1);
        depth[new Rect(0, 0, 64, 128)].SetTo(new Scalar(0.1));
        depth[new Rect(64, 0, 64, 128)].SetTo(new Scalar(0.9));

        using Mat focusFar = DepthDofFilter.ApplyDepthDof(src, depth, strength: 0.75, focusDepth: 0.9);
        using Mat leftReg = new Mat(focusFar, new Rect(8, 8, 44, 112));
        using Mat rightReg = new Mat(focusFar, new Rect(76, 8, 44, 112));

        Cv2.MeanStdDev(leftReg, out _, out Scalar leftStd);
        Cv2.MeanStdDev(rightReg, out _, out Scalar rightStd);

        Assert.True(rightStd.Val0 > leftStd.Val0 + 5.0,
            $"Com foco em 0.9, região direita ({rightStd.Val0:0.0}) deve ficar mais nítida que esquerda ({leftStd.Val0:0.0}).");
    }

    [Fact]
    public void PhotographicFilters_FilmGrain_ShouldBeDeterministicAndAddMidtoneTexture()
    {
        using Mat gray = new Mat(96, 96, MatType.CV_8UC3, new Scalar(128, 128, 128));
        using Mat g1 = PhotographicFilters.ApplyFilmGrain(gray, strength: 0.25, seed: 77);
        using Mat g2 = PhotographicFilters.ApplyFilmGrain(gray, strength: 0.25, seed: 77);

        using Mat diff = new Mat();
        Cv2.Absdiff(g1, g2, diff);
        Assert.Equal(0.0, Cv2.Mean(diff).Val0);

        Cv2.MeanStdDev(g1, out _, out Scalar std);
        Assert.True(std.Val0 > 1.0 && std.Val0 < 25.0, $"Desvio padrão do grão inesperado: {std.Val0:0.00}");
    }

    [Fact]
    public async Task ImagePipeline_RegionOfInterest_ShouldProcessExactRoiAtNativeResolution()
    {
        using Mat src = new Mat(256, 256, MatType.CV_8UC3, new Scalar(100, 120, 140));
        using var pipeline = new ImagePipeline();

        var opts = new ImageProcessingOptions
        {
            Category = ProcessingCategory.Original,
            EnableUpscale = false,
            EnableDenoise = true,
            DenoiseStrength = 0.1,
            EnableSharpen = true,
            SharpenStrength = 0.2,
            EnableClarity = true,
            ClarityStrength = 0.15,
            EnableFilmGrain = true,
            FilmGrainStrength = 0.08,
            RegionOfInterest = (64, 48, 96, 80)
        };

        using Mat roiResult = await pipeline.ProcessMatAsync(src, opts);
        Assert.Equal(96, roiResult.Width);
        Assert.Equal(80, roiResult.Height);
    }
}
