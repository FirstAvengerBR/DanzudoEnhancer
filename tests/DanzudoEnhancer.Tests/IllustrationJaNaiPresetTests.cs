using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Inference;
using DanzudoEnhancer.Core.Inference.Contracts;
using DanzudoEnhancer.Core.Media;
using DanzudoEnhancer.Core.Models;
using DanzudoEnhancer.Core.Pipelines;
using DanzudoEnhancer.Core.Presets;
using DanzudoEnhancer.UI.ViewModels;
using ImageMagick;
using OpenCvSharp;
using Xunit;

namespace DanzudoEnhancer.Tests;

public class IllustrationJaNaiPresetTests
{
    private const string PresetName = "Anime / Ilustração 2D HD (IllustrationJaNai V3 DAT2)";

    [Fact]
    public async Task ModelCatalog_AndLocalStore_ShouldHaveIllustrationJaNaiV3ModelsInstalledAndVerified()
    {
        string[] expectedIds =
        {
            "4x-illustrationjanai-v3-dat2",
            "4x-illustrationjanai-v3-fdat-m",
            "4x-illustrationjanai-v3-fdat-xl",
            "2x-illustrationjanai-v3-fdat-m"
        };

        using var manager = new ModelManagerService(AssetPaths.Default);

        foreach (string id in expectedIds)
        {
            ModelEntry? entry = ModelCatalog.FindModel(id);
            Assert.NotNull(entry);
            Assert.Equal(ModelCategory.UpscaleAnime, entry!.Category);
            Assert.Equal(ModelInstallStatus.Installed, manager.GetStatus(id));
            Assert.True(await manager.VerifyModelIntegrityAsync(id), $"Falha na integridade SHA-256 do modelo '{id}'.");
        }
    }

    [Fact]
    public void PresetCatalog_AndInspector_ShouldExposeIllustrationJaNaiV3Dat2Preset()
    {
        ImagePreset? preset = PresetCatalog.ImagePresets.FirstOrDefault(p => p.Name == PresetName);
        Assert.NotNull(preset);
        Assert.Equal(ProcessingCategory.Upscale2xAnime, preset!.Category);
        Assert.Equal("4x-illustrationjanai-v3-dat2", preset.UpscaleModelName);
        Assert.Equal("4x-illustrationjanai-v3-fdat-m", preset.AlphaUpscaleModelName);
        Assert.Equal("bf16", preset.PrecisionOverride);
        Assert.Equal(0, preset.TileSize);
        Assert.True(preset.RgbaPreBleedTransparent);
        Assert.Equal(64, preset.CropOpaqueBboxAlignPx);
        Assert.Equal("lanczos", preset.DownscaleFrom4xFilter);
        Assert.Equal(4.5, preset.CudaEmptyCacheGb);

        var inspector = new InspectorViewModel();
        inspector.ApplyImagePreset(preset);

        Assert.True(inspector.IsNeuralAlphaActive);
        Assert.Contains("BF16", inspector.NeuralAlphaStatusBadge);
        Assert.Contains("FDAT-M", inspector.NeuralAlphaStatusBadge);
        Assert.Contains("Lanczos", inspector.NeuralAlphaStatusBadge);

        ImageProcessingOptions opts = inspector.BuildImageOptions("in.png", "out.png");
        Assert.Equal(ProcessingCategory.Upscale2xAnime, opts.Category);
        Assert.Equal("4x-illustrationjanai-v3-dat2", opts.UpscaleModelName);
        Assert.Equal("4x-illustrationjanai-v3-fdat-m", opts.AlphaUpscaleModelName);
        Assert.Equal("bf16", opts.PrecisionOverride);
        Assert.Equal(0, opts.TileSize);
        Assert.True(opts.RgbaPreBleedTransparent);
        Assert.Equal(64, opts.CropOpaqueBboxAlignPx);
        Assert.Equal("lanczos", opts.DownscaleFrom4xFilter);
        Assert.Equal(4.5, opts.CudaEmptyCacheGb);
    }

    [Fact]
    public async Task ImagePipeline_Rtx5070_IllustrationJaNaiV3RgbaSprite_ShouldUpscale2xWithNeuralAlphaAndNoDarkHalo()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"danzudo_janai_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string inputPng = Path.Combine(tempDir, "sprite_133x117.png");
        string outputPng = Path.Combine(tempDir, "sprite_2x.png");

        try
        {
            // Deliberately non-multiple-of-16 dimensions (133x117) with fully transparent (0,0,0,0) outer margin
            // and bright vibrant 2D illustration subject in the center to validate:
            // 1) multiple-of-16 padding for DAT2/FDAT_M
            // 2) 64px-aligned opaque bbox crop
            // 3) RGB pre-bleed into transparent pixels (no dark halo at semi-transparent edges)
            // 4) dedicated FDAT_M neural Alpha upscaling + 4x->2x Lanczos supersampling in BF16 on RTX 5070
            const int srcW = 133;
            const int srcH = 117;
            byte[] bgra = new byte[srcW * srcH * 4];
            double cx = srcW / 2.0;
            double cy = srcH / 2.0;
            const double radius = 26.0;

            for (int y = 0; y < srcH; y++)
            {
                for (int x = 0; x < srcW; x++)
                {
                    int idx = (y * srcW + x) * 4;
                    double dx = x - cx;
                    double dy = y - cy;
                    double dist = Math.Sqrt(dx * dx + dy * dy);
                    if (dist <= radius)
                    {
                        // Bright cyan/white anime-style fill + soft highlight ring
                        bool innerHighlight = dist < 11.0;
                        bgra[idx] = 250;                         // B
                        bgra[idx + 1] = (byte)(innerHighlight ? 245 : 230); // G
                        bgra[idx + 2] = (byte)(innerHighlight ? 255 : 190); // R
                        bgra[idx + 3] = 255;                     // A
                    }
                    else
                    {
                        // Worst-case black transparent background (0,0,0,0) to stress-test pre-bleed!
                        bgra[idx] = 0;
                        bgra[idx + 1] = 0;
                        bgra[idx + 2] = 0;
                        bgra[idx + 3] = 0;
                    }
                }
            }

            using (var srcImg = new MagickImage())
            {
                srcImg.ReadPixels(bgra, new PixelReadSettings(srcW, srcH, StorageType.Char, PixelMapping.BGRA));
                srcImg.Format = MagickFormat.Png32;
                await srcImg.WriteAsync(inputPng);
            }

            ImagePreset preset = PresetCatalog.ImagePresets.First(p => p.Name == PresetName);
            var inspector = new InspectorViewModel();
            inspector.ApplyImagePreset(preset);
            ImageProcessingOptions opts = inspector.BuildImageOptions(inputPng, outputPng);
            opts.ExportFormat = ImageExportFormat.Png;
            opts.PreserveAlpha = true;

            using var spandrel = new SpandrelCudaEngine(AssetPaths.Default);
            using var modelManager = new ModelManagerService(AssetPaths.Default);
            var ncnn = new NcnnVulkanEngine(AssetPaths.Default);
            var router = new InferenceRouter(spandrel, ncnn, modelManager);
            var io = new ImageIoService();
            using var pipeline = new ImagePipeline(ncnnEngine: ncnn, assetPaths: AssetPaths.Default, router: router, imageIo: io);

            await pipeline.ProcessImageFileAsync(opts);

            Assert.True(File.Exists(opts.OutputPath), "Arquivo PNG de saída não foi gravado.");

            using LoadedImagePackage result = io.LoadImageWithMetadata(opts.OutputPath);
            int outW = result.BgrMat.Width;
            int outH = result.BgrMat.Height;
            Assert.Equal(srcW * 2, outW);
            Assert.Equal(srcH * 2, outH);
            Assert.True(result.Metadata.HadAlpha, "Canal alfa deve ser preservado no PNG de saída.");
            Assert.NotNull(result.AlphaMat);

            Mat alpha = result.AlphaMat!;
            // Corners must remain fully transparent
            Assert.True(alpha.At<byte>(2, 2) <= 5, $"Canto superior esquerdo deveria ser transparente, obtido alfa={alpha.At<byte>(2, 2)}.");
            Assert.True(alpha.At<byte>(outH - 3, outW - 3) <= 5, $"Canto inferior direito deveria ser transparente, obtido alfa={alpha.At<byte>(outH - 3, outW - 3)}.");

            // Center must remain fully opaque and bright
            int midY = outH / 2;
            int midX = outW / 2;
            byte centerAlpha = alpha.At<byte>(midY, midX);
            Vec3b centerBgr = result.BgrMat.At<Vec3b>(midY, midX);
            Assert.True(centerAlpha >= 250, $"Centro da ilustração deveria ser opaco, obtido alfa={centerAlpha}.");
            Assert.True(centerBgr.Item0 > 180 && centerBgr.Item1 > 180 && centerBgr.Item2 > 180,
                $"Cor do centro preservada esperada clara/vibrante, obtido BGR=({centerBgr.Item0},{centerBgr.Item1},{centerBgr.Item2}).");

            // Verify semi-transparent silhouette edge pixels do NOT have a dark black halo
            double edgeLumSum = 0.0;
            int edgeCount = 0;
            for (int y = 0; y < outH; y++)
            {
                for (int x = 0; x < outW; x++)
                {
                    byte a = alpha.At<byte>(y, x);
                    if (a >= 25 && a <= 230)
                    {
                        Vec3b px = result.BgrMat.At<Vec3b>(y, x);
                        edgeLumSum += (px.Item0 + px.Item1 + px.Item2) / 3.0;
                        edgeCount++;
                    }
                }
            }

            Assert.True(edgeCount > 0, "Silhueta deveria possuir pixels de borda suavizados.");
            double meanEdgeLum = edgeLumSum / edgeCount;
            Assert.True(meanEdgeLum > 110.0,
                $"Borda semi-transparente apresentou halo escuro inesperado (luminância média={meanEdgeLum:0.1}, esperado > 110).");
        }
        finally
        {
            try { if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }
}
