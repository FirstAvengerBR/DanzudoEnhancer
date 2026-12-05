using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Filters;
using DanzudoEnhancer.Core.Inference;
using DanzudoEnhancer.Core.Inference.Contracts;
using DanzudoEnhancer.Core.Media;
using DanzudoEnhancer.Core.Models;
using DanzudoEnhancer.Core.Pipelines;
using DanzudoEnhancer.Core.Presets;
using DanzudoEnhancer.UI.ViewModels;
using Microsoft.Extensions.DependencyInjection;
using OpenCvSharp;
using Xunit;

namespace DanzudoEnhancer.Tests;

public class QualityAndStressQaTests
{
    [Fact]
    public void ImageQualityMetrics_PsnrAndSsim_ShouldBeExactForIdenticalAndDegradedImages()
    {
        using Mat reference = CreateRichPatternImage(160, 160);
        using Mat copy = reference.Clone();

        Assert.True(double.IsPositiveInfinity(ImageQualityMetrics.ComputePsnr(reference, copy)));
        Assert.InRange(ImageQualityMetrics.ComputeSsim(reference, copy), 0.9999, 1.0);

        // Mild degradation (slight blur)
        using Mat mild = new Mat();
        Cv2.GaussianBlur(reference, mild, new Size(3, 3), 0.8);
        double psnrMild = ImageQualityMetrics.ComputePsnr(reference, mild);
        double ssimMild = ImageQualityMetrics.ComputeSsim(reference, mild);

        // Heavy degradation (strong blur + brightness shift)
        using Mat heavy = new Mat();
        Cv2.GaussianBlur(reference, heavy, new Size(15, 15), 5.0);
        Cv2.Add(heavy, new Scalar(35, 35, 35), heavy);
        double psnrHeavy = ImageQualityMetrics.ComputePsnr(reference, heavy);
        double ssimHeavy = ImageQualityMetrics.ComputeSsim(reference, heavy);

        Assert.True(psnrMild > psnrHeavy + 5.0, $"PSNR leve ({psnrMild:0.0}) deve ser muito maior que pesado ({psnrHeavy:0.0}).");
        Assert.True(ssimMild > ssimHeavy + 0.15, $"SSIM leve ({ssimMild:0.000}) deve ser muito maior que pesado ({ssimHeavy:0.000}).");
    }

    [Fact]
    public async Task ImagePipeline_IdentityParameters_ShouldBeBitExact()
    {
        using Mat src = CreateRichPatternImage(192, 192);
        using var pipeline = new ImagePipeline();

        var identityOpts = new ImageProcessingOptions
        {
            Category = ProcessingCategory.Original,
            EnableUpscale = false,
            EnableDeHaze = false,
            EnableDenoise = false,
            EnableSharpen = false,
            EnableClarity = false,
            EnableColor = false,
            EnableTonemap = false,
            EnableWhiteBalance = false,
            EnableSubjectFocus = false,
            EnableDepthDof = false,
            EnableFaceRestore = false,
            EnableFilmGrain = false,
            EnableVignette = false,
            Gamma = 1.0,
            Saturation = 1.0,
            Contrast = 1.0,
            Vibrance = 0.0
        };

        using Mat output = await pipeline.ProcessMatAsync(src, identityOpts);
        Assert.True(double.IsPositiveInfinity(ImageQualityMetrics.ComputePsnr(src, output)));
        Assert.InRange(ImageQualityMetrics.ComputeSsim(src, output), 0.9999, 1.0);
    }

    [Fact]
    public void FilterPipeline_MemoryStress_50Iterations_ShouldNotLeakManagedMemory()
    {
        using Mat src = CreateRichPatternImage(640, 480);

        // Warmup once
        RunAllFiltersOnce(src, 0);
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        long memBefore = GC.GetTotalMemory(forceFullCollection: true);

        for (int i = 1; i <= 50; i++)
        {
            RunAllFiltersOnce(src, i);
        }

        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        long memAfter = GC.GetTotalMemory(forceFullCollection: true);

        double deltaMb = (memAfter - memBefore) / (1024.0 * 1024.0);
        Assert.True(deltaMb < 45.0, $"Possível vazamento de memória gerenciada após 50 iterações: +{deltaMb:0.1} MB.");
    }

    [Fact]
    public void PooledVideoFrame_RoundTrip_ShouldBeBitExactAcrossContinuousAndSubMat()
    {
        using Mat full = CreateRichPatternImage(200, 140);
        using Mat sub = new Mat(full, new Rect(17, 13, 121, 95)); // Non-continuous odd-sized SubMat!
        Assert.False(sub.IsContinuous());

        using var frameFull = PooledVideoFrame.FromMat(full, 0);
        using Mat restoredFull = frameFull.ToMat();
        Assert.True(double.IsPositiveInfinity(ImageQualityMetrics.ComputePsnr(full, restoredFull)));

        using var frameSub = PooledVideoFrame.FromMat(sub, 1);
        using Mat restoredSub = frameSub.ToMat();
        using Mat subClone = sub.Clone();
        Assert.True(double.IsPositiveInfinity(ImageQualityMetrics.ComputePsnr(subClone, restoredSub)));

        // Double Dispose must be idempotent and safe
        frameSub.Dispose();
        frameSub.Dispose();
    }

    [Fact]
    public void DiContainer_FullStudioComposition_ShouldResolveAllViewModelsAndDisposeCleanly()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), $"danzudo_di_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempRoot);

        try
        {
            var services = new ServiceCollection();
            services.AddSingleton(_ => new AssetPaths(tempRoot));
            services.AddSingleton<SettingsService>();
            services.AddSingleton<UserPresetStore>();
            services.AddSingleton<NvmlMonitor>();
            services.AddSingleton<FFmpegService>();
            services.AddSingleton<ImageIoService>();
            services.AddSingleton<NcnnVulkanEngine>();
            services.AddSingleton<PythonWorkerBridge>();
            services.AddSingleton<ModelManagerService>();
            services.AddSingleton<SpandrelCudaEngine>();
            services.AddSingleton<InferenceRouter>();
            services.AddSingleton(sp => new OnnxDirectMlEngine(0, sp.GetRequiredService<AssetPaths>()));
            services.AddSingleton<ImagePipeline>();
            services.AddSingleton<VideoPipeline>();
            services.AddSingleton(sp => new TelemetryViewModel(
                sp.GetRequiredService<NvmlMonitor>(),
                sp.GetRequiredService<SettingsService>(),
                enableLivePolling: false));
            services.AddSingleton<CanvasViewModel>();
            services.AddSingleton<InspectorViewModel>();
            services.AddSingleton<VideoTimelineViewModel>();
            services.AddSingleton<BatchQueueViewModel>();
            services.AddSingleton<PresetViewModel>();
            services.AddSingleton<SettingsViewModel>();
            services.AddSingleton<ModelManagerViewModel>();
            services.AddSingleton<MainViewModel>();

            using var sp = services.BuildServiceProvider();
            var mainVm = sp.GetRequiredService<MainViewModel>();

            Assert.NotNull(mainVm.Telemetry);
            Assert.NotNull(mainVm.Canvas);
            Assert.NotNull(mainVm.Inspector);
            Assert.NotNull(mainVm.Timeline);
            Assert.NotNull(mainVm.Queue);
            Assert.NotNull(mainVm.Presets);
            Assert.NotNull(mainVm.Settings);
            Assert.NotNull(mainVm.ModelManager);
            Assert.NotEmpty(mainVm.Presets.VisiblePresets);
            Assert.NotEmpty(mainVm.Inspector.AvailableCategories);
        }
        finally
        {
            try { if (Directory.Exists(tempRoot)) Directory.Delete(tempRoot, recursive: true); } catch { }
        }
    }

    [Fact]
    public void ModelCatalog_Phase5_ShouldIncludeHatDatSeedVr2AndRifeWithValidMetadata()
    {
        string[] expectedIds = { "4x-nomos8k-hat-l", "4x-nomos8k-dat", "seedvr2-3b-fp8", "rife-v4.26", "4x-ultrasharp-v2" };
        foreach (string id in expectedIds)
        {
            var entry = ModelCatalog.FindModel(id);
            Assert.NotNull(entry);
            Assert.StartsWith("https://", entry!.DownloadUrl);
            Assert.True(entry.EstimatedSizeMb > 0.1);
            Assert.False(string.IsNullOrWhiteSpace(entry.DisplayName));
        }

        string label = ModelCatalog.GetCategoryDisplayName(ModelCategory.DiffusionVsr);
        Assert.Contains("Diffusion VSR", label);
    }

    [Fact]
    public async Task DiffusionVsrModule_ShouldReportBlackwellFp8CapabilitiesViaWorker()
    {
        using var engine = new SpandrelCudaEngine();
        if (!engine.IsAvailable)
            return;

        var caps = await engine.GetDiffusionCapabilitiesAsync();
        Assert.True(caps.CudaAvailable, $"Esperava CUDA ativo na RTX 5070: {caps.SummaryPtBr}");
        Assert.True(caps.Bf16Supported, "Esperava suporte BF16 na RTX 5070.");
        Assert.True(caps.Fp8Supported, "Esperava suporte nativo FP8 (e4m3fn) na arquitetura Blackwell sm_120.");
        Assert.InRange(caps.RecommendedTileSize, 384, 1024);
        Assert.True(caps.VramTotalGb >= 10.0, $"VRAM detectada inesperada: {caps.VramTotalGb:0.0} GB");
        Assert.False(string.IsNullOrWhiteSpace(caps.SummaryPtBr));
    }

    private static void RunAllFiltersOnce(Mat src, int seed)
    {
        using Mat m1 = DeHazeFilter.ApplyDeHaze(src, 0.35);
        using Mat m2 = PhotographicFilters.ApplyDenoise(m1, 0.12);
        using Mat m3 = PhotographicFilters.ApplyColorCorrection(m2, 0.25);
        using Mat m4 = PhotographicFilters.ApplyWhiteBalance(m3, 0.12, -0.05);
        using Mat m5 = PhotographicFilters.ApplyTonemap(m4, 0.10);
        using Mat m6 = PhotographicFilters.ApplyClarity(m5, 0.15);
        using Mat m7 = PhotographicFilters.ApplySharpen(m6, 0.28);
        using Mat m8 = PhotographicFilters.ApplyLookAdjustments(m7, 1.02, 1.06, 1.08, 0.12);
        using Mat m9 = PhotographicFilters.ApplyFilmGrain(m8, 0.06, seed: 42 + seed);
        using Mat m10 = PhotographicFilters.ApplyVignette(m9, 0.14);
        Assert.Equal(src.Width, m10.Width);
    }

    private static Mat CreateRichPatternImage(int width, int height)
    {
        Mat img = new Mat(height, width, MatType.CV_8UC3);
        int h = img.Height;
        int w = img.Width;
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                byte b = (byte)((x * 3 + y) % 255);
                byte g = (byte)((x + y * 2) % 255);
                byte r = (byte)((Math.Sin(x * 0.08) * 100 + 128));
                img.Set(y, x, new Vec3b(b, g, r));
            }
        }
        Cv2.Circle(img, new Point(w / 2, h / 2), Math.Min(w, h) / 4, new Scalar(40, 210, 240), -1);
        Cv2.Rectangle(img, new Rect(w / 6, h / 6, w / 5, h / 5), new Scalar(230, 80, 40), 2);
        return img;
    }
}
