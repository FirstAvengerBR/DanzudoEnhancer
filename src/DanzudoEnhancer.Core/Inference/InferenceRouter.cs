using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Models;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Inference;

/// <summary>
/// Routes AI inference requests to the best available backend (PyTorch CUDA Spandrel -> NCNN Vulkan -> explicit fallback).
/// Supports true 1X restoration as well as 2X and 4X upscaling.
/// </summary>
public class InferenceRouter
{
    private readonly SpandrelCudaEngine _spandrelEngine;
    private readonly NcnnVulkanEngine _ncnnEngine;
    private readonly ModelManagerService _modelManager;
    private readonly SettingsService? _settingsService;

    public SpandrelCudaEngine SpandrelEngine => _spandrelEngine;
    public ModelManagerService ModelManager => _modelManager;

    public InferenceRouter(
        SpandrelCudaEngine spandrelEngine,
        NcnnVulkanEngine ncnnEngine,
        ModelManagerService modelManager,
        SettingsService? settingsService = null)
    {
        _spandrelEngine = spandrelEngine;
        _ncnnEngine = ncnnEngine;
        _modelManager = modelManager;
        _settingsService = settingsService;
    }

    public async Task<(Mat Result, string BackendUsed)> RunUpscaleOrRestoreAsync(
        Mat src,
        ProcessingCategory category,
        string modelId,
        int tileSize,
        int tileOverlap,
        IProgress<double>? progress = null,
        Action<string>? logCallback = null,
        CancellationToken cancellationToken = default,
        string? precisionOverride = null,
        string downscaleFilter = "area",
        double cudaEmptyCacheGb = 4.5)
    {
        if (category == ProcessingCategory.Original)
            return (src.Clone(), "Original");

        int targetScale = category.GetScale();
        string effectiveModelId = string.IsNullOrWhiteSpace(modelId)
            ? ModelCatalog.GetDefaultModelForCategory(category)
            : modelId;

        string? installedPath = _modelManager.ResolveInstalledModelPath(effectiveModelId);
        string precision = !string.IsNullOrWhiteSpace(precisionOverride)
            ? precisionOverride
            : (_settingsService?.Current.PrecisionMode ?? "Auto");

        // 1. Primary RTX 5070 Backend: Persistent PyTorch CUDA + Spandrel (Shared Memory IPC)
        if (!string.IsNullOrEmpty(installedPath) && File.Exists(installedPath) && _spandrelEngine.IsAvailable)
        {
            logCallback?.Invoke($"Executando '{effectiveModelId}' ({targetScale}X) via Spandrel CUDA (RTX)...");
            Mat result = targetScale == 1
                ? await _spandrelEngine.Restore1xAsync(src, installedPath, tileSize, tileOverlap, precision, progress, cancellationToken).ConfigureAwait(false)
                : await _spandrelEngine.UpscaleAsync(src, installedPath, targetScale, tileSize, tileOverlap, precision, downscaleFilter, cudaEmptyCacheGb, progress, cancellationToken).ConfigureAwait(false);

            return (result, _spandrelEngine.BackendName);
        }

        // 2. Portable Fallback: NCNN Vulkan (for 2X/4X Real-ESRGAN models when external binary is present)
        if (targetScale > 1 && _ncnnEngine.IsRealEsrganAvailable &&
            effectiveModelId.StartsWith("realesrgan", StringComparison.OrdinalIgnoreCase))
        {
            logCallback?.Invoke($"Executando fallback NCNN Vulkan ({effectiveModelId} {targetScale}X)...");
            string tempIn = Path.Combine(Path.GetTempPath(), $"danzudo_up_in_{Guid.NewGuid():N}.png");
            string tempOut = Path.Combine(Path.GetTempPath(), $"danzudo_up_out_{Guid.NewGuid():N}.png");
            try
            {
                Cv2.ImWrite(tempIn, src);
                await _ncnnEngine.RunRealEsrganAsync(
                    tempIn,
                    tempOut,
                    effectiveModelId,
                    targetScale,
                    tileSize,
                    gpuId: 0,
                    progress: progress,
                    logCallback: logCallback,
                    cancellationToken: cancellationToken).ConfigureAwait(false);

                if (File.Exists(tempOut))
                {
                    Mat upscaled = Cv2.ImRead(tempOut, ImreadModes.Color);
                    if (!upscaled.Empty())
                        return (upscaled, "NCNN Vulkan");
                    upscaled.Dispose();
                }
            }
            finally
            {
                try { if (File.Exists(tempIn)) File.Delete(tempIn); } catch { }
                try { if (File.Exists(tempOut)) File.Delete(tempOut); } catch { }
            }
        }

        // 3. Explicit Fallback (never silent!)
        if (string.IsNullOrEmpty(installedPath))
        {
            logCallback?.Invoke($"AVISO: O modelo '{effectiveModelId}' ainda não está baixado. Clique em 'Modelos de IA' na barra superior para baixar com 1 clique.");
        }
        else if (!_spandrelEngine.IsAvailable)
        {
            logCallback?.Invoke("AVISO: Motor Python CUDA/Spandrel indisponível neste ambiente.");
        }

        if (targetScale > 1)
        {
            logCallback?.Invoke($"Aplicando redimensionamento Bicúbico {targetScale}X temporário (sem IA).");
            Mat bicubic = new Mat();
            Cv2.Resize(src, bicubic, new Size(src.Width * targetScale, src.Height * targetScale), 0, 0, InterpolationFlags.Cubic);
            return (bicubic, "Bicúbico (Fallback)");
        }

        return (src.Clone(), "Sem IA (Modelo não instalado)");
    }

    public async Task<(Mat ResultBgr, Mat ResultAlpha, string BackendUsed)> RunUpscaleRgbaAsync(
        Mat srcBgr,
        Mat srcAlpha,
        ProcessingCategory category,
        string rgbModelId,
        string? alphaModelId,
        int tileSize,
        int tileOverlap,
        string? precisionOverride = null,
        bool preBleedRgbIntoTransparent = true,
        int cropOpaqueBboxAlignPx = 64,
        string downscaleFilter = "lanczos",
        double cudaEmptyCacheGb = 4.5,
        IProgress<double>? progress = null,
        Action<string>? logCallback = null,
        CancellationToken cancellationToken = default)
    {
        if (category == ProcessingCategory.Original)
            return (srcBgr.Clone(), srcAlpha.Clone(), "Original");

        int targetScale = category.GetScale();
        string effectiveRgbId = string.IsNullOrWhiteSpace(rgbModelId)
            ? ModelCatalog.GetDefaultModelForCategory(category)
            : rgbModelId;

        string? rgbPath = _modelManager.ResolveInstalledModelPath(effectiveRgbId);
        string? alphaPath = !string.IsNullOrWhiteSpace(alphaModelId)
            ? _modelManager.ResolveInstalledModelPath(alphaModelId)
            : null;
        string precision = !string.IsNullOrWhiteSpace(precisionOverride)
            ? precisionOverride
            : (_settingsService?.Current.PrecisionMode ?? "Auto");

        if (!string.IsNullOrEmpty(rgbPath) && File.Exists(rgbPath) && _spandrelEngine.IsAvailable)
        {
            string alphaInfo = !string.IsNullOrEmpty(alphaPath) ? alphaModelId! : "Lanczos";
            logCallback?.Invoke($"Executando RGBA Neural '{effectiveRgbId}' + Alfa '{alphaInfo}' ({targetScale}X) via Spandrel CUDA...");
            var (outBgr, outAlpha) = await _spandrelEngine.UpscaleRgbaAsync(
                srcBgr,
                srcAlpha,
                rgbPath,
                alphaPath,
                targetScale,
                tileSize,
                tileOverlap,
                precision,
                preBleedRgbIntoTransparent,
                cropOpaqueBboxAlignPx,
                downscaleFilter,
                cudaEmptyCacheGb,
                progress,
                cancellationToken).ConfigureAwait(false);
            return (outBgr, outAlpha, _spandrelEngine.BackendName);
        }

        // Safe fallback: upscale BGR via standard router and resize Alpha cleanly via Lanczos4
        var (fallbackBgr, backendUsed) = await RunUpscaleOrRestoreAsync(
            srcBgr,
            category,
            effectiveRgbId,
            tileSize,
            tileOverlap,
            progress,
            logCallback,
            cancellationToken,
            precisionOverride,
            downscaleFilter,
            cudaEmptyCacheGb).ConfigureAwait(false);

        Mat fallbackAlpha = new Mat();
        try
        {
            if (srcAlpha.Width != fallbackBgr.Width || srcAlpha.Height != fallbackBgr.Height)
                Cv2.Resize(srcAlpha, fallbackAlpha, new Size(fallbackBgr.Width, fallbackBgr.Height), 0, 0, InterpolationFlags.Lanczos4);
            else
                srcAlpha.CopyTo(fallbackAlpha);
            return (fallbackBgr, fallbackAlpha, backendUsed);
        }
        catch
        {
            fallbackBgr.Dispose();
            fallbackAlpha.Dispose();
            throw;
        }
    }

    public async Task<(Mat Result, int FacesRestored, bool UsedNeuralModel)> RunFaceRestoreAsync(
        Mat src,
        double strength,
        Action<string>? logCallback = null,
        CancellationToken cancellationToken = default)
    {
        if (strength <= 0.0)
            return (src.Clone(), 0, false);

        string? faceModelPath = _modelManager.ResolveInstalledModelPath("gfpgan-v1.4");
        string? detectorPath = _modelManager.ResolveInstalledModelPath("yunet-face-detector");

        // Auto-download tiny 230KB YuNet 5-point detector if GFPGAN is already installed
        if (!string.IsNullOrEmpty(faceModelPath) && string.IsNullOrEmpty(detectorPath))
        {
            try
            {
                logCallback?.Invoke("Baixando detector facial leve YuNet (230 KB) para alinhamento 5-pontos...");
                detectorPath = await _modelManager.DownloadModelAsync("yunet-face-detector", null, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                logCallback?.Invoke($"Aviso ao baixar detector YuNet: {ex.Message}");
            }
        }

        if (!string.IsNullOrEmpty(faceModelPath) &&
            !string.IsNullOrEmpty(detectorPath) &&
            _spandrelEngine.IsAvailable)
        {
            logCallback?.Invoke("Executando Restauração Facial (YuNet 5-pontos + GFPGAN CUDA)...");
            var (restored, count) = await _spandrelEngine.RestoreFacesFullAsync(
                src, faceModelPath, detectorPath, strength, cancellationToken).ConfigureAwait(false);
            return (restored, count, true);
        }

        if (string.IsNullOrEmpty(faceModelPath))
        {
            logCallback?.Invoke("AVISO: Modelo 'GFPGAN v1.4' não instalado. Baixe em 'Modelos de IA' para restauração facial neural.");
        }

        return (src.Clone(), 0, false);
    }
}
