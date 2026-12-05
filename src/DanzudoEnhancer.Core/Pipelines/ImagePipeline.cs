using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Filters;
using DanzudoEnhancer.Core.Inference;
using DanzudoEnhancer.Core.Media;
using DanzudoEnhancer.Core.Models;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Pipelines;

public class ImagePipeline : IDisposable
{
    private readonly NcnnVulkanEngine _ncnnEngine;
    private readonly OnnxDirectMlEngine _onnxEngine;
    private readonly PythonWorkerBridge _pythonBridge;
    private readonly InferenceRouter? _router;
    private readonly ImageIoService _imageIo;
    private readonly FFmpegService? _ffmpegService;
    private readonly AssetPaths _assetPaths;
    private readonly bool _ownsOnnxEngine;

    public ImagePipeline(
        NcnnVulkanEngine? ncnnEngine = null,
        OnnxDirectMlEngine? onnxEngine = null,
        PythonWorkerBridge? pythonBridge = null,
        AssetPaths? assetPaths = null,
        InferenceRouter? router = null,
        ImageIoService? imageIo = null,
        FFmpegService? ffmpegService = null)
    {
        _assetPaths = assetPaths ?? AssetPaths.Default;
        _ncnnEngine = ncnnEngine ?? new NcnnVulkanEngine(_assetPaths);
        _ownsOnnxEngine = onnxEngine == null;
        _onnxEngine = onnxEngine ?? new OnnxDirectMlEngine(paths: _assetPaths);
        _pythonBridge = pythonBridge ?? new PythonWorkerBridge(_assetPaths);
        _router = router;
        _imageIo = imageIo ?? new ImageIoService();
        _ffmpegService = ffmpegService;
    }

    public async Task ProcessImageFileAsync(
        ImageProcessingOptions options,
        IProgress<TelemetrySnapshot>? telemetry = null,
        Action<string>? logCallback = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (!File.Exists(options.InputPath))
            throw new FileNotFoundException($"Arquivo de entrada não encontrado: {options.InputPath}");

        logCallback?.Invoke($"Iniciando processamento de imagem: {Path.GetFileName(options.InputPath)}");

        using LoadedImagePackage loaded = _imageIo.LoadImageWithMetadata(options.InputPath);

        Mat? neuralAlpha = null;
        Mat? resizedFinal = null;

        try
        {
            using Mat processedMat = await ProcessMatCoreAsync(
                loaded.BgrMat,
                options,
                telemetry,
                logCallback,
                null,
                null,
                cancellationToken,
                loaded.AlphaMat,
                upscaledAlpha =>
                {
                    neuralAlpha?.Dispose();
                    neuralAlpha = upscaledAlpha;
                }).ConfigureAwait(false);

            Mat finalMat = processedMat;

            if (options.TargetLongEdge > 0)
            {
                int curMax = Math.Max(processedMat.Width, processedMat.Height);
                if (curMax != options.TargetLongEdge && curMax > 0)
                {
                    double ratio = (double)options.TargetLongEdge / curMax;
                    int newW = Math.Max(1, (int)Math.Round(processedMat.Width * ratio));
                    int newH = Math.Max(1, (int)Math.Round(processedMat.Height * ratio));
                    resizedFinal = new Mat();
                    var interp = ratio < 1.0 ? InterpolationFlags.Area : InterpolationFlags.Lanczos4;
                    Cv2.Resize(processedMat, resizedFinal, new Size(newW, newH), 0, 0, interp);
                    finalMat = resizedFinal;
                }
            }

            string savedPath = await _imageIo.SaveImageWithMetadataAsync(
                finalMat,
                neuralAlpha ?? loaded.AlphaMat,
                loaded.Metadata,
                options,
                _ffmpegService,
                cancellationToken).ConfigureAwait(false);

            options.OutputPath = savedPath;
            logCallback?.Invoke($"Imagem salva com sucesso em: {savedPath} ({finalMat.Width}x{finalMat.Height})");
        }
        finally
        {
            resizedFinal?.Dispose();
            neuralAlpha?.Dispose();
        }
    }

    public async Task<Mat> ProcessMatAsync(
        Mat src,
        ImageProcessingOptions options,
        IProgress<TelemetrySnapshot>? telemetry = null,
        Action<string>? logCallback = null,
        Mat? precomputedDepthMap = null,
        CancellationToken cancellationToken = default,
        Mat? precomputedSubjectMask = null)
    {
        cancellationToken.ThrowIfCancellationRequested();

        // True-Resolution 1:1 ROI Support with context padding to eliminate border artifacts
        if (options.RegionOfInterest.HasValue)
        {
            var roi = options.RegionOfInterest.Value;
            int rx = Math.Clamp(roi.X, 0, Math.Max(0, src.Width - 1));
            int ry = Math.Clamp(roi.Y, 0, Math.Max(0, src.Height - 1));
            int rw = Math.Clamp(roi.Width, 1, src.Width - rx);
            int rh = Math.Clamp(roi.Height, 1, src.Height - ry);

            const int pad = 32;
            int px0 = Math.Max(0, rx - pad);
            int py0 = Math.Max(0, ry - pad);
            int px1 = Math.Min(src.Width, rx + rw + pad);
            int py1 = Math.Min(src.Height, ry + rh + pad);

            var paddedRect = new Rect(px0, py0, px1 - px0, py1 - py0);
            using Mat paddedSrc = new Mat(src, paddedRect).Clone();

            Mat? paddedDepth = null;
            Mat? paddedSubject = null;
            try
            {
                if (precomputedDepthMap != null && !precomputedDepthMap.Empty() &&
                    precomputedDepthMap.Width == src.Width && precomputedDepthMap.Height == src.Height)
                {
                    paddedDepth = new Mat(precomputedDepthMap, paddedRect).Clone();
                }

                if (precomputedSubjectMask != null && !precomputedSubjectMask.Empty() &&
                    precomputedSubjectMask.Width == src.Width && precomputedSubjectMask.Height == src.Height)
                {
                    paddedSubject = new Mat(precomputedSubjectMask, paddedRect).Clone();
                }

                var subOpts = CloneOptionsWithoutRoi(options);
                using Mat processedPadded = await ProcessMatCoreAsync(
                    paddedSrc, subOpts, telemetry, logCallback, paddedDepth, paddedSubject, cancellationToken).ConfigureAwait(false);

                double scaleX = (double)processedPadded.Width / paddedSrc.Width;
                double scaleY = (double)processedPadded.Height / paddedSrc.Height;

                int outX = Math.Clamp((int)Math.Round((rx - px0) * scaleX), 0, Math.Max(0, processedPadded.Width - 1));
                int outY = Math.Clamp((int)Math.Round((ry - py0) * scaleY), 0, Math.Max(0, processedPadded.Height - 1));
                int outW = Math.Clamp((int)Math.Round(rw * scaleX), 1, processedPadded.Width - outX);
                int outH = Math.Clamp((int)Math.Round(rh * scaleY), 1, processedPadded.Height - outY);

                return new Mat(processedPadded, new Rect(outX, outY, outW, outH)).Clone();
            }
            finally
            {
                paddedDepth?.Dispose();
                paddedSubject?.Dispose();
            }
        }

        return await ProcessMatCoreAsync(src, options, telemetry, logCallback, precomputedDepthMap, precomputedSubjectMask, cancellationToken).ConfigureAwait(false);
    }

    private async Task<Mat> ProcessMatCoreAsync(
        Mat src,
        ImageProcessingOptions options,
        IProgress<TelemetrySnapshot>? telemetry,
        Action<string>? logCallback,
        Mat? precomputedDepthMap,
        Mat? precomputedSubjectMask,
        CancellationToken cancellationToken,
        Mat? inputAlpha = null,
        Action<Mat>? onUpscaledAlphaReady = null)
    {
        cancellationToken.ThrowIfCancellationRequested();

        Mat current = src.Clone();
        var startTime = DateTime.UtcNow;
        string activeBackend = _onnxEngine.IsModelLoaded ? _onnxEngine.ActiveProvider : "GPU / Nativo";

        void Report(string stageName, double stageProgress, double globalProgress)
        {
            telemetry?.Report(new TelemetrySnapshot
            {
                StageName = stageName,
                CurrentStageProgress = stageProgress,
                GlobalProgress = globalProgress,
                Elapsed = DateTime.UtcNow - startTime,
                ActiveBackend = activeBackend,
                ActiveModel = options.UpscaleModelName
            });
        }

        try
        {
            // 1. De-Haze (Guided Filter DCP)
            if (options.EnableDeHaze && options.DeHazeStrength > 0.0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Report("Desembaçamento (Filtro Guiado)", 0.5, 0.08);
                logCallback?.Invoke("Aplicando desembaçamento atmosférico (DCP + Filtro Guiado)...");
                Mat dehazed = DeHazeFilter.ApplyDeHaze(current, options.DeHazeStrength);
                current.Dispose();
                current = dehazed;
            }

            // 2. Denoise
            if (options.EnableDenoise && options.DenoiseStrength > 0.0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Report("Redução de Ruído", 0.5, 0.16);
                Mat denoised = PhotographicFilters.ApplyDenoise(current, options.DenoiseStrength);
                current.Dispose();
                current = denoised;
            }

            // 3. AI Upscale (2X/4X) OR True 1X AI Restoration (SCUNet / etc.)
            if (options.EnableUpscale && options.Category != ProcessingCategory.Original)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int scale = options.Category.GetScale();
                string stageTitle = scale == 1 ? "Restauração IA (1X)" : $"Ampliação IA ({scale}X)";
                Report(stageTitle, 0.05, 0.22);

                if (_router != null)
                {
                    bool useRgbaNeural =
                        inputAlpha != null &&
                        !inputAlpha.Empty() &&
                        options.PreserveAlpha &&
                        (!string.IsNullOrWhiteSpace(options.AlphaUpscaleModelName) || options.RgbaPreBleedTransparent);

                    if (useRgbaNeural)
                    {
                        var (aiBgr, aiAlpha, backendUsed) = await _router.RunUpscaleRgbaAsync(
                            current,
                            inputAlpha!,
                            options.Category,
                            options.UpscaleModelName,
                            options.AlphaUpscaleModelName,
                            options.TileSize,
                            options.TileOverlap,
                            options.PrecisionOverride,
                            options.RgbaPreBleedTransparent,
                            options.CropOpaqueBboxAlignPx,
                            options.DownscaleFrom4xFilter,
                            options.CudaEmptyCacheGb,
                            progress: new Progress<double>(p => Report(stageTitle, p, 0.22 + p * 0.35)),
                            logCallback: logCallback,
                            cancellationToken: cancellationToken).ConfigureAwait(false);

                        activeBackend = backendUsed;
                        current.Dispose();
                        current = aiBgr;
                        if (onUpscaledAlphaReady != null)
                            onUpscaledAlphaReady(aiAlpha);
                        else
                            aiAlpha.Dispose();
                    }
                    else
                    {
                        var (aiResult, backendUsed) = await _router.RunUpscaleOrRestoreAsync(
                            current,
                            options.Category,
                            options.UpscaleModelName,
                            options.TileSize,
                            options.TileOverlap,
                            progress: new Progress<double>(p => Report(stageTitle, p, 0.22 + p * 0.35)),
                            logCallback: logCallback,
                            cancellationToken: cancellationToken,
                            precisionOverride: options.PrecisionOverride,
                            downscaleFilter: options.DownscaleFrom4xFilter,
                            cudaEmptyCacheGb: options.CudaEmptyCacheGb).ConfigureAwait(false);

                        activeBackend = backendUsed;
                        current.Dispose();
                        current = aiResult;
                    }
                }
                else if (scale > 1)
                {
                    logCallback?.Invoke($"AVISO: InferenceRouter não configurado; aplicando redimensionamento Bicúbico {scale}X.");
                    Mat bicubic = new Mat();
                    Cv2.Resize(current, bicubic, new Size(current.Width * scale, current.Height * scale), 0, 0, InterpolationFlags.Cubic);
                    current.Dispose();
                    current = bicubic;
                }
            }

            // 4. Color Correction (CLAHE)
            if (options.EnableColor && options.ColorStrength > 0.0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Report("Correção de Cor (CLAHE)", 0.5, 0.62);
                Mat colorApplied = PhotographicFilters.ApplyColorCorrection(current, options.ColorStrength);
                current.Dispose();
                current = colorApplied;
            }

            // 5. White Balance
            if (options.EnableWhiteBalance && (Math.Abs(options.Temperature) > 1e-4 || Math.Abs(options.Tint) > 1e-4))
            {
                cancellationToken.ThrowIfCancellationRequested();
                Report("Balanço de Branco", 0.5, 0.67);
                Mat wb = PhotographicFilters.ApplyWhiteBalance(current, options.Temperature, options.Tint);
                current.Dispose();
                current = wb;
            }

            // 6. Tone Mapping
            if (options.EnableTonemap && options.TonemapStrength > 0.0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Report("Mapeamento de Tons", 0.5, 0.72);
                Mat tonemapped = PhotographicFilters.ApplyTonemap(current, options.TonemapStrength);
                current.Dispose();
                current = tonemapped;
            }

            // 7. Clarity / Microcontrast
            if (options.EnableClarity && options.ClarityStrength > 0.0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Report("Clareza e Microcontraste", 0.5, 0.76);
                Mat clarity = PhotographicFilters.ApplyClarity(current, options.ClarityStrength);
                current.Dispose();
                current = clarity;
            }

            // 8. Sharpening (luminance anti-halo)
            if (options.EnableSharpen && options.SharpenStrength > 0.0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Report("Nitidez Anti-Halo", 0.5, 0.80);
                Mat sharpened = PhotographicFilters.ApplySharpen(current, options.SharpenStrength);
                current.Dispose();
                current = sharpened;
            }

            // 9. Global Look Adjustments
            if (Math.Abs(options.Gamma - 1.0) > 1e-4 ||
                Math.Abs(options.Saturation - 1.0) > 1e-4 ||
                Math.Abs(options.Contrast - 1.0) > 1e-4 ||
                Math.Abs(options.Vibrance) > 1e-4)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Report("Ajustes de Aparência", 0.5, 0.84);
                Mat look = PhotographicFilters.ApplyLookAdjustments(
                    current,
                    options.Gamma,
                    options.Saturation,
                    options.Contrast,
                    options.Vibrance);
                current.Dispose();
                current = look;
            }

            // 10. Subject Focus (RMBG 1.4 segmentation)
            if (options.EnableSubjectFocus &&
                (options.SubjectFocusStrength > 0.0 || options.BackgroundBlurStrength > 0.0 || options.BackgroundDesat > 0.0))
            {
                cancellationToken.ThrowIfCancellationRequested();
                Report("Foco no Sujeito (RMBG 1.4)", 0.5, 0.87);
                Mat? maskOwned = null;
                try
                {
                    Mat mask;
                    if (precomputedSubjectMask != null && !precomputedSubjectMask.Empty())
                    {
                        mask = precomputedSubjectMask;
                    }
                    else
                    {
                        maskOwned = await _onnxEngine.EstimateSubjectMaskAsync(current, cancellationToken).ConfigureAwait(false);
                        mask = maskOwned;
                    }

                    Mat focused = SubjectFocusFilter.ApplySubjectFocus(
                        current, mask, options.SubjectFocusStrength, options.BackgroundBlurStrength, options.BackgroundDesat);
                    current.Dispose();
                    current = focused;
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    logCallback?.Invoke($"Aviso de Foco no Sujeito: {ex.Message}");
                }
                finally
                {
                    maskOwned?.Dispose();
                }
            }

            // 11. Optical Disk Depth DOF (Depth Anything V2)
            if (options.EnableDepthDof && options.DepthDofStrength > 0.0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Report("Profundidade de Campo (Bokeh Óptico)", 0.5, 0.90);
                Mat? depthOwned = null;
                try
                {
                    Mat depthMap;
                    if (precomputedDepthMap != null && !precomputedDepthMap.Empty())
                    {
                        depthMap = precomputedDepthMap;
                    }
                    else
                    {
                        depthOwned = await _onnxEngine.EstimateDepthAsync(current, cancellationToken).ConfigureAwait(false);
                        depthMap = depthOwned;
                    }

                    Mat dof = DepthDofFilter.ApplyDepthDof(current, depthMap, options.DepthDofStrength, options.FocusDepth);
                    current.Dispose();
                    current = dof;
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    logCallback?.Invoke($"Aviso de Profundidade de Campo: {ex.Message}");
                }
                finally
                {
                    depthOwned?.Dispose();
                }
            }

            // 12. Face Restoration (YuNet 5-point + GFPGAN CUDA via Spandrel, with safe fallback)
            if (options.EnableFaceRestore && options.FaceRestoreStrength > 0.0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Report("Restauração Facial (IA)", 0.5, 0.93);
                bool restoredViaAi = false;

                if (_router != null)
                {
                    var (restored, _, usedNeural) = await _router.RunFaceRestoreAsync(
                        current, options.FaceRestoreStrength, logCallback, cancellationToken).ConfigureAwait(false);
                    if (usedNeural)
                    {
                        current.Dispose();
                        current = restored;
                        restoredViaAi = true;
                    }
                    else
                    {
                        restored.Dispose();
                    }
                }

                if (!restoredViaAi)
                {
                    Mat faceEnhanced = PhotographicFilters.ApplyFaceEnhanceFallback(current, options.FaceRestoreStrength, _assetPaths);
                    current.Dispose();
                    current = faceEnhanced;
                }
            }

            // 13. Organic Film Grain
            if (options.EnableFilmGrain && options.FilmGrainStrength > 0.0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Report("Grão Cinematográfico", 0.5, 0.96);
                Mat grained = PhotographicFilters.ApplyFilmGrain(current, options.FilmGrainStrength);
                current.Dispose();
                current = grained;
            }

            // 14. Vignette
            if (options.EnableVignette && options.VignetteStrength > 0.0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Report("Vinheta Óptica", 0.5, 0.98);
                Mat vignetted = PhotographicFilters.ApplyVignette(current, options.VignetteStrength);
                current.Dispose();
                current = vignetted;
            }

            Report("Concluído", 1.0, 1.0);
            return current;
        }
        catch
        {
            current.Dispose();
            throw;
        }
    }

    private static ImageProcessingOptions CloneOptionsWithoutRoi(ImageProcessingOptions o) => new()
    {
        InputPath = o.InputPath,
        OutputPath = o.OutputPath,
        Category = o.Category,
        UpscaleModelName = o.UpscaleModelName,
        ForceOutputPng = o.ForceOutputPng,
        ExportFormat = o.ExportFormat,
        ExportQuality = o.ExportQuality,
        PreserveMetadata = o.PreserveMetadata,
        PreserveAlpha = o.PreserveAlpha,
        TargetLongEdge = o.TargetLongEdge,
        EnableUpscale = o.EnableUpscale,
        EnableDenoise = o.EnableDenoise,
        DenoiseStrength = o.DenoiseStrength,
        EnableSharpen = o.EnableSharpen,
        SharpenStrength = o.SharpenStrength,
        EnableDeHaze = o.EnableDeHaze,
        DeHazeStrength = o.DeHazeStrength,
        EnableColor = o.EnableColor,
        ColorStrength = o.ColorStrength,
        EnableTonemap = o.EnableTonemap,
        TonemapStrength = o.TonemapStrength,
        EnableWhiteBalance = o.EnableWhiteBalance,
        Temperature = o.Temperature,
        Tint = o.Tint,
        Gamma = o.Gamma,
        Saturation = o.Saturation,
        Contrast = o.Contrast,
        Vibrance = o.Vibrance,
        EnableClarity = o.EnableClarity,
        ClarityStrength = o.ClarityStrength,
        EnableSubjectFocus = o.EnableSubjectFocus,
        SubjectFocusStrength = o.SubjectFocusStrength,
        BackgroundBlurStrength = o.BackgroundBlurStrength,
        BackgroundDesat = o.BackgroundDesat,
        EnableDepthDof = o.EnableDepthDof,
        DepthDofStrength = o.DepthDofStrength,
        FocusDepth = o.FocusDepth,
        EnableFaceRestore = o.EnableFaceRestore,
        FaceRestoreStrength = o.FaceRestoreStrength,
        EnableFilmGrain = o.EnableFilmGrain,
        FilmGrainStrength = o.FilmGrainStrength,
        EnableVignette = o.EnableVignette,
        VignetteStrength = o.VignetteStrength,
        TileSize = o.TileSize,
        TileOverlap = o.TileOverlap,
        AlphaUpscaleModelName = o.AlphaUpscaleModelName,
        PrecisionOverride = o.PrecisionOverride,
        RgbaPreBleedTransparent = o.RgbaPreBleedTransparent,
        CropOpaqueBboxAlignPx = o.CropOpaqueBboxAlignPx,
        DownscaleFrom4xFilter = o.DownscaleFrom4xFilter,
        CudaEmptyCacheGb = o.CudaEmptyCacheGb,
        RegionOfInterest = null
    };

    public void Dispose()
    {
        if (_ownsOnnxEngine)
            _onnxEngine.Dispose();
    }
}
