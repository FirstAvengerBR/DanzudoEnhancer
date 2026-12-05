using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Filters;
using DanzudoEnhancer.Core.Inference;
using DanzudoEnhancer.Core.Media;
using DanzudoEnhancer.Core.Models;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Pipelines;

/// <summary>
/// Zero-disk bounded-memory streaming video pipeline:
/// FFmpeg NVDEC (rawvideo bgr24 pipe) -> Temporal-smoothed Filters + Spandrel CUDA Upscale/1X + RIFE v4.26 CUDA (with Scene-Cut guard) -> FFmpeg NVENC/ProRes + Direct Audio Mux.
/// </summary>
public class VideoPipeline
{
    private const int ChannelCapacity = 3;

    private readonly FFmpegService _ffmpegService;
    private readonly InferenceRouter? _inferenceRouter;
    private readonly SettingsService? _settingsService;

    public VideoPipeline(
        FFmpegService? ffmpegService = null,
        InferenceRouter? inferenceRouter = null,
        ImagePipeline? imagePipeline = null,
        SettingsService? settingsService = null)
    {
        _ffmpegService = ffmpegService ?? new FFmpegService();
        _inferenceRouter = inferenceRouter;
        _ = imagePipeline;
        _settingsService = settingsService;
    }

    public async Task<string> RenderPreviewClipAsync(
        VideoProcessingOptions baseOptions,
        double startSeconds,
        double durationSeconds = 3.0,
        IProgress<TelemetrySnapshot>? telemetry = null,
        Action<string>? logCallback = null,
        CancellationToken cancellationToken = default)
    {
        double clampedStart = Math.Max(0.0, startSeconds);
        double clampedDur = Math.Clamp(durationSeconds, 0.4, 30.0);

        VideoProcessingOptions previewOpts = baseOptions.Clone();
        previewOpts.StartTimeSeconds = clampedStart;
        previewOpts.EndTimeSeconds = clampedStart + clampedDur;

        string dir = Path.GetDirectoryName(baseOptions.OutputPath) ?? Path.GetDirectoryName(baseOptions.InputPath) ?? AppDomain.CurrentDomain.BaseDirectory;
        string baseName = Path.GetFileNameWithoutExtension(string.IsNullOrWhiteSpace(baseOptions.OutputPath) ? baseOptions.InputPath : baseOptions.OutputPath);
        string ext = Path.GetExtension(baseOptions.OutputPath);
        if (string.IsNullOrWhiteSpace(ext)) ext = ".mp4";

        string durTag = clampedDur.ToString("0.#", CultureInfo.InvariantCulture);
        previewOpts.OutputPath = Path.Combine(dir, $"{baseName}_previa_{durTag}s{ext}");

        logCallback?.Invoke($"[VÍDEO] Renderizando clipe de prévia ({durTag}s a partir de {clampedStart:0.##}s)...");
        await ProcessVideoAsync(previewOpts, telemetry, logCallback, cancellationToken).ConfigureAwait(false);
        return previewOpts.OutputPath;
    }

    public async Task ProcessVideoAsync(
        VideoProcessingOptions options,
        IProgress<TelemetrySnapshot>? telemetry = null,
        Action<string>? logCallback = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (!File.Exists(options.InputPath))
            throw new FileNotFoundException($"Arquivo de vídeo não encontrado: {options.InputPath}");

        var startTime = DateTime.UtcNow;
        string activeBackendLabel = $"FFmpeg Streaming / {options.VideoCodec}";
        logCallback?.Invoke($"[VÍDEO] Iniciando pipeline zero-disk: {Path.GetFileName(options.InputPath)}");

        void Report(string stageName, double stageProgress, double globalProgress, double fps = 0.0, TimeSpan? eta = null)
        {
            telemetry?.Report(new TelemetrySnapshot
            {
                StageName = stageName,
                CurrentStageProgress = Math.Clamp(stageProgress, 0.0, 1.0),
                GlobalProgress = Math.Clamp(globalProgress, 0.0, 1.0),
                CurrentFps = fps,
                Elapsed = DateTime.UtcNow - startTime,
                Eta = eta,
                ActiveBackend = activeBackendLabel,
                ActiveModel = options.UpscaleModelName
            });
        }

        Report("Análise de Mídia", 0.2, 0.01);
        await _ffmpegService.ProbeCapabilitiesAsync(cancellationToken).ConfigureAwait(false);
        VideoInfo videoInfo = await _ffmpegService.ProbeVideoAsync(options.InputPath, cancellationToken).ConfigureAwait(false);

        double safeSourceFps = videoInfo.Fps > 0.1 ? videoInfo.Fps : 30.0;
        double totalDurationSec = videoInfo.Duration.TotalSeconds > 0.01
            ? videoInfo.Duration.TotalSeconds
            : videoInfo.TotalFrames / safeSourceFps;

        // Normalize trim range
        double? trimStart = options.StartTimeSeconds.HasValue && options.StartTimeSeconds.Value > 0.001
            ? Math.Max(0.0, options.StartTimeSeconds.Value)
            : null;
        double? trimEnd = options.EndTimeSeconds.HasValue && options.EndTimeSeconds.Value > 0.001
            ? Math.Min(totalDurationSec > 0.05 ? totalDurationSec : options.EndTimeSeconds.Value, options.EndTimeSeconds.Value)
            : null;

        double effectiveStart = trimStart ?? 0.0;
        double effectiveEnd = trimEnd ?? totalDurationSec;
        if (trimEnd.HasValue && effectiveEnd <= effectiveStart + 0.05)
            throw new ArgumentException($"Intervalo de recorte inválido: início ({effectiveStart:0.##}s) deve ser menor que o fim ({effectiveEnd:0.##}s).");

        double effectiveDurationSec = Math.Max(0.05, effectiveEnd - effectiveStart);
        int expectedInFrames = Math.Max(1, (int)Math.Round(effectiveDurationSec * safeSourceFps));

        // Resolve upscale / 1X restore plan upfront (never silent fallback!)
        bool wantsAiUpscaleOrRestore = options.EnableUpscale && options.Category != ProcessingCategory.Original;
        int targetScale = wantsAiUpscaleOrRestore ? options.Category.GetScale() : 1;
        string effectiveModelId = string.IsNullOrWhiteSpace(options.UpscaleModelName)
            ? ModelCatalog.GetDefaultModelForCategory(options.Category)
            : options.UpscaleModelName;

        string? spandrelModelPath = null;
        bool useSpandrelCuda = false;
        if (wantsAiUpscaleOrRestore)
        {
            spandrelModelPath = _inferenceRouter?.ModelManager.ResolveInstalledModelPath(effectiveModelId);
            bool spandrelReady = _inferenceRouter?.SpandrelEngine.IsAvailable == true;

            if (!string.IsNullOrEmpty(spandrelModelPath) && File.Exists(spandrelModelPath) && spandrelReady)
            {
                useSpandrelCuda = true;
                activeBackendLabel = $"Spandrel CUDA + {options.VideoCodec}";
                logCallback?.Invoke($"[VÍDEO] Motor IA ativo: '{effectiveModelId}' ({targetScale}X) via PyTorch CUDA Shared Memory.");
            }
            else if (targetScale > 1)
            {
                logCallback?.Invoke($"[VÍDEO] AVISO: Modelo '{effectiveModelId}' não instalado ou motor CUDA indisponível. Baixe em 'Modelos de IA'. Usando redimensionamento Bicúbico {targetScale}X temporário.");
            }
            else
            {
                logCallback?.Invoke($"[VÍDEO] AVISO: Modelo 1X '{effectiveModelId}' não instalado. Aplicando apenas filtros fotográficos e codificação.");
            }
        }

        // Resolve RIFE v4.26 CUDA interpolation upfront (never silent fallback!)
        bool useRifeCuda = false;
        string? rifeModelPath = null;
        double outputFps = safeSourceFps;
        if (options.InterpolateFps && options.TargetFps > safeSourceFps + 0.1)
        {
            rifeModelPath = _inferenceRouter?.ModelManager.ResolveInstalledModelPath("rife-v4.26");
            bool spandrelReady = _inferenceRouter?.SpandrelEngine.IsAvailable == true;

            if (!string.IsNullOrEmpty(rifeModelPath) && File.Exists(rifeModelPath) && spandrelReady)
            {
                useRifeCuda = true;
                outputFps = options.TargetFps;
                logCallback?.Invoke($"[VÍDEO] Interpolação RIFE v4.26 CUDA ativa: {safeSourceFps:0.##} → {outputFps:0.##} FPS (Corte de cena: {(options.EnableSceneCutDetection ? "Ativo" : "Desligado")}).");
            }
            else
            {
                logCallback?.Invoke("[VÍDEO] AVISO: Modelo 'RIFE v4.26' não está instalado ou CUDA indisponível. Baixe 'RIFE v4.26' em 'Modelos de IA' para interpolar quadros. Mantendo taxa de quadros original.");
            }
        }

        int inW = videoInfo.Width;
        int inH = videoInfo.Height;
        int outW = inW * targetScale;
        int outH = inH * targetScale;

        string finalOutputPath = FFmpegService.ResolveOutputVideoPath(options.OutputPath, options.VideoCodec);
        options.OutputPath = finalOutputPath;
        string? finalOutDir = Path.GetDirectoryName(finalOutputPath);
        if (string.IsNullOrWhiteSpace(finalOutDir))
            finalOutDir = AppDomain.CurrentDomain.BaseDirectory;
        Directory.CreateDirectory(finalOutDir);

        string trimDesc = (trimStart.HasValue || trimEnd.HasValue)
            ? $" | Recorte: {effectiveStart:0.##}s–{effectiveEnd:0.##}s"
            : "";
        logCallback?.Invoke($"[VÍDEO] {inW}x{inH} @ {safeSourceFps:0.##} fps → {outW}x{outH} @ {outputFps:0.##} fps | Codec: {options.VideoCodec} | Áudio: {(videoInfo.HasAudio && options.PreserveAudio ? videoInfo.AudioCodec : "Sem áudio")}{trimDesc}");

        var channelOptions = new BoundedChannelOptions(ChannelCapacity)
        {
            FullMode = BoundedChannelFullMode.Wait,
            SingleReader = true,
            SingleWriter = true
        };

        var decodeChannel = Channel.CreateBounded<PooledVideoFrame>(channelOptions);
        var encodeChannel = Channel.CreateBounded<PooledVideoFrame>(channelOptions);

        using var pipelineCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        CancellationToken ct = pipelineCts.Token;

        string precision = _settingsService?.Current.PrecisionMode ?? "Auto";
        int decodedFrames = 0;
        int emittedFrames = 0;
        int sceneCutsDetected = 0;
        var streamStartTime = DateTime.UtcNow;

        // Stage 1: FFmpeg NVDEC RawVideo BGR24 Decoder
        Task decodeTask = Task.Run(async () =>
        {
            using Process decProc = _ffmpegService.StartRawVideoDecoderProcess(options.InputPath, videoInfo, trimStart, trimEnd);
            using var killReg = ct.Register(() => TryKillProcessTree(decProc));

            var stderrTail = new Queue<string>(12);
            Task errDrain = DrainStreamLinesAsync(decProc.StandardError, line =>
            {
                if (stderrTail.Count >= 10) stderrTail.Dequeue();
                stderrTail.Enqueue(line);
            }, CancellationToken.None);

            try
            {
                Stream stdout = decProc.StandardOutput.BaseStream;
                int frameIdx = 0;

                while (!ct.IsCancellationRequested)
                {
                    var frame = new PooledVideoFrame(inW, inH, frameIdx);
                    bool gotFrame;
                    try
                    {
                        gotFrame = await ReadExactFrameAsync(stdout, frame.Buffer, frame.ByteLength, ct).ConfigureAwait(false);
                    }
                    catch
                    {
                        frame.Dispose();
                        throw;
                    }

                    if (!gotFrame)
                    {
                        frame.Dispose();
                        break;
                    }

                    try
                    {
                        await decodeChannel.Writer.WriteAsync(frame, ct).ConfigureAwait(false);
                    }
                    catch
                    {
                        frame.Dispose();
                        throw;
                    }

                    frameIdx++;
                    Interlocked.Exchange(ref decodedFrames, frameIdx);
                }

                await errDrain.ConfigureAwait(false);
                await decProc.WaitForExitAsync(ct).ConfigureAwait(false);

                if (decProc.ExitCode != 0 && !ct.IsCancellationRequested)
                {
                    string detail = stderrTail.Count > 0 ? $" Detalhes: {string.Join(" | ", stderrTail)}" : "";
                    throw new InvalidOperationException($"Decodificador FFmpeg falhou com código {decProc.ExitCode}.{detail}");
                }

                if (frameIdx == 0 && !ct.IsCancellationRequested)
                    throw new InvalidOperationException("Nenhum quadro foi decodificado do vídeo de entrada.");

                decodeChannel.Writer.TryComplete();
            }
            catch (Exception ex)
            {
                decodeChannel.Writer.TryComplete(ex);
                pipelineCts.Cancel();
                TryKillProcessTree(decProc);
                throw;
            }
        }, CancellationToken.None);

        // Stage 2: Filters (Temporal Anti-Flicker) + Spandrel CUDA Upscale/1X + Face Restore + RIFE v4.26 CUDA
        Task processTask = Task.Run(async () =>
        {
            SpandrelVideoFrameSession? spandrelSession = null;
            TemporalFilterState? temporalState = options.EnableTemporalSmoothing ? new TemporalFilterState(0.18f) : null;
            FrameSignature? prevSig = null;
            Mat? prevProcessed = null;

            long nextOutFrameIdx = 0;
            double inToOutRatio = safeSourceFps / outputFps;
            bool needSignatures = options.EnableTemporalSmoothing || (useRifeCuda && options.EnableSceneCutDetection) || useRifeCuda;

            try
            {
                if (useSpandrelCuda && _inferenceRouter != null)
                {
                    spandrelSession = _inferenceRouter.SpandrelEngine.CreateVideoFrameSession(inW, inH, outW, outH);
                }

                Report("Streaming Zero-Disk (GPU + NVENC)", 0.0, 0.03);

                await foreach (PooledVideoFrame inFrame in decodeChannel.Reader.ReadAllAsync(ct).ConfigureAwait(false))
                {
                    int frameIdx = inFrame.FrameIndex;
                    Mat rawMat;
                    try
                    {
                        rawMat = inFrame.ToMat();
                    }
                    finally
                    {
                        inFrame.Dispose();
                    }

                    FrameTransitionAnalysis transition = default;
                    if (needSignatures)
                    {
                        FrameSignature currSig = SceneCutDetector.ComputeSignature(rawMat);
                        if (prevSig != null)
                        {
                            double threshold = options.EnableSceneCutDetection ? options.SceneCutThreshold : 0.0;
                            transition = SceneCutDetector.EvaluateTransition(prevSig, currSig, threshold);
                            if (transition.IsSceneCut)
                            {
                                temporalState?.Reset();
                                Interlocked.Increment(ref sceneCutsDetected);
                            }
                            prevSig.Dispose();
                        }
                        prevSig = currSig;
                    }

                    Mat processedMat;
                    try
                    {
                        processedMat = await ProcessSingleVideoFrameAsync(
                            rawMat,
                            frameIdx,
                            options,
                            temporalState,
                            useSpandrelCuda,
                            spandrelSession,
                            spandrelModelPath,
                            targetScale,
                            precision,
                            logCallback,
                            ct).ConfigureAwait(false);
                    }
                    finally
                    {
                        rawMat.Dispose();
                    }

                    if (!useRifeCuda)
                    {
                        PooledVideoFrame outFrame;
                        try
                        {
                            outFrame = PooledVideoFrame.FromMat(processedMat, frameIdx);
                        }
                        finally
                        {
                            processedMat.Dispose();
                        }

                        try
                        {
                            await encodeChannel.Writer.WriteAsync(outFrame, ct).ConfigureAwait(false);
                        }
                        catch
                        {
                            outFrame.Dispose();
                            throw;
                        }

                        int doneOut = Interlocked.Increment(ref emittedFrames);
                        ReportStreamTelemetry(frameIdx + 1, expectedInFrames, doneOut, streamStartTime, useSpandrelCuda, useRifeCuda, Report);
                    }
                    else
                    {
                        // Continuous timestamp mapping for arbitrary sourceFps -> targetFps (e.g. 24->60, 30->60, 30->120)
                        if (prevProcessed == null)
                        {
                            await EmitMatToEncodeChannelAsync(processedMat, (int)nextOutFrameIdx, encodeChannel.Writer, ct).ConfigureAwait(false);
                            nextOutFrameIdx++;
                            Interlocked.Increment(ref emittedFrames);
                            prevProcessed = processedMat;
                        }
                        else
                        {
                            int k = frameIdx;
                            var pendingAlphas = new List<(long outIdx, double alpha)>();
                            while (nextOutFrameIdx * inToOutRatio < k - 1e-4)
                            {
                                double pos = nextOutFrameIdx * inToOutRatio;
                                double alpha = Math.Clamp(pos - (k - 1), 0.0, 1.0);
                                pendingAlphas.Add((nextOutFrameIdx, alpha));
                                nextOutFrameIdx++;
                            }

                            if (pendingAlphas.Count > 0)
                            {
                                bool bypassRife = transition.IsSceneCut || transition.IsNearDuplicate;
                                var rifeIndices = new List<int>();
                                var rifeAlphas = new List<double>();

                                if (!bypassRife)
                                {
                                    for (int i = 0; i < pendingAlphas.Count; i++)
                                    {
                                        double a = pendingAlphas[i].alpha;
                                        if (a > 0.001 && a < 0.999)
                                        {
                                            rifeIndices.Add(i);
                                            rifeAlphas.Add(a);
                                        }
                                    }
                                }

                                List<Mat>? rifeOutputs = null;
                                try
                                {
                                    if (rifeAlphas.Count > 0 && _inferenceRouter != null && !string.IsNullOrEmpty(rifeModelPath))
                                    {
                                        rifeOutputs = await _inferenceRouter.SpandrelEngine.InterpolateRifeBatchAsync(
                                            prevProcessed,
                                            processedMat,
                                            rifeModelPath,
                                            rifeAlphas,
                                            precision,
                                            ct).ConfigureAwait(false);
                                    }

                                    int rifeCursor = 0;
                                    for (int i = 0; i < pendingAlphas.Count; i++)
                                    {
                                        var (outIdx, alpha) = pendingAlphas[i];
                                        if (rifeOutputs != null && rifeCursor < rifeIndices.Count && rifeIndices[rifeCursor] == i)
                                        {
                                            await EmitMatToEncodeChannelAsync(rifeOutputs[rifeCursor], (int)outIdx, encodeChannel.Writer, ct).ConfigureAwait(false);
                                            rifeCursor++;
                                        }
                                        else
                                        {
                                            Mat pick = alpha < 0.5 ? prevProcessed : processedMat;
                                            await EmitMatToEncodeChannelAsync(pick, (int)outIdx, encodeChannel.Writer, ct).ConfigureAwait(false);
                                        }

                                        Interlocked.Increment(ref emittedFrames);
                                    }
                                }
                                finally
                                {
                                    if (rifeOutputs != null)
                                    {
                                        foreach (var m in rifeOutputs) m.Dispose();
                                    }
                                }
                            }

                            // Emit exact anchor frame k when target timestamp lands on k
                            if (nextOutFrameIdx * inToOutRatio <= k + 1e-4)
                            {
                                await EmitMatToEncodeChannelAsync(processedMat, (int)nextOutFrameIdx, encodeChannel.Writer, ct).ConfigureAwait(false);
                                nextOutFrameIdx++;
                                Interlocked.Increment(ref emittedFrames);
                            }

                            prevProcessed.Dispose();
                            prevProcessed = processedMat;
                        }

                        ReportStreamTelemetry(frameIdx + 1, expectedInFrames, Volatile.Read(ref emittedFrames), streamStartTime, useSpandrelCuda, useRifeCuda, Report);
                    }
                }

                encodeChannel.Writer.TryComplete();
            }
            catch (Exception ex)
            {
                encodeChannel.Writer.TryComplete(ex);
                pipelineCts.Cancel();
                throw;
            }
            finally
            {
                prevProcessed?.Dispose();
                prevSig?.Dispose();
                spandrelSession?.Dispose();
            }
        }, CancellationToken.None);

        // Stage 3: FFmpeg NVENC Blackwell / ProRes / CPU Encoder + Direct Source Audio Mux
        Task encodeTask = Task.Run(async () =>
        {
            string? audioSrc = (videoInfo.HasAudio && options.PreserveAudio) ? options.InputPath : null;
            using Process encProc = _ffmpegService.StartRawVideoEncoderProcess(
                outW,
                outH,
                outputFps,
                finalOutputPath,
                options.VideoCodec,
                options.Crf,
                options.Preset,
                audioSourcePath: audioSrc,
                sourceAudioCodec: videoInfo.AudioCodec,
                startSeconds: trimStart,
                endSeconds: trimEnd);

            using var killReg = ct.Register(() => TryKillProcessTree(encProc));

            var stderrTail = new Queue<string>(16);
            Task outDrain = DrainStreamLinesAsync(encProc.StandardOutput, _ => { }, CancellationToken.None);
            Task errDrain = DrainStreamLinesAsync(encProc.StandardError, line =>
            {
                if (stderrTail.Count >= 12) stderrTail.Dequeue();
                stderrTail.Enqueue(line);
            }, CancellationToken.None);

            try
            {
                Stream stdin = encProc.StandardInput.BaseStream;
                await foreach (PooledVideoFrame outFrame in encodeChannel.Reader.ReadAllAsync(ct).ConfigureAwait(false))
                {
                    try
                    {
                        await stdin.WriteAsync(outFrame.Buffer.AsMemory(0, outFrame.ByteLength), ct).ConfigureAwait(false);
                    }
                    finally
                    {
                        outFrame.Dispose();
                    }
                }

                await stdin.FlushAsync(ct).ConfigureAwait(false);
                stdin.Close();

                await Task.WhenAll(outDrain, errDrain).ConfigureAwait(false);
                await encProc.WaitForExitAsync(ct).ConfigureAwait(false);

                if (encProc.ExitCode != 0 && !ct.IsCancellationRequested)
                {
                    string detail = stderrTail.Count > 0 ? $" Detalhes: {string.Join(" | ", stderrTail)}" : "";
                    throw new InvalidOperationException($"Codificador FFmpeg ({options.VideoCodec}) encerrou com erro {encProc.ExitCode}.{detail}");
                }
            }
            catch
            {
                pipelineCts.Cancel();
                TryKillProcessTree(encProc);
                throw;
            }
        }, CancellationToken.None);

        try
        {
            await Task.WhenAll(decodeTask, processTask, encodeTask).ConfigureAwait(false);
        }
        finally
        {
            DrainChannelBuffers(decodeChannel);
            DrainChannelBuffers(encodeChannel);
        }

        double totalSec = Math.Max(0.05, (DateTime.UtcNow - streamStartTime).TotalSeconds);
        double avgFps = emittedFrames / totalSec;
        Report("Vídeo Concluído!", 1.0, 1.0, avgFps, TimeSpan.Zero);
        logCallback?.Invoke($"[VÍDEO] Streaming zero-disk concluído: {decodedFrames} quadros lidos → {emittedFrames} quadros gravados ({avgFps:0.1} FPS | Cortes de cena: {sceneCutsDetected}) em '{finalOutputPath}'.");
    }

    private async Task<Mat> ProcessSingleVideoFrameAsync(
        Mat rawMat,
        int frameIndex,
        VideoProcessingOptions options,
        TemporalFilterState? temporalState,
        bool useSpandrelCuda,
        SpandrelVideoFrameSession? spandrelSession,
        string? spandrelModelPath,
        int targetScale,
        string precision,
        Action<string>? logCallback,
        CancellationToken ct)
    {
        Mat current = rawMat.Clone();
        try
        {
            // 1. De-Haze (Guided Filter DCP with EMA Temporal Anti-Flicker)
            if (options.EnableDeHaze && options.DeHazeStrength > 0.0)
            {
                Mat next = DeHazeFilter.ApplyDeHaze(current, options.DeHazeStrength, temporalState: temporalState);
                current.Dispose();
                current = next;
            }

            // 2. Denoise
            if (options.EnableDenoise && options.DenoiseStrength > 0.0)
            {
                Mat next = PhotographicFilters.ApplyDenoise(current, options.DenoiseStrength);
                current.Dispose();
                current = next;
            }

            // 3. AI Upscale / 1X Restore via persistent Spandrel CUDA Shared Memory session
            if (useSpandrelCuda && spandrelSession != null && !string.IsNullOrEmpty(spandrelModelPath) && _inferenceRouter != null)
            {
                Mat upscaled = await _inferenceRouter.SpandrelEngine.UpscaleFrameWithSessionAsync(
                    spandrelSession,
                    current,
                    spandrelModelPath,
                    targetScale,
                    options.TileSize,
                    options.TileOverlap,
                    precision,
                    ct).ConfigureAwait(false);
                current.Dispose();
                current = upscaled;
            }
            else if (options.EnableUpscale && targetScale > 1)
            {
                Mat bicubic = new Mat();
                Cv2.Resize(current, bicubic, new Size(current.Width * targetScale, current.Height * targetScale), 0, 0, InterpolationFlags.Cubic);
                current.Dispose();
                current = bicubic;
            }

            // 4. Color Correction (CLAHE)
            if (options.EnableColor && options.ColorStrength > 0.0)
            {
                Mat next = PhotographicFilters.ApplyColorCorrection(current, options.ColorStrength);
                current.Dispose();
                current = next;
            }

            // 5. White Balance
            if (options.EnableWhiteBalance && (Math.Abs(options.Temperature) > 1e-4 || Math.Abs(options.Tint) > 1e-4))
            {
                Mat next = PhotographicFilters.ApplyWhiteBalance(current, options.Temperature, options.Tint);
                current.Dispose();
                current = next;
            }

            // 6. Tonemap
            if (options.EnableTonemap && options.TonemapStrength > 0.0)
            {
                Mat next = PhotographicFilters.ApplyTonemap(current, options.TonemapStrength);
                current.Dispose();
                current = next;
            }

            // 7. Clarity
            if (options.EnableClarity && options.ClarityStrength > 0.0)
            {
                Mat next = PhotographicFilters.ApplyClarity(current, options.ClarityStrength);
                current.Dispose();
                current = next;
            }

            // 8. Sharpen
            if (options.EnableSharpen && options.SharpenStrength > 0.0)
            {
                Mat next = PhotographicFilters.ApplySharpen(current, options.SharpenStrength);
                current.Dispose();
                current = next;
            }

            // 9. Look Adjustments
            if (Math.Abs(options.Gamma - 1.0) > 1e-4 ||
                Math.Abs(options.Saturation - 1.0) > 1e-4 ||
                Math.Abs(options.Contrast - 1.0) > 1e-4 ||
                Math.Abs(options.Vibrance) > 1e-4)
            {
                Mat next = PhotographicFilters.ApplyLookAdjustments(current, options.Gamma, options.Saturation, options.Contrast, options.Vibrance);
                current.Dispose();
                current = next;
            }

            // 10. Optional Face Restoration (YuNet + GFPGAN CUDA)
            if (options.EnableFaceRestore && options.FaceRestoreStrength > 0.0 && _inferenceRouter != null)
            {
                var (restored, _, usedNeural) = await _inferenceRouter.RunFaceRestoreAsync(
                    current, options.FaceRestoreStrength, frameIndex == 0 ? logCallback : null, ct).ConfigureAwait(false);
                if (usedNeural)
                {
                    current.Dispose();
                    current = restored;
                }
                else
                {
                    restored.Dispose();
                }
            }

            // 11. Organic Film Grain (unique deterministic per-frame seed for authentic cinema motion)
            if (options.EnableFilmGrain && options.FilmGrainStrength > 0.0)
            {
                Mat next = PhotographicFilters.ApplyFilmGrain(current, options.FilmGrainStrength, seed: 42 + frameIndex * 1009);
                current.Dispose();
                current = next;
            }

            // 12. Vignette
            if (options.EnableVignette && options.VignetteStrength > 0.0)
            {
                Mat next = PhotographicFilters.ApplyVignette(current, options.VignetteStrength);
                current.Dispose();
                current = next;
            }

            return current;
        }
        catch
        {
            current.Dispose();
            throw;
        }
    }

    private static async Task EmitMatToEncodeChannelAsync(
        Mat mat,
        int outFrameIndex,
        ChannelWriter<PooledVideoFrame> writer,
        CancellationToken ct)
    {
        PooledVideoFrame frame = PooledVideoFrame.FromMat(mat, outFrameIndex);
        try
        {
            await writer.WriteAsync(frame, ct).ConfigureAwait(false);
        }
        catch
        {
            frame.Dispose();
            throw;
        }
    }

    private static void ReportStreamTelemetry(
        int processedInFrames,
        int expectedInFrames,
        int emittedOutFrames,
        DateTime streamStart,
        bool useSpandrelCuda,
        bool useRifeCuda,
        Action<string, double, double, double, TimeSpan?> report)
    {
        if (processedInFrames % 4 != 0 && processedInFrames != 1 && processedInFrames < expectedInFrames)
            return;

        double p = Math.Clamp((double)processedInFrames / Math.Max(1, expectedInFrames), 0.0, 0.99);
        double elapsedSec = Math.Max(0.05, (DateTime.UtcNow - streamStart).TotalSeconds);
        double fpsNow = emittedOutFrames / elapsedSec;
        TimeSpan? eta = processedInFrames >= 2 && p < 0.99
            ? TimeSpan.FromSeconds(elapsedSec * (1.0 - p) / Math.Max(0.01, p))
            : null;

        string stage = (useSpandrelCuda, useRifeCuda) switch
        {
            (true, true) => $"Streaming IA + RIFE ({processedInFrames}/{expectedInFrames})",
            (true, false) => $"Streaming Ampliação IA ({processedInFrames}/{expectedInFrames})",
            (false, true) => $"Streaming RIFE CUDA ({processedInFrames}/{expectedInFrames})",
            _ => $"Streaming Filtros + NVENC ({processedInFrames}/{expectedInFrames})"
        };

        report(stage, p, 0.03 + p * 0.94, fpsNow, eta);
    }

    private static async Task<bool> ReadExactFrameAsync(Stream stream, byte[] buffer, int frameBytes, CancellationToken ct)
    {
        int offset = 0;
        while (offset < frameBytes)
        {
            int read = await stream.ReadAsync(buffer.AsMemory(offset, frameBytes - offset), ct).ConfigureAwait(false);
            if (read == 0)
            {
                if (offset == 0) return false; // Clean EOF between frames
                return false;                  // Truncated final frame at EOF
            }
            offset += read;
        }
        return true;
    }

    private static async Task DrainStreamLinesAsync(StreamReader reader, Action<string> onLine, CancellationToken ct)
    {
        try
        {
            string? line;
            while ((line = await reader.ReadLineAsync(ct).ConfigureAwait(false)) != null)
            {
                if (!string.IsNullOrWhiteSpace(line))
                    onLine(line);
            }
        }
        catch { }
    }

    private static void DrainChannelBuffers(Channel<PooledVideoFrame> channel)
    {
        while (channel.Reader.TryRead(out PooledVideoFrame? leftover))
        {
            leftover.Dispose();
        }
    }

    private static void TryKillProcessTree(Process proc)
    {
        try
        {
            if (!proc.HasExited)
                proc.Kill(entireProcessTree: true);
        }
        catch { }
    }
}
