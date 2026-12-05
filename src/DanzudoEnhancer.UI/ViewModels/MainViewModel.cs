using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Avalonia.Media.Imaging;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Inference;
using DanzudoEnhancer.Core.Media;
using DanzudoEnhancer.Core.Models;
using DanzudoEnhancer.Core.Pipelines;
using DanzudoEnhancer.Core.Presets;
using DanzudoEnhancer.UI.Controls;
using DanzudoEnhancer.UI.Helpers;
using OpenCvSharp;

namespace DanzudoEnhancer.UI.ViewModels;

/// <summary>
/// Lightweight Studio Coordinator composing modular MVVM sub-ViewModels:
/// Telemetry, Canvas, Inspector, Timeline, Queue, Presets, Settings, and ModelManager.
/// </summary>
public partial class MainViewModel : ViewModelBase, IDisposable
{
    public static readonly HashSet<string> SupportedImageExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"
    };

    public static readonly HashSet<string> SupportedVideoExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".ts", ".m4v"
    };

    private readonly OnnxDirectMlEngine _onnxEngine;
    private readonly ImagePipeline _imagePipeline;
    private readonly VideoPipeline _videoPipeline;
    private readonly FFmpegService _ffmpegService;
    private readonly SettingsService _settingsService;
    private readonly Action<LogMessage> _logHandler;

    private readonly object _matLock = new();
    private CancellationTokenSource? _processingCts;
    private CancellationTokenSource? _previewDebounceCts;
    private CancellationTokenSource? _seekDebounceCts;
    private CancellationTokenSource? _undoDebounceCts;
    private Mat? _originalMat;
    private Mat? _previewEnhancedMat;
    private Mat? _cachedDepthMat;
    private Mat? _cachedSubjectMat;
    private int _mediaGeneration;
    private bool _isApplyingPreset;
    private bool _disposed;

    // Composed Modular Sub-ViewModels
    public TelemetryViewModel Telemetry { get; }
    public CanvasViewModel Canvas { get; }
    public InspectorViewModel Inspector { get; }
    public VideoTimelineViewModel Timeline { get; }
    public BatchQueueViewModel Queue { get; }
    public PresetViewModel Presets { get; }
    public SettingsViewModel Settings { get; }
    public ModelManagerViewModel ModelManager { get; }

    public ObservableCollection<LogMessage> LogMessages { get; } = new();

    // Active Media & Shell State
    [ObservableProperty] private string _inputPath = string.Empty;
    [ObservableProperty] private string _outputPath = string.Empty;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(CanStartProcessing))] private bool _hasMedia;
    [ObservableProperty] private bool _isVideo;
    [ObservableProperty] private string _mediaInfoText = "Nenhum arquivo carregado";
    [ObservableProperty][NotifyPropertyChangedFor(nameof(CanStartProcessing))] private bool _isProcessing;
    [ObservableProperty] private bool _isLogExpanded;
    [ObservableProperty] private bool _isDragOver;

    public bool CanStartProcessing => !IsProcessing && (HasMedia || Queue.QueuedCount > 0);

    public MainViewModel(
        OnnxDirectMlEngine onnxEngine,
        ImagePipeline imagePipeline,
        VideoPipeline videoPipeline,
        FFmpegService ffmpegService,
        SettingsService settingsService,
        TelemetryViewModel telemetry,
        CanvasViewModel canvas,
        InspectorViewModel inspector,
        VideoTimelineViewModel timeline,
        BatchQueueViewModel queue,
        PresetViewModel presets,
        SettingsViewModel settings,
        ModelManagerViewModel modelManager)
    {
        _onnxEngine = onnxEngine;
        _imagePipeline = imagePipeline;
        _videoPipeline = videoPipeline;
        _ffmpegService = ffmpegService;
        _settingsService = settingsService;

        Telemetry = telemetry;
        Canvas = canvas;
        Inspector = inspector;
        Timeline = timeline;
        Queue = queue;
        Presets = presets;
        Settings = settings;
        ModelManager = modelManager;

        // Wire sub-VM events
        Inspector.ParametersChanged += OnInspectorParametersChanged;
        Inspector.DepthEnableActivated += () => _ = EnsureDepthMapCachedAsync();
        Inspector.SubjectEnableActivated += () => _ = EnsureSubjectMaskCachedAsync();

        Canvas.ViewModeChanged += mode =>
        {
            if (mode is ComparisonViewMode.DifferenceMap or ComparisonViewMode.DepthMapOverlay)
                _ = RefreshOverlayBitmapAsync(mode);
        };

        Timeline.SeekRequested += SeekVideoFrameAsync;

        Queue.ApplySettingsToAllRequested += OnApplySettingsToAllQueued;
        Queue.JobSelectedForInspection += job =>
        {
            if (!IsProcessing && File.Exists(job.SourcePath) &&
                !string.Equals(job.SourcePath, InputPath, StringComparison.OrdinalIgnoreCase))
            {
                _ = LoadFileAsync(job.SourcePath, enqueue: false);
            }
        };

        Queue.PropertyChanged += (_, e) =>
        {
            if (e.PropertyName == nameof(BatchQueueViewModel.QueuedCount))
                OnPropertyChanged(nameof(CanStartProcessing));
        };

        Presets.ImagePresetApplied += p =>
        {
            if (IsProcessing) return;
            _isApplyingPreset = true;
            try
            {
                Inspector.ApplyImagePreset(p);
            }
            finally
            {
                _isApplyingPreset = false;
            }
            LoggerService.Instance.LogInfo($"Predefinição de imagem aplicada: {p.Name}");
        };
        Presets.VideoPresetApplied += p =>
        {
            if (IsProcessing) return;
            _isApplyingPreset = true;
            try
            {
                Inspector.ApplyVideoPreset(p);
            }
            finally
            {
                _isApplyingPreset = false;
            }
            LoggerService.Instance.LogInfo($"Predefinição de vídeo aplicada: {p.Name}");
        };
        Presets.UserPresetApplied += entry =>
        {
            if (IsProcessing) return;
            _isApplyingPreset = true;
            try
            {
                Inspector.ApplyUserPreset(entry);
            }
            finally
            {
                _isApplyingPreset = false;
            }
            LoggerService.Instance.LogInfo($"Predefinição personalizada aplicada: {entry.Name}");
        };
        Presets.CreateCurrentPresetRequested += name => new UserPresetEntry
        {
            Name = name,
            Description = Inspector.BuildShortSummary(IsVideo),
            IsVideo = IsVideo,
            ImageSettings = IsVideo ? null : Inspector.BuildImageOptions("", ""),
            VideoSettings = IsVideo ? Inspector.BuildVideoOptions("", "") : null
        };

        Settings.SettingsSaved += () =>
        {
            Inspector.TileSize = _settingsService.Current.DefaultTileSize;
            Inspector.Crf = _settingsService.Current.DefaultCrf;
            if (!string.IsNullOrEmpty(InputPath))
                OutputPath = ResolveCurrentOutputPath(InputPath, IsVideo);
        };

        // Subscribe to logger
        _logHandler = log =>
        {
            UiThreadHelper.Post(() =>
            {
                if (_disposed) return;
                LogMessages.Add(log);
                if (LogMessages.Count > 300) LogMessages.RemoveAt(0);
            });
        };
        LoggerService.Instance.OnMessageLogged += _logHandler;

        // Hardware codecs
        Inspector.TileSize = Telemetry.DetectedHardware.RecommendedTileSize;
        Inspector.PopulateCodecsFromHardware(Telemetry.DetectedHardware);
        _ = InitializeFFmpegCapabilitiesAsync(Telemetry.DetectedHardware);

        LoggerService.Instance.LogInfo($"DanzudoEnhancer Estúdio iniciado. {Telemetry.GpuSummaryBadge} | {Telemetry.DetectedHardware.CpuName} | {Telemetry.SystemMemoryInfo}");
    }

    public static bool IsSupportedFile(string path)
    {
        string ext = Path.GetExtension(path);
        return SupportedImageExtensions.Contains(ext) || SupportedVideoExtensions.Contains(ext);
    }

    public static bool IsVideoFile(string path) => SupportedVideoExtensions.Contains(Path.GetExtension(path));

    public static List<string> ExpandSupportedPaths(IEnumerable<string> rawPaths)
    {
        var results = new List<string>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (string raw in rawPaths)
        {
            if (string.IsNullOrWhiteSpace(raw)) continue;

            if (File.Exists(raw) && IsSupportedFile(raw))
            {
                if (seen.Add(raw)) results.Add(raw);
            }
            else if (Directory.Exists(raw))
            {
                try
                {
                    foreach (string f in Directory.EnumerateFiles(raw, "*.*", SearchOption.AllDirectories))
                    {
                        if (IsSupportedFile(f) && seen.Add(f))
                            results.Add(f);
                    }
                }
                catch (Exception ex)
                {
                    LoggerService.Instance.LogWarning($"Aviso ao varrer pasta '{raw}': {ex.Message}");
                }
            }
        }

        return results;
    }

    public async Task LoadFilesAsync(IEnumerable<string> rawPaths)
    {
        if (IsProcessing) return;

        var files = ExpandSupportedPaths(rawPaths);
        if (files.Count == 0)
        {
            Telemetry.StatusMessage = "Nenhum arquivo de imagem ou vídeo suportado encontrado.";
            return;
        }

        int added = Queue.EnqueueFiles(files, CreateJobForFile);
        if (files.Count > 1)
        {
            LoggerService.Instance.LogInfo($"{added} arquivo(s) adicionado(s) à fila de processamento em lote.");
        }

        await LoadFileAsync(files[0], enqueue: false).ConfigureAwait(true);
    }

    public async Task LoadFileAsync(string filePath, bool enqueue = true)
    {
        if (IsProcessing || string.IsNullOrWhiteSpace(filePath) || !File.Exists(filePath)) return;

        bool isImg = SupportedImageExtensions.Contains(Path.GetExtension(filePath));
        bool isVid = SupportedVideoExtensions.Contains(Path.GetExtension(filePath));
        if (!isImg && !isVid)
        {
            Telemetry.StatusMessage = $"Formato não suportado: {Path.GetExtension(filePath)}";
            return;
        }

        CancelPendingPreview();
        CancelPendingSeek();
        int gen = Interlocked.Increment(ref _mediaGeneration);
        ClearNativeMats();
        Canvas.ReplaceOverlayBitmap(null);

        InputPath = filePath;
        IsVideo = isVid;
        OutputPath = ResolveCurrentOutputPath(filePath, isVid);

        if (isImg)
        {
            Timeline.Reset();
            Telemetry.StatusMessage = "Carregando imagem...";
            var (mat, bmp) = await Task.Run(() => BitmapConversionHelper.LoadFromFile(filePath)).ConfigureAwait(true);

            if (gen != _mediaGeneration || _disposed)
            {
                mat?.Dispose();
                bmp?.Dispose();
                return;
            }

            if (mat == null || bmp == null)
            {
                HasMedia = false;
                Telemetry.StatusMessage = "Falha ao carregar a imagem.";
                return;
            }

            lock (_matLock)
            {
                _originalMat = mat;
            }

            Canvas.SetBothBitmaps(bmp, bmp);
            HasMedia = true;
            MediaInfoText = $"Foto: {mat.Width}×{mat.Height} | {Path.GetFileName(filePath)}";
            Telemetry.StatusMessage = "Pronto";
            TriggerFastPreview();
        }
        else
        {
            HasMedia = true;
            Telemetry.StatusMessage = "Analisando vídeo e extraindo quadro inicial...";
            try
            {
                var probeTask = _ffmpegService.ProbeVideoAsync(filePath);
                var frameTask = _ffmpegService.ExtractSingleFrameAsync(filePath, 0.0);
                await Task.WhenAll(probeTask, frameTask).ConfigureAwait(true);

                if (gen != _mediaGeneration || _disposed)
                {
                    (await frameTask)?.Dispose();
                    return;
                }

                VideoInfo vInfo = await probeTask;
                Timeline.LoadVideoInfo(vInfo);
                MediaInfoText = $"Vídeo: {vInfo.Width}×{vInfo.Height} @ {vInfo.Fps:0.##} fps | {TelemetryViewModel.FormatDuration(vInfo.Duration)} | {Path.GetFileName(filePath)}";

                Mat? firstFrame = await frameTask;
                if (firstFrame != null)
                {
                    var frameBmp = await Task.Run(() => BitmapConversionHelper.ToAvaloniaBitmap(firstFrame)).ConfigureAwait(true);
                    if (gen != _mediaGeneration || _disposed)
                    {
                        firstFrame.Dispose();
                        frameBmp?.Dispose();
                        return;
                    }

                    lock (_matLock)
                    {
                        _originalMat = firstFrame;
                    }
                    Canvas.SetBothBitmaps(frameBmp, frameBmp);
                    TriggerFastPreview();
                }

                Telemetry.StatusMessage = "Pronto";
            }
            catch (Exception ex)
            {
                MediaInfoText = $"Vídeo: {Path.GetFileName(filePath)}";
                Telemetry.StatusMessage = $"Aviso ao sondar vídeo: {ex.Message}";
                LoggerService.Instance.LogWarning($"Falha ao sondar vídeo '{Path.GetFileName(filePath)}': {ex.Message}");
            }
        }

        if (enqueue)
        {
            Queue.EnqueueFiles(new[] { filePath }, CreateJobForFile);
        }

        LoggerService.Instance.LogInfo($"Arquivo carregado: {Path.GetFileName(filePath)}");
    }

    [RelayCommand]
    public void RemoveMedia()
    {
        if (IsProcessing) return;

        CancelPendingPreview();
        CancelPendingSeek();
        Interlocked.Increment(ref _mediaGeneration);

        if (!string.IsNullOrEmpty(InputPath))
        {
            var queuedForCurrent = Queue.Items
                .Where(j => string.Equals(j.SourcePath, InputPath, StringComparison.OrdinalIgnoreCase) && j.Status == JobStatus.Queued)
                .ToList();
            foreach (var item in queuedForCurrent)
                Queue.Items.Remove(item);
            Queue.RefreshCounters();
        }

        ClearNativeMats();
        Canvas.ClearAllBitmaps();
        Timeline.Reset();

        HasMedia = false;
        IsVideo = false;
        InputPath = string.Empty;
        OutputPath = string.Empty;
        MediaInfoText = "Nenhum arquivo carregado";
        Telemetry.ResetJobTelemetry("Pronto");
        LoggerService.Instance.LogInfo("Mídia atual removida.");
    }

    public void PickFocusAtNormalizedPoint(double normX, double normY)
    {
        Canvas.IsFocusPickMode = false;
        Inspector.EnableDepthDof = true;

        float? sampledDepth = null;
        lock (_matLock)
        {
            if (_cachedDepthMat != null && !_cachedDepthMat.Empty())
            {
                int px = Math.Clamp((int)Math.Round(normX * (_cachedDepthMat.Width - 1)), 0, _cachedDepthMat.Width - 1);
                int py = Math.Clamp((int)Math.Round(normY * (_cachedDepthMat.Height - 1)), 0, _cachedDepthMat.Height - 1);
                sampledDepth = _cachedDepthMat.At<float>(py, px);
            }
        }

        if (sampledDepth.HasValue)
        {
            Inspector.FocusDepth = Math.Clamp(Math.Round(sampledDepth.Value, 3), 0.0, 1.0);
            Inspector.RecordUndoCheckpoint();
            Telemetry.StatusMessage = $"Plano de foco definido em {Inspector.FocusDepth:0.00}";
            return;
        }

        _ = Task.Run(async () =>
        {
            await EnsureDepthMapCachedAsync().ConfigureAwait(false);
            float? depthAfter = null;
            lock (_matLock)
            {
                if (_cachedDepthMat != null && !_cachedDepthMat.Empty())
                {
                    int px = Math.Clamp((int)Math.Round(normX * (_cachedDepthMat.Width - 1)), 0, _cachedDepthMat.Width - 1);
                    int py = Math.Clamp((int)Math.Round(normY * (_cachedDepthMat.Height - 1)), 0, _cachedDepthMat.Height - 1);
                    depthAfter = _cachedDepthMat.At<float>(py, px);
                }
            }

            if (depthAfter.HasValue)
            {
                double val = Math.Clamp(Math.Round(depthAfter.Value, 3), 0.0, 1.0);
                UiThreadHelper.Post(() =>
                {
                    Inspector.FocusDepth = val;
                    Inspector.RecordUndoCheckpoint();
                    Telemetry.StatusMessage = $"Plano de foco definido em {val:0.00}";
                });
            }
        });
    }

    public async Task RunAiRoiPreviewAsync((int X, int Y, int Width, int Height)? visibleRoi)
    {
        if (IsProcessing || Canvas.IsRunningAiRoiPreview || !HasMedia) return;

        Mat? sourceClone;
        Mat? depthClone = null;
        Mat? subjectClone = null;
        int gen;
        lock (_matLock)
        {
            if (_originalMat == null || _originalMat.Empty()) return;
            sourceClone = _originalMat.Clone();
            if (_cachedDepthMat != null && !_cachedDepthMat.Empty()) depthClone = _cachedDepthMat.Clone();
            if (_cachedSubjectMat != null && !_cachedSubjectMat.Empty()) subjectClone = _cachedSubjectMat.Clone();
            gen = _mediaGeneration;
        }

        Canvas.IsRunningAiRoiPreview = true;
        Telemetry.StatusMessage = "Calculando prévia IA em resolução 1:1 na região visível...";
        var opts = Inspector.BuildImageOptions(InputPath, OutputPath);
        opts.RegionOfInterest = visibleRoi ?? (0, 0, Math.Min(512, sourceClone.Width), Math.Min(512, sourceClone.Height));

        try
        {
            var roi = opts.RegionOfInterest.Value;
            using Mat roiAi = await Task.Run(() => _imagePipeline.ProcessMatAsync(
                sourceClone, opts, null, msg => LoggerService.Instance.LogInfo($"[Prévia IA ROI] {msg}"),
                depthClone, CancellationToken.None, subjectClone)).ConfigureAwait(true);

            if (gen != _mediaGeneration || _disposed) return;

            var composedBmp = await Task.Run(() =>
            {
                using Mat basePreview = sourceClone.Clone();
                using Mat roiFit = new Mat();
                Cv2.Resize(roiAi, roiFit, new Size(roi.Width, roi.Height), 0, 0, InterpolationFlags.Area);
                using Mat dstSub = new Mat(basePreview, new Rect(roi.X, roi.Y, roi.Width, roi.Height));
                roiFit.CopyTo(dstSub);
                Cv2.Rectangle(basePreview, new Rect(roi.X, roi.Y, roi.Width, roi.Height), new Scalar(246, 130, 59), 2);
                return BitmapConversionHelper.ToAvaloniaBitmap(basePreview);
            }).ConfigureAwait(true);

            if (composedBmp != null && gen == _mediaGeneration && !_disposed)
            {
                Canvas.ReplaceEnhancedBitmap(composedBmp);
                Telemetry.StatusMessage = $"Prévia IA 1:1 aplicada na região ({roi.Width}×{roi.Height}px).";
            }
        }
        catch (Exception ex)
        {
            Telemetry.StatusMessage = $"Erro na prévia IA ROI: {ex.Message}";
            LoggerService.Instance.LogError($"Erro na prévia IA ROI: {ex.Message}");
        }
        finally
        {
            sourceClone.Dispose();
            depthClone?.Dispose();
            subjectClone?.Dispose();
            Canvas.IsRunningAiRoiPreview = false;
        }
    }

    [RelayCommand] public Task RenderVideoPreview2sAsync() => RenderVideoPreviewClipInternalAsync(2.0);
    [RelayCommand] public Task RenderVideoPreview5sAsync() => RenderVideoPreviewClipInternalAsync(5.0);

    private async Task RenderVideoPreviewClipInternalAsync(double durationSeconds)
    {
        if (IsProcessing || !IsVideo || string.IsNullOrEmpty(InputPath) || !File.Exists(InputPath))
            return;

        CancelPendingPreview();
        IsProcessing = true;
        _processingCts?.Dispose();
        _processingCts = new CancellationTokenSource();
        var token = _processingCts.Token;

        Telemetry.StatusMessage = $"Renderizando prévia de vídeo ({durationSeconds:0}s)...";
        var progressReporter = new Progress<TelemetrySnapshot>(snap => Telemetry.ApplyJobTelemetry(snap));

        try
        {
            var (trimStart, trimEnd) = Timeline.GetEffectiveTrim();
            var opts = Inspector.BuildVideoOptions(InputPath, ResolveCurrentOutputPath(InputPath, true), trimStart, trimEnd);
            double startSec = Math.Max(0.0, Timeline.CurrentPositionSeconds > 0.05 ? Timeline.CurrentPositionSeconds : (trimStart ?? 0.0));

            string savedClip = await Task.Run(() => _videoPipeline.RenderPreviewClipAsync(
                opts, startSec, durationSeconds, progressReporter, msg => LoggerService.Instance.LogInfo(msg), token), token).ConfigureAwait(true);

            Telemetry.StatusMessage = $"Prévia ({durationSeconds:0}s) salva: {Path.GetFileName(savedClip)}";
            LoggerService.Instance.LogInfo($"Clipe de prévia renderizado: {savedClip}");
        }
        catch (OperationCanceledException)
        {
            Telemetry.StatusMessage = "Renderização da prévia cancelada.";
        }
        catch (Exception ex)
        {
            Telemetry.StatusMessage = $"Erro na prévia de vídeo: {ex.Message}";
            LoggerService.Instance.LogError($"Erro na prévia de vídeo: {ex.Message}");
        }
        finally
        {
            IsProcessing = false;
            _processingCts?.Dispose();
            _processingCts = null;
        }
    }

    [RelayCommand]
    public async Task StartProcessingAsync()
    {
        if (IsProcessing) return;

        var pendingJobs = Queue.Items.Where(j => j.Status == JobStatus.Queued || j.Status == JobStatus.Failed).ToList();
        if (pendingJobs.Count == 0 && HasMedia && !string.IsNullOrEmpty(InputPath))
        {
            var rerun = CreateJobForFile(InputPath);
            if (rerun != null)
            {
                Queue.Items.Add(rerun);
                pendingJobs.Add(rerun);
            }
        }

        if (pendingJobs.Count == 0)
        {
            Telemetry.StatusMessage = "Nenhum arquivo na fila para processar.";
            return;
        }

        CancelPendingPreview();
        IsProcessing = true;
        Queue.Resume();
        _processingCts?.Dispose();
        _processingCts = new CancellationTokenSource();
        var token = _processingCts.Token;

        LoggerService.Instance.LogInfo($"Iniciando lote com {pendingJobs.Count} item(ns)...");
        int completedCount = 0;
        int failedCount = 0;
        string? lastSavedPath = null;

        try
        {
            foreach (var job in pendingJobs)
            {
                if (Queue.IsPaused)
                {
                    job.Status = JobStatus.Paused;
                    Telemetry.StatusMessage = "Fila pausada. Clique em 'Retomar Fila' para continuar.";
                    await Queue.WaitIfPausedAsync(token).ConfigureAwait(true);
                }

                token.ThrowIfCancellationRequested();

                job.Status = JobStatus.Processing;
                job.ErrorMessage = string.Empty;
                job.StartTime = DateTime.UtcNow;
                job.EndTime = null;
                job.Progress = 0;
                Queue.RefreshCounters();

                Telemetry.StatusMessage = $"Processando {job.FileName}...";
                Telemetry.ProcessingFpsText = "--";
                Telemetry.EtaText = "--:--";

                var progressReporter = new Progress<TelemetrySnapshot>(snap =>
                {
                    Telemetry.ApplyJobTelemetry(snap);
                    job.Progress = Telemetry.ProgressPercentage;
                    job.CurrentStage = snap.StageName;
                    job.ProcessingFps = snap.CurrentFps;
                    job.EstimatedTimeRemaining = Telemetry.EtaText;
                });

                try
                {
                    if (job.MediaType == MediaType.Image)
                    {
                        var opts = (job.SourcePath == InputPath && pendingJobs.Count == 1)
                            ? Inspector.BuildImageOptions(job.SourcePath, ResolveCurrentOutputPath(job.SourcePath, false))
                            : (job.ImageOptions ?? Inspector.BuildImageOptions(job.SourcePath, ResolveCurrentOutputPath(job.SourcePath, false)));

                        await Task.Run(() => _imagePipeline.ProcessImageFileAsync(
                            opts, progressReporter, msg => LoggerService.Instance.LogInfo(msg), token), token).ConfigureAwait(true);

                        job.OutputPath = opts.OutputPath;
                        lastSavedPath = opts.OutputPath;

                        if (string.Equals(job.SourcePath, InputPath, StringComparison.OrdinalIgnoreCase) && File.Exists(opts.OutputPath))
                        {
                            var (mat, bmp) = await Task.Run(() => BitmapConversionHelper.LoadFromFile(opts.OutputPath), token).ConfigureAwait(true);
                            if (mat != null && bmp != null)
                            {
                                lock (_matLock)
                                {
                                    _previewEnhancedMat?.Dispose();
                                    _previewEnhancedMat = mat;
                                }
                                Canvas.ReplaceEnhancedBitmap(bmp);
                            }
                        }
                    }
                    else
                    {
                        var (trimStart, trimEnd) = Timeline.GetEffectiveTrim();
                        var opts = (job.SourcePath == InputPath && pendingJobs.Count == 1)
                            ? Inspector.BuildVideoOptions(job.SourcePath, ResolveCurrentOutputPath(job.SourcePath, true), trimStart, trimEnd)
                            : (job.VideoOptions ?? Inspector.BuildVideoOptions(job.SourcePath, ResolveCurrentOutputPath(job.SourcePath, true)));

                        await Task.Run(() => _videoPipeline.ProcessVideoAsync(
                            opts, progressReporter, msg => LoggerService.Instance.LogInfo(msg), token), token).ConfigureAwait(true);

                        job.OutputPath = opts.OutputPath;
                        lastSavedPath = opts.OutputPath;
                    }

                    job.Status = JobStatus.Completed;
                    job.EndTime = DateTime.UtcNow;
                    job.Progress = 100.0;
                    job.CurrentStage = "Concluído";
                    completedCount++;
                    Queue.RefreshCounters();
                    LoggerService.Instance.LogInfo($"Item concluído: {job.FileName} -> {job.OutputPath}");
                }
                catch (OperationCanceledException)
                {
                    job.Status = JobStatus.Cancelled;
                    job.EndTime = DateTime.UtcNow;
                    job.CurrentStage = "Cancelado";
                    Queue.RefreshCounters();
                    throw;
                }
                catch (Exception ex)
                {
                    failedCount++;
                    job.Status = JobStatus.Failed;
                    job.EndTime = DateTime.UtcNow;
                    job.ErrorMessage = ex.Message;
                    job.CurrentStage = "Erro";
                    Queue.RefreshCounters();
                    Telemetry.StatusMessage = $"Erro em {job.FileName}: {ex.Message}";
                    LoggerService.Instance.LogError($"Falha em '{job.FileName}': {ex.Message}");

                    if (_settingsService.Current.AutoPauseQueueOnError && pendingJobs.Count > 1)
                    {
                        Queue.Pause();
                    }
                }
            }

            Telemetry.StatusMessage = failedCount == 0
                ? $"Concluído! {completedCount} item(ns) salvo(s)."
                : $"Concluído com avisos: {completedCount} sucesso(s), {failedCount} erro(s).";

            if (_settingsService.Current.OpenFolderOnComplete && !string.IsNullOrEmpty(lastSavedPath))
            {
                BatchQueueViewModel.OpenPathInExplorer(lastSavedPath);
            }
        }
        catch (OperationCanceledException)
        {
            Telemetry.StatusMessage = "Processamento cancelado pelo usuário.";
            LoggerService.Instance.LogWarning("Processamento cancelado pelo usuário.");
        }
        finally
        {
            IsProcessing = false;
            Queue.Resume();
            _processingCts?.Dispose();
            _processingCts = null;
        }
    }

    [RelayCommand]
    public void CancelProcessing()
    {
        Queue.Resume();
        if (_processingCts != null && !_processingCts.IsCancellationRequested)
        {
            _processingCts.Cancel();
            LoggerService.Instance.LogWarning("Cancelamento solicitado...");
        }
    }

    [RelayCommand]
    public void ToggleLogs() => IsLogExpanded = !IsLogExpanded;

    private JobItem? CreateJobForFile(string path)
    {
        bool isVid = IsVideoFile(path);
        string outPath = ResolveCurrentOutputPath(path, isVid);
        var (trimStart, trimEnd) = isVid && string.Equals(path, InputPath, StringComparison.OrdinalIgnoreCase)
            ? Timeline.GetEffectiveTrim()
            : (null, null);

        return new JobItem
        {
            SourcePath = path,
            OutputPath = outPath,
            MediaType = isVid ? MediaType.Video : MediaType.Image,
            Status = JobStatus.Queued,
            OptionsSummary = Inspector.BuildShortSummary(isVid),
            ImageOptions = isVid ? null : Inspector.BuildImageOptions(path, outPath),
            VideoOptions = isVid ? Inspector.BuildVideoOptions(path, outPath, trimStart, trimEnd) : null
        };
    }

    private void OnApplySettingsToAllQueued()
    {
        Queue.ApplySettingsSnapshotToPending(job =>
        {
            bool isVid = job.MediaType == MediaType.Video;
            string outPath = ResolveCurrentOutputPath(job.SourcePath, isVid);
            job.OutputPath = outPath;
            job.OptionsSummary = Inspector.BuildShortSummary(isVid);
            job.ImageOptions = isVid ? null : Inspector.BuildImageOptions(job.SourcePath, outPath);
            job.VideoOptions = isVid ? Inspector.BuildVideoOptions(job.SourcePath, outPath) : null;
        });
    }

    private string ResolveCurrentOutputPath(string inputPath, bool isVideo) =>
        OutputPathResolver.ResolveOutputPath(
            inputPath,
            _settingsService.Current,
            isVideo,
            Inspector.SelectedCategory,
            Inspector.SelectedModel,
            Inspector.SelectedCodec,
            Inspector.SelectedExportFormat);

    private void OnInspectorParametersChanged()
    {
        if (!_isApplyingPreset)
            Presets.ClearActivePreset();

        if (!string.IsNullOrEmpty(InputPath))
            OutputPath = ResolveCurrentOutputPath(InputPath, IsVideo);

        ScheduleDebouncedUndoCheckpoint();
        TriggerFastPreview();
    }

    private void ScheduleDebouncedUndoCheckpoint()
    {
        var prev = _undoDebounceCts;
        _undoDebounceCts = null;
        if (prev != null) { try { prev.Cancel(); } catch { } prev.Dispose(); }

        var cts = new CancellationTokenSource();
        _undoDebounceCts = cts;
        var token = cts.Token;

        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(350, token).ConfigureAwait(false);
                UiThreadHelper.Post(() =>
                {
                    if (!_disposed && !token.IsCancellationRequested)
                        Inspector.RecordUndoCheckpoint();
                });
            }
            catch (OperationCanceledException) { }
        }, CancellationToken.None);
    }

    private async Task SeekVideoFrameAsync(double timestampSeconds)
    {
        if (!IsVideo || string.IsNullOrEmpty(InputPath) || IsProcessing || _disposed)
            return;

        CancelPendingSeek();
        var cts = new CancellationTokenSource();
        _seekDebounceCts = cts;
        var token = cts.Token;
        int gen = _mediaGeneration;

        Timeline.IsScrubbingFrame = true;
        try
        {
            await Task.Delay(80, token).ConfigureAwait(false);
            Mat? frame = await _ffmpegService.ExtractSingleFrameAsync(InputPath, timestampSeconds, token).ConfigureAwait(false);
            if (frame == null || token.IsCancellationRequested || gen != _mediaGeneration || _disposed)
            {
                frame?.Dispose();
                return;
            }

            var bmp = BitmapConversionHelper.ToAvaloniaBitmap(frame);
            if (bmp == null || token.IsCancellationRequested || gen != _mediaGeneration || _disposed)
            {
                frame.Dispose();
                bmp?.Dispose();
                return;
            }

            lock (_matLock)
            {
                _originalMat?.Dispose();
                _originalMat = frame;
                _cachedDepthMat?.Dispose();
                _cachedDepthMat = null;
                _cachedSubjectMat?.Dispose();
                _cachedSubjectMat = null;
            }

            UiThreadHelper.Post(() =>
            {
                if (gen != _mediaGeneration || _disposed) { bmp.Dispose(); return; }
                Canvas.SetBothBitmaps(bmp, bmp);
                TriggerFastPreview();
            });
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            LoggerService.Instance.LogDebug($"Aviso ao navegar no quadro do vídeo: {ex.Message}");
        }
        finally
        {
            UiThreadHelper.Post(() => Timeline.IsScrubbingFrame = false);
        }
    }

    private async Task InitializeFFmpegCapabilitiesAsync(SystemHardwareInfo hw)
    {
        try
        {
            if (!_ffmpegService.IsFFmpegAvailable)
            {
                LoggerService.Instance.LogWarning("FFmpeg não encontrado no PATH ou na pasta tools.");
                return;
            }

            await _ffmpegService.ProbeCapabilitiesAsync().ConfigureAwait(false);
            var recommended = _ffmpegService.GetRecommendedCodecs(hw.HasHevc422Nvenc);

            UiThreadHelper.Post(() =>
            {
                if (_disposed) return;
                Inspector.UpdateCodecsList(recommended, hw.RecommendedVideoCodec);
            });
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogWarning($"Falha ao sondar FFmpeg: {ex.Message}");
        }
    }

    private async Task EnsureDepthMapCachedAsync()
    {
        Mat? clone;
        int gen;
        lock (_matLock)
        {
            if (_originalMat == null || _originalMat.Empty() || _cachedDepthMat != null) return;
            clone = _originalMat.Clone();
            gen = _mediaGeneration;
        }

        try
        {
            UiThreadHelper.Post(() => Telemetry.StatusMessage = "Calculando mapa de profundidade (Depth Anything V2)...");
            Mat depth = await Task.Run(() => _onnxEngine.EstimateDepthAsync(clone)).ConfigureAwait(false);

            bool keep = false;
            lock (_matLock)
            {
                if (gen == _mediaGeneration && !_disposed)
                {
                    _cachedDepthMat?.Dispose();
                    _cachedDepthMat = depth;
                    keep = true;
                }
            }
            if (!keep) { depth.Dispose(); return; }

            UiThreadHelper.Post(() =>
            {
                Telemetry.StatusMessage = "Pronto";
                TriggerFastPreview();
                if (Canvas.SelectedViewMode == ComparisonViewMode.DepthMapOverlay)
                    _ = RefreshOverlayBitmapAsync(ComparisonViewMode.DepthMapOverlay);
            });
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogWarning($"Falha ao estimar profundidade: {ex.Message}");
            UiThreadHelper.Post(() => Telemetry.StatusMessage = "Pronto");
        }
        finally
        {
            clone.Dispose();
        }
    }

    private async Task EnsureSubjectMaskCachedAsync()
    {
        Mat? clone;
        int gen;
        lock (_matLock)
        {
            if (_originalMat == null || _originalMat.Empty() || _cachedSubjectMat != null) return;
            clone = _originalMat.Clone();
            gen = _mediaGeneration;
        }

        try
        {
            UiThreadHelper.Post(() => Telemetry.StatusMessage = "Calculando máscara de sujeito (RMBG 1.4)...");
            Mat mask = await Task.Run(() => _onnxEngine.EstimateSubjectMaskAsync(clone)).ConfigureAwait(false);

            bool keep = false;
            lock (_matLock)
            {
                if (gen == _mediaGeneration && !_disposed)
                {
                    _cachedSubjectMat?.Dispose();
                    _cachedSubjectMat = mask;
                    keep = true;
                }
            }
            if (!keep) { mask.Dispose(); return; }

            UiThreadHelper.Post(() =>
            {
                Telemetry.StatusMessage = "Pronto";
                TriggerFastPreview();
            });
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogWarning($"Falha ao segmentar sujeito: {ex.Message}");
            UiThreadHelper.Post(() => Telemetry.StatusMessage = "Pronto");
        }
        finally
        {
            clone.Dispose();
        }
    }

    private async Task RefreshOverlayBitmapAsync(ComparisonViewMode mode)
    {
        if (mode == ComparisonViewMode.DepthMapOverlay)
        {
            await EnsureDepthMapCachedAsync().ConfigureAwait(false);

            Mat? depthClone;
            int gen;
            lock (_matLock)
            {
                if (_cachedDepthMat == null || _cachedDepthMat.Empty()) return;
                depthClone = _cachedDepthMat.Clone();
                gen = _mediaGeneration;
            }

            try
            {
                var bmp = await Task.Run(() =>
                {
                    using Mat u8 = new Mat();
                    depthClone.ConvertTo(u8, MatType.CV_8UC1, 255.0);
                    using Mat colored = new Mat();
                    Cv2.ApplyColorMap(u8, colored, ColormapTypes.Inferno);
                    return BitmapConversionHelper.ToAvaloniaBitmap(colored);
                }).ConfigureAwait(false);

                if (bmp != null)
                {
                    UiThreadHelper.Post(() =>
                    {
                        if (gen != _mediaGeneration || _disposed) { bmp.Dispose(); return; }
                        Canvas.ReplaceOverlayBitmap(bmp);
                    });
                }
            }
            finally
            {
                depthClone.Dispose();
            }
            return;
        }

        if (mode == ComparisonViewMode.DifferenceMap)
        {
            Mat? origClone;
            Mat? enhClone;
            int gen;
            lock (_matLock)
            {
                if (_originalMat == null || _originalMat.Empty() || _previewEnhancedMat == null || _previewEnhancedMat.Empty())
                    return;
                origClone = _originalMat.Clone();
                enhClone = _previewEnhancedMat.Clone();
                gen = _mediaGeneration;
            }

            try
            {
                var bmp = await Task.Run(() =>
                {
                    Mat origSized = origClone;
                    Mat? resizedOrig = null;
                    try
                    {
                        if (origClone.Width != enhClone.Width || origClone.Height != enhClone.Height)
                        {
                            resizedOrig = new Mat();
                            Cv2.Resize(origClone, resizedOrig, new Size(enhClone.Width, enhClone.Height), 0, 0, InterpolationFlags.Area);
                            origSized = resizedOrig;
                        }

                        using Mat diff = new Mat();
                        Cv2.Absdiff(enhClone, origSized, diff);
                        using Mat gray = new Mat();
                        Cv2.CvtColor(diff, gray, ColorConversionCodes.BGR2GRAY);
                        using Mat boosted = new Mat();
                        gray.ConvertTo(boosted, MatType.CV_8UC1, 4.0);
                        using Mat heatmap = new Mat();
                        Cv2.ApplyColorMap(boosted, heatmap, ColormapTypes.Inferno);
                        return BitmapConversionHelper.ToAvaloniaBitmap(heatmap);
                    }
                    finally
                    {
                        resizedOrig?.Dispose();
                    }
                }).ConfigureAwait(false);

                if (bmp != null)
                {
                    UiThreadHelper.Post(() =>
                    {
                        if (gen != _mediaGeneration || _disposed) { bmp.Dispose(); return; }
                        Canvas.ReplaceOverlayBitmap(bmp);
                    });
                }
            }
            finally
            {
                origClone.Dispose();
                enhClone.Dispose();
            }
        }
    }

    private void TriggerFastPreview()
    {
        if (IsProcessing || _disposed) return;

        Mat? sourceClone;
        Mat? depthClone = null;
        Mat? subjectClone = null;
        int gen;
        lock (_matLock)
        {
            if (_originalMat == null || _originalMat.Empty()) return;
            sourceClone = _originalMat.Clone();
            if (Inspector.EnableDepthDof && _cachedDepthMat != null && !_cachedDepthMat.Empty())
                depthClone = _cachedDepthMat.Clone();
            if (Inspector.EnableSubjectFocus && _cachedSubjectMat != null && !_cachedSubjectMat.Empty())
                subjectClone = _cachedSubjectMat.Clone();
            gen = _mediaGeneration;
        }

        CancelPendingPreview();
        var cts = new CancellationTokenSource();
        _previewDebounceCts = cts;
        var token = cts.Token;

        var opts = Inspector.BuildImageOptions(InputPath, OutputPath);
        opts.EnableUpscale = false;
        opts.EnableFaceRestore = false;

        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(25, token).ConfigureAwait(false);
                token.ThrowIfCancellationRequested();

                Mat workMat = sourceClone;
                Mat? resizedWork = null;
                Mat? resizedDepth = null;
                Mat? resizedSubject = null;
                try
                {
                    int maxSide = Math.Max(sourceClone.Width, sourceClone.Height);
                    if (maxSide > 1600)
                    {
                        double scale = 1600.0 / maxSide;
                        resizedWork = new Mat();
                        Cv2.Resize(sourceClone, resizedWork,
                            new Size(Math.Max(1, (int)Math.Round(sourceClone.Width * scale)),
                                     Math.Max(1, (int)Math.Round(sourceClone.Height * scale))),
                            0, 0, InterpolationFlags.Area);
                        workMat = resizedWork;
                    }

                    Mat? depthForPreview = depthClone;
                    if (opts.EnableDepthDof && depthClone != null &&
                        (depthClone.Width != workMat.Width || depthClone.Height != workMat.Height))
                    {
                        resizedDepth = new Mat();
                        Cv2.Resize(depthClone, resizedDepth, new Size(workMat.Width, workMat.Height), 0, 0, InterpolationFlags.Linear);
                        depthForPreview = resizedDepth;
                    }

                    Mat? subjectForPreview = subjectClone;
                    if (opts.EnableSubjectFocus && subjectClone != null &&
                        (subjectClone.Width != workMat.Width || subjectClone.Height != workMat.Height))
                    {
                        resizedSubject = new Mat();
                        Cv2.Resize(subjectClone, resizedSubject, new Size(workMat.Width, workMat.Height), 0, 0, InterpolationFlags.Linear);
                        subjectForPreview = resizedSubject;
                    }

                    Mat previewResult = await _imagePipeline.ProcessMatAsync(
                        workMat, opts, null, null, depthForPreview, token, subjectForPreview).ConfigureAwait(false);

                    if (token.IsCancellationRequested || gen != _mediaGeneration || _disposed)
                    {
                        previewResult.Dispose();
                        return;
                    }

                    var newBmp = BitmapConversionHelper.ToAvaloniaBitmap(previewResult);
                    lock (_matLock)
                    {
                        if (gen == _mediaGeneration && !_disposed)
                        {
                            _previewEnhancedMat?.Dispose();
                            _previewEnhancedMat = previewResult;
                        }
                        else
                        {
                            previewResult.Dispose();
                        }
                    }

                    if (newBmp == null) return;

                    UiThreadHelper.Post(() =>
                    {
                        if (token.IsCancellationRequested || gen != _mediaGeneration || _disposed)
                        {
                            newBmp.Dispose();
                            return;
                        }
                        Canvas.ReplaceEnhancedBitmap(newBmp);
                        if (Canvas.SelectedViewMode == ComparisonViewMode.DifferenceMap)
                            _ = RefreshOverlayBitmapAsync(ComparisonViewMode.DifferenceMap);
                    });
                }
                finally
                {
                    resizedSubject?.Dispose();
                    resizedDepth?.Dispose();
                    resizedWork?.Dispose();
                    subjectClone?.Dispose();
                    depthClone?.Dispose();
                    sourceClone.Dispose();
                }
            }
            catch (OperationCanceledException)
            {
                subjectClone?.Dispose();
                depthClone?.Dispose();
                sourceClone.Dispose();
            }
            catch (Exception ex)
            {
                subjectClone?.Dispose();
                depthClone?.Dispose();
                sourceClone.Dispose();
                LoggerService.Instance.LogDebug($"Erro na pré-visualização: {ex.Message}");
            }
        }, CancellationToken.None);
    }

    private void CancelPendingPreview()
    {
        var prev = _previewDebounceCts;
        _previewDebounceCts = null;
        if (prev != null) { try { prev.Cancel(); } catch { } prev.Dispose(); }
    }

    private void CancelPendingSeek()
    {
        var prev = _seekDebounceCts;
        _seekDebounceCts = null;
        if (prev != null) { try { prev.Cancel(); } catch { } prev.Dispose(); }
    }

    private void ClearNativeMats()
    {
        lock (_matLock)
        {
            _originalMat?.Dispose(); _originalMat = null;
            _previewEnhancedMat?.Dispose(); _previewEnhancedMat = null;
            _cachedDepthMat?.Dispose(); _cachedDepthMat = null;
            _cachedSubjectMat?.Dispose(); _cachedSubjectMat = null;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        LoggerService.Instance.OnMessageLogged -= _logHandler;
        CancelPendingPreview();
        CancelPendingSeek();

        var undoCts = _undoDebounceCts;
        _undoDebounceCts = null;
        if (undoCts != null) { try { undoCts.Cancel(); } catch { } undoCts.Dispose(); }

        try { _processingCts?.Cancel(); } catch { }
        _processingCts?.Dispose();
        _processingCts = null;

        ClearNativeMats();
        Canvas.Dispose();
        Telemetry.Dispose();
    }
}
