using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Linq;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Inference;
using DanzudoEnhancer.Core.Inference.Contracts;
using DanzudoEnhancer.Core.Models;
using DanzudoEnhancer.Core.Presets;

namespace DanzudoEnhancer.UI.ViewModels;

public record CategoryOption(ProcessingCategory Value, string Label)
{
    public override string ToString() => Label;
}

public record ModelOption(string Id, string DisplayName, string Architecture, int NativeScale, bool IsInstalled)
{
    public string ShortScaleBadge => $"{Architecture} • {NativeScale}X";
    public string InstallStatusTooltip => IsInstalled ? "Instalado localmente" : "Não baixado — abra 'Modelos' para baixar";
    public override string ToString() => DisplayName;
}

public record FpsOption(double Value, string Label)
{
    public override string ToString() => Label;
}

public record CodecOption(string Id, string Label)
{
    public override string ToString() => Label;
}

public record ExportFormatOption(ImageExportFormat Value, string Label)
{
    public override string ToString() => Label;
}

/// <summary>
/// Manages all photo and video enhancement parameters, 2-way option catalogs,
/// per-section resets, and full Undo/Redo history via ParameterSnapshot.
/// </summary>
public partial class InspectorViewModel : ViewModelBase
{
    private readonly UndoRedoStack<ParameterSnapshot> _undoStack = new(50);
    private readonly ModelManagerService? _modelManager;
    private bool _suppressNotifications;

    // Categories, Models & 2-Way Options
    [ObservableProperty] private ProcessingCategory _selectedCategory = ProcessingCategory.Upscale2xNatural;
    [ObservableProperty] private CategoryOption? _selectedCategoryOption;
    [ObservableProperty] private string _selectedModel = "4x-ultrasharp-v2";
    [ObservableProperty] private ModelOption? _selectedModelOption;
    [ObservableProperty] private ObservableCollection<string> _availableModels = new();
    public ObservableCollection<ModelOption> AvailableModelOptions { get; } = new();

    // Filters - Tuning Parameters
    [ObservableProperty] private bool _enableUpscale = true;
    [ObservableProperty] private bool _enableDeHaze;
    [ObservableProperty] private double _deHazeStrength = 0.45;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsDetailActive))] private bool _enableDenoise = true;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsDetailActive))] private double _denoiseStrength = 0.08;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsDetailActive))] private bool _enableSharpen = true;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsDetailActive))] private double _sharpenStrength = 0.30;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsDetailActive))] private bool _enableClarity;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsDetailActive))] private double _clarityStrength = 0.0;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsColorActive))] private bool _enableColor = true;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsColorActive))] private double _colorStrength = 0.22;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsColorActive))] private bool _enableTonemap = true;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsColorActive))] private double _tonemapStrength = 0.08;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsColorActive))] private bool _enableWhiteBalance;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsColorActive))] private double _temperature = 0.0;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsColorActive))] private double _tint = 0.0;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsColorActive))] private double _gamma = 1.0;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsColorActive))] private double _saturation = 1.04;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsColorActive))] private double _contrast = 1.08;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsColorActive))] private double _vibrance = 0.0;

    // Portrait, Subject Focus & Optical Bokeh
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsPortraitActive))] private bool _enableSubjectFocus;
    [ObservableProperty] private double _subjectFocusStrength = 0.50;
    [ObservableProperty] private double _backgroundBlurStrength = 0.25;
    [ObservableProperty] private double _backgroundDesat = 0.10;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsPortraitActive))] private bool _enableDepthDof;
    [ObservableProperty] private double _depthDofStrength = 0.30;
    [ObservableProperty] private double _focusDepth = 0.50;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsPortraitActive))] private bool _enableFaceRestore;
    [ObservableProperty] private double _faceRestoreStrength = 0.65;

    // Finishing (Grain & Vignette)
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsFinishingActive))] private bool _enableFilmGrain;
    [ObservableProperty] private double _filmGrainStrength = 0.08;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsFinishingActive))] private bool _enableVignette;
    [ObservableProperty] private double _vignetteStrength = 0.15;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(NeuralAlphaStatusBadge))]
    private int _tileSize = 1024;

    // Advanced Neural RGBA & Supersampling Options (IllustrationJaNai V3 / Sprite HD)
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsNeuralAlphaActive))]
    [NotifyPropertyChangedFor(nameof(NeuralAlphaStatusBadge))]
    private string _alphaUpscaleModelName = string.Empty;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(NeuralAlphaStatusBadge))]
    private string _precisionOverride = string.Empty;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsNeuralAlphaActive))]
    [NotifyPropertyChangedFor(nameof(NeuralAlphaStatusBadge))]
    private bool _rgbaPreBleedTransparent;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(NeuralAlphaStatusBadge))]
    private int _cropOpaqueBboxAlignPx;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(NeuralAlphaStatusBadge))]
    private string _downscaleFrom4xFilter = "area";

    [ObservableProperty] private double _cudaEmptyCacheGb = 4.5;

    public bool IsNeuralAlphaActive => RgbaPreBleedTransparent || !string.IsNullOrWhiteSpace(AlphaUpscaleModelName);

    public string NeuralAlphaStatusBadge
    {
        get
        {
            var parts = new List<string>();
            if (!string.IsNullOrWhiteSpace(PrecisionOverride))
                parts.Add(PrecisionOverride.ToUpperInvariant());
            if (!string.IsNullOrWhiteSpace(AlphaUpscaleModelName))
                parts.Add(AlphaUpscaleModelName.Contains("fdat-m", StringComparison.OrdinalIgnoreCase) ? "Alfa FDAT-M" : $"Alfa {AlphaUpscaleModelName}");
            if (CropOpaqueBboxAlignPx > 0)
                parts.Add($"BBox {CropOpaqueBboxAlignPx}px");
            if (string.Equals(DownscaleFrom4xFilter, "lanczos", StringComparison.OrdinalIgnoreCase))
                parts.Add("4X→2X Lanczos");
            parts.Add(TileSize <= 0 ? "Tile Auto" : $"Tile {TileSize}");
            return string.Join(" • ", parts);
        }
    }

    // Image Export Options
    [ObservableProperty] private ImageExportFormat _selectedExportFormat = ImageExportFormat.Auto;
    [ObservableProperty] private ExportFormatOption? _selectedExportFormatOption;
    [ObservableProperty] private int _exportQuality = 95;
    [ObservableProperty] private bool _preserveMetadata = true;
    [ObservableProperty] private bool _preserveAlpha = true;

    // Video Specific Options
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsVideoEnhancementsActive))] private bool _interpolateFps;
    [ObservableProperty] private double _targetFps = 60.0;
    [ObservableProperty] private FpsOption? _selectedFpsOption;
    [ObservableProperty] private string _selectedCodec = "hevc_nvenc";
    [ObservableProperty] private CodecOption? _selectedCodecOption;
    [ObservableProperty] private int _crf = 17;
    [ObservableProperty] private bool _preserveAudio = true;
    [ObservableProperty] private bool _enableSceneCutDetection = true;
    [ObservableProperty][NotifyPropertyChangedFor(nameof(IsVideoEnhancementsActive))] private bool _enableTemporalSmoothing = true;

    // Section Active Indicators (shown as subtle glowing dots on collapsed Expanders)
    public bool IsDetailActive =>
        (EnableDenoise && DenoiseStrength > 0.001) ||
        (EnableSharpen && SharpenStrength > 0.001) ||
        (EnableClarity && ClarityStrength > 0.001);

    public bool IsColorActive =>
        (EnableColor && ColorStrength > 0.001) ||
        (EnableTonemap && TonemapStrength > 0.001) ||
        EnableWhiteBalance ||
        Math.Abs(Gamma - 1.0) > 0.001 ||
        Math.Abs(Saturation - 1.0) > 0.001 ||
        Math.Abs(Contrast - 1.0) > 0.001 ||
        Math.Abs(Vibrance) > 0.001;

    public bool IsPortraitActive => EnableFaceRestore || EnableDepthDof || EnableSubjectFocus;
    public bool IsFinishingActive => EnableFilmGrain || EnableVignette;
    public bool IsVideoEnhancementsActive => InterpolateFps || EnableTemporalSmoothing;

    // Undo / Redo State
    [ObservableProperty] private bool _canUndo;
    [ObservableProperty] private bool _canRedo;

    public ObservableCollection<CategoryOption> AvailableCategories { get; } = new();
    public ObservableCollection<FpsOption> AvailableFpsOptions { get; } = new();
    public ObservableCollection<CodecOption> AvailableCodecs { get; } = new();
    public ObservableCollection<ExportFormatOption> AvailableExportFormats { get; } = new();

    public event Action? ParametersChanged;
    public event Action? DepthEnableActivated;
    public event Action? SubjectEnableActivated;

    public InspectorViewModel(SettingsService? settingsService = null, ModelManagerService? modelManager = null)
    {
        _modelManager = modelManager;
        _suppressNotifications = true;
        try
        {
            foreach (ProcessingCategory cat in Enum.GetValues<ProcessingCategory>())
                AvailableCategories.Add(new CategoryOption(cat, cat.ToDisplayLabel()));
            SelectedCategoryOption = AvailableCategories.FirstOrDefault(c => c.Value == SelectedCategory);

            AvailableFpsOptions.Add(new FpsOption(30.0, "30 FPS"));
            AvailableFpsOptions.Add(new FpsOption(60.0, "60 FPS (Ultra Suave)"));
            AvailableFpsOptions.Add(new FpsOption(120.0, "120 FPS (Alta Taxa)"));
            SelectedFpsOption = AvailableFpsOptions[1];

            AvailableExportFormats.Add(new ExportFormatOption(ImageExportFormat.Auto, "Automático (Mesmo formato)"));
            AvailableExportFormats.Add(new ExportFormatOption(ImageExportFormat.Png, "PNG (8-bit sem perdas)"));
            AvailableExportFormats.Add(new ExportFormatOption(ImageExportFormat.Png16, "PNG 16-bit (Alta Fidelidade)"));
            AvailableExportFormats.Add(new ExportFormatOption(ImageExportFormat.Jpeg, "JPEG (4:4:4 Alta Qualidade)"));
            AvailableExportFormats.Add(new ExportFormatOption(ImageExportFormat.WebP, "WebP (Moderno / Leve)"));
            AvailableExportFormats.Add(new ExportFormatOption(ImageExportFormat.Avif, "AVIF 10-bit (SVT-AV1)"));
            AvailableExportFormats.Add(new ExportFormatOption(ImageExportFormat.Tiff16, "TIFF 16-bit (Estúdio / Impressão)"));
            SelectedExportFormatOption = AvailableExportFormats[0];

            if (settingsService != null)
            {
                TileSize = settingsService.Current.DefaultTileSize;
                Crf = settingsService.Current.DefaultCrf;
                if (!string.IsNullOrWhiteSpace(settingsService.Current.DefaultVideoCodec) &&
                    !string.Equals(settingsService.Current.DefaultVideoCodec, "auto", StringComparison.OrdinalIgnoreCase))
                {
                    SelectedCodec = settingsService.Current.DefaultVideoCodec;
                }
            }

            UpdateAvailableModels();
            _undoStack.Reset(CaptureSnapshot());
            SyncUndoRedoFlags();
        }
        finally
        {
            _suppressNotifications = false;
        }
    }

    public void PopulateCodecsFromHardware(SystemHardwareInfo hw)
    {
        _suppressNotifications = true;
        try
        {
            AvailableCodecs.Clear();
            if (hw.HasNvenc)
            {
                AvailableCodecs.Add(new CodecOption("hevc_nvenc", FormatCodecLabel("hevc_nvenc")));
                if (hw.HasAv1Nvenc)
                    AvailableCodecs.Add(new CodecOption("av1_nvenc", FormatCodecLabel("av1_nvenc")));
                if (hw.HasHevc422Nvenc)
                    AvailableCodecs.Add(new CodecOption("hevc_nvenc_422", FormatCodecLabel("hevc_nvenc_422")));
                AvailableCodecs.Add(new CodecOption("h264_nvenc", FormatCodecLabel("h264_nvenc")));
            }
            AvailableCodecs.Add(new CodecOption("libx264", FormatCodecLabel("libx264")));
            AvailableCodecs.Add(new CodecOption("libx265", FormatCodecLabel("libx265")));
            AvailableCodecs.Add(new CodecOption("libsvtav1", FormatCodecLabel("libsvtav1")));
            AvailableCodecs.Add(new CodecOption("prores_ks", FormatCodecLabel("prores_ks")));

            SelectedCodecOption = AvailableCodecs.FirstOrDefault(c => c.Id == SelectedCodec)
                ?? AvailableCodecs.FirstOrDefault(c => c.Id == hw.RecommendedVideoCodec)
                ?? AvailableCodecs.FirstOrDefault();
            if (SelectedCodecOption != null) SelectedCodec = SelectedCodecOption.Id;
        }
        finally
        {
            _suppressNotifications = false;
        }
    }

    public void UpdateCodecsList(IReadOnlyList<string> codecIds, string preferredCodec)
    {
        _suppressNotifications = true;
        try
        {
            string prevId = SelectedCodec;
            AvailableCodecs.Clear();
            foreach (string id in codecIds)
                AvailableCodecs.Add(new CodecOption(id, FormatCodecLabel(id)));

            SelectedCodecOption = AvailableCodecs.FirstOrDefault(c => c.Id == prevId)
                ?? AvailableCodecs.FirstOrDefault(c => c.Id == preferredCodec)
                ?? AvailableCodecs.FirstOrDefault();
            if (SelectedCodecOption != null) SelectedCodec = SelectedCodecOption.Id;
        }
        finally
        {
            _suppressNotifications = false;
        }
    }

    public static string FormatCodecLabel(string id) => id switch
    {
        "hevc_nvenc" => "HEVC NVENC (10-bit GPU — Recomendado)",
        "av1_nvenc" => "AV1 NVENC (UHQ 10-bit GPU)",
        "hevc_nvenc_422" => "HEVC NVENC 4:2:2 (10-bit Pro Blackwell)",
        "h264_nvenc" => "H.264 NVENC (GPU Compatível)",
        "hevc_amf" => "HEVC AMD AMF (GPU)",
        "h264_amf" => "H.264 AMD AMF (GPU)",
        "libx264" => "H.264 (CPU libx264)",
        "libx265" => "HEVC / H.265 (CPU libx265)",
        "libsvtav1" => "AV1 (CPU SVT-AV1)",
        "prores_ks" => "Apple ProRes 422 HQ (10-bit .mov)",
        _ => id
    };

    public string BuildShortSummary(bool isVideo)
    {
        string scaleStr = EnableUpscale && SelectedCategory != ProcessingCategory.Original
            ? $"{SelectedCategory.GetScale()}X • {SelectedModel}"
            : "Original (Filtros)";
        if (isVideo)
        {
            string fpsPart = InterpolateFps ? $" • {TargetFps:0}fps" : "";
            return $"{scaleStr}{fpsPart} • {SelectedCodec}";
        }
        return scaleStr;
    }

    public ParameterSnapshot CaptureSnapshot() => new(
        SelectedCategory, SelectedModel, EnableUpscale,
        EnableDeHaze, DeHazeStrength,
        EnableDenoise, DenoiseStrength,
        EnableSharpen, SharpenStrength,
        EnableClarity, ClarityStrength,
        EnableColor, ColorStrength,
        EnableTonemap, TonemapStrength,
        EnableWhiteBalance, Temperature, Tint,
        Gamma, Saturation, Contrast, Vibrance,
        EnableSubjectFocus, SubjectFocusStrength, BackgroundBlurStrength, BackgroundDesat,
        EnableDepthDof, DepthDofStrength, FocusDepth,
        EnableFaceRestore, FaceRestoreStrength,
        EnableFilmGrain, FilmGrainStrength,
        EnableVignette, VignetteStrength,
        SelectedExportFormat, ExportQuality, PreserveMetadata, PreserveAlpha,
        InterpolateFps, TargetFps, SelectedCodec, Crf, PreserveAudio,
        EnableSceneCutDetection, EnableTemporalSmoothing,
        TileSize, AlphaUpscaleModelName, PrecisionOverride,
        RgbaPreBleedTransparent, CropOpaqueBboxAlignPx,
        DownscaleFrom4xFilter, CudaEmptyCacheGb);

    public void RestoreSnapshot(ParameterSnapshot snap, bool pushHistory = false)
    {
        _suppressNotifications = true;
        try
        {
            SelectedCategory = snap.Category;
            UpdateAvailableModels();
            SelectedModel = snap.SelectedModel;
            EnableUpscale = snap.EnableUpscale;
            EnableDeHaze = snap.EnableDeHaze;
            DeHazeStrength = snap.DeHazeStrength;
            EnableDenoise = snap.EnableDenoise;
            DenoiseStrength = snap.DenoiseStrength;
            EnableSharpen = snap.EnableSharpen;
            SharpenStrength = snap.SharpenStrength;
            EnableClarity = snap.EnableClarity;
            ClarityStrength = snap.ClarityStrength;
            EnableColor = snap.EnableColor;
            ColorStrength = snap.ColorStrength;
            EnableTonemap = snap.EnableTonemap;
            TonemapStrength = snap.TonemapStrength;
            EnableWhiteBalance = snap.EnableWhiteBalance;
            Temperature = snap.Temperature;
            Tint = snap.Tint;
            Gamma = snap.Gamma;
            Saturation = snap.Saturation;
            Contrast = snap.Contrast;
            Vibrance = snap.Vibrance;
            EnableSubjectFocus = snap.EnableSubjectFocus;
            SubjectFocusStrength = snap.SubjectFocusStrength;
            BackgroundBlurStrength = snap.BackgroundBlurStrength;
            BackgroundDesat = snap.BackgroundDesat;
            EnableDepthDof = snap.EnableDepthDof;
            DepthDofStrength = snap.DepthDofStrength;
            FocusDepth = snap.FocusDepth;
            EnableFaceRestore = snap.EnableFaceRestore;
            FaceRestoreStrength = snap.FaceRestoreStrength;
            EnableFilmGrain = snap.EnableFilmGrain;
            FilmGrainStrength = snap.FilmGrainStrength;
            EnableVignette = snap.EnableVignette;
            VignetteStrength = snap.VignetteStrength;
            SelectedExportFormat = snap.SelectedExportFormat;
            ExportQuality = snap.ExportQuality;
            PreserveMetadata = snap.PreserveMetadata;
            PreserveAlpha = snap.PreserveAlpha;
            InterpolateFps = snap.InterpolateFps;
            TargetFps = snap.TargetFps;
            SelectedCodec = snap.SelectedCodec;
            Crf = snap.Crf;
            PreserveAudio = snap.PreserveAudio;
            EnableSceneCutDetection = snap.EnableSceneCutDetection;
            EnableTemporalSmoothing = snap.EnableTemporalSmoothing;
            TileSize = snap.TileSize;
            AlphaUpscaleModelName = snap.AlphaUpscaleModelName;
            PrecisionOverride = snap.PrecisionOverride;
            RgbaPreBleedTransparent = snap.RgbaPreBleedTransparent;
            CropOpaqueBboxAlignPx = snap.CropOpaqueBboxAlignPx;
            DownscaleFrom4xFilter = snap.DownscaleFrom4xFilter;
            CudaEmptyCacheGb = snap.CudaEmptyCacheGb;
        }
        finally
        {
            _suppressNotifications = false;
        }

        if (pushHistory) RecordUndoCheckpoint();
        SyncUndoRedoFlags();
        ParametersChanged?.Invoke();
    }

    public void RecordUndoCheckpoint()
    {
        if (_suppressNotifications) return;
        _undoStack.Push(CaptureSnapshot());
        SyncUndoRedoFlags();
    }

    [RelayCommand]
    public void Undo()
    {
        if (!_undoStack.CanUndo) return;
        var prev = _undoStack.Undo();
        if (prev != null) RestoreSnapshot(prev, pushHistory: false);
    }

    [RelayCommand]
    public void Redo()
    {
        if (!_undoStack.CanRedo) return;
        var next = _undoStack.Redo();
        if (next != null) RestoreSnapshot(next, pushHistory: false);
    }

    // Per-section quick resets
    [RelayCommand]
    public void ResetUpscale()
    {
        ApplyBatch(() =>
        {
            SelectedCategory = ProcessingCategory.Upscale2xNatural;
            UpdateAvailableModels();
            EnableUpscale = true;
            TileSize = 1024;
            AlphaUpscaleModelName = string.Empty;
            PrecisionOverride = string.Empty;
            RgbaPreBleedTransparent = false;
            CropOpaqueBboxAlignPx = 0;
            DownscaleFrom4xFilter = "area";
            CudaEmptyCacheGb = 4.5;
        });
    }

    [RelayCommand]
    public void ResetDeHaze()
    {
        ApplyBatch(() =>
        {
            EnableDeHaze = false;
            DeHazeStrength = 0.45;
        });
    }

    [RelayCommand]
    public void ResetDetail()
    {
        ApplyBatch(() =>
        {
            EnableDenoise = true;
            DenoiseStrength = 0.08;
            EnableSharpen = true;
            SharpenStrength = 0.30;
            EnableClarity = false;
            ClarityStrength = 0.0;
        });
    }

    [RelayCommand]
    public void ResetColor()
    {
        ApplyBatch(() =>
        {
            EnableColor = true;
            ColorStrength = 0.22;
            EnableTonemap = true;
            TonemapStrength = 0.08;
            EnableWhiteBalance = false;
            Temperature = 0.0;
            Tint = 0.0;
            Contrast = 1.08;
            Saturation = 1.04;
            Vibrance = 0.0;
            Gamma = 1.0;
        });
    }

    [RelayCommand]
    public void ResetPortrait()
    {
        ApplyBatch(() =>
        {
            EnableFaceRestore = false;
            FaceRestoreStrength = 0.65;
            EnableDepthDof = false;
            DepthDofStrength = 0.30;
            FocusDepth = 0.50;
            EnableSubjectFocus = false;
            SubjectFocusStrength = 0.50;
            BackgroundBlurStrength = 0.25;
            BackgroundDesat = 0.10;
        });
    }

    [RelayCommand]
    public void ResetFinishing()
    {
        ApplyBatch(() =>
        {
            EnableFilmGrain = false;
            FilmGrainStrength = 0.08;
            EnableVignette = false;
            VignetteStrength = 0.15;
        });
    }

    [RelayCommand]
    public void ResetVideo()
    {
        ApplyBatch(() =>
        {
            InterpolateFps = false;
            TargetFps = 60.0;
            Crf = 17;
            PreserveAudio = true;
            EnableSceneCutDetection = true;
            EnableTemporalSmoothing = true;
        });
    }

    [RelayCommand]
    public void ResetAll()
    {
        ApplyBatch(() =>
        {
            SelectedCategory = ProcessingCategory.Upscale2xNatural;
            UpdateAvailableModels();
            EnableUpscale = true;
            EnableDeHaze = false; DeHazeStrength = 0.45;
            EnableDenoise = true; DenoiseStrength = 0.08;
            EnableSharpen = true; SharpenStrength = 0.30;
            EnableClarity = false; ClarityStrength = 0.0;
            EnableColor = true; ColorStrength = 0.22;
            EnableTonemap = true; TonemapStrength = 0.08;
            EnableWhiteBalance = false; Temperature = 0.0; Tint = 0.0;
            Gamma = 1.0; Saturation = 1.04; Contrast = 1.08; Vibrance = 0.0;
            EnableFaceRestore = false; FaceRestoreStrength = 0.65;
            EnableDepthDof = false; DepthDofStrength = 0.30; FocusDepth = 0.50;
            EnableSubjectFocus = false; SubjectFocusStrength = 0.50; BackgroundBlurStrength = 0.25; BackgroundDesat = 0.10;
            EnableFilmGrain = false; FilmGrainStrength = 0.08;
            EnableVignette = false; VignetteStrength = 0.15;
            InterpolateFps = false; TargetFps = 60.0; Crf = 17; PreserveAudio = true;
            EnableSceneCutDetection = true; EnableTemporalSmoothing = true;
            TileSize = 1024;
            AlphaUpscaleModelName = string.Empty;
            PrecisionOverride = string.Empty;
            RgbaPreBleedTransparent = false;
            CropOpaqueBboxAlignPx = 0;
            DownscaleFrom4xFilter = "area";
            CudaEmptyCacheGb = 4.5;
        });
    }

    public void ApplyImagePreset(ImagePreset p)
    {
        ApplyBatch(() =>
        {
            SelectedCategory = p.Category;
            UpdateAvailableModels();
            SelectedModel = p.UpscaleModelName;
            EnableUpscale = p.EnableUpscale;
            EnableDeHaze = p.EnableDeHaze; DeHazeStrength = p.DeHazeStrength;
            EnableDenoise = p.EnableDenoise; DenoiseStrength = p.DenoiseStrength;
            EnableSharpen = p.EnableSharpen; SharpenStrength = p.SharpenStrength;
            EnableClarity = p.EnableClarity; ClarityStrength = p.ClarityStrength;
            EnableColor = p.EnableColor; ColorStrength = p.ColorStrength;
            EnableTonemap = p.EnableTonemap; TonemapStrength = p.TonemapStrength;
            EnableWhiteBalance = p.EnableWhiteBalance; Temperature = p.Temperature; Tint = p.Tint;
            Gamma = p.Gamma; Saturation = p.Saturation; Contrast = p.Contrast; Vibrance = p.Vibrance;
            EnableDepthDof = p.EnableDepthDof; DepthDofStrength = p.DepthDofStrength;
            EnableSubjectFocus = p.EnableSubjectFocus; SubjectFocusStrength = p.SubjectFocusStrength;
            BackgroundBlurStrength = p.BackgroundBlurStrength; BackgroundDesat = p.BackgroundDesat;
            EnableFaceRestore = p.EnableFaceRestore; FaceRestoreStrength = p.FaceRestoreStrength;
            EnableVignette = p.EnableVignette; VignetteStrength = p.VignetteStrength;
            TileSize = p.TileSize;
            AlphaUpscaleModelName = p.AlphaUpscaleModelName ?? string.Empty;
            PrecisionOverride = p.PrecisionOverride ?? string.Empty;
            RgbaPreBleedTransparent = p.RgbaPreBleedTransparent;
            CropOpaqueBboxAlignPx = p.CropOpaqueBboxAlignPx;
            DownscaleFrom4xFilter = string.IsNullOrWhiteSpace(p.DownscaleFrom4xFilter) ? "area" : p.DownscaleFrom4xFilter;
            CudaEmptyCacheGb = p.CudaEmptyCacheGb;
        });
    }

    public void ApplyVideoPreset(VideoPreset p)
    {
        ApplyBatch(() =>
        {
            SelectedCategory = p.Category;
            UpdateAvailableModels();
            SelectedModel = p.UpscaleModelName;
            EnableUpscale = p.EnableUpscale;
            EnableDeHaze = p.EnableDeHaze; DeHazeStrength = p.DeHazeStrength;
            EnableDenoise = p.EnableDenoise; DenoiseStrength = p.DenoiseStrength;
            EnableSharpen = p.EnableSharpen; SharpenStrength = p.SharpenStrength;
            EnableColor = p.EnableColor; ColorStrength = p.ColorStrength;
            EnableTonemap = p.EnableTonemap; TonemapStrength = p.TonemapStrength;
            Gamma = p.Gamma; Saturation = p.Saturation; Contrast = p.Contrast;
            InterpolateFps = p.InterpolateFps; TargetFps = p.TargetFps;
        });
    }

    public void ApplyUserPreset(UserPresetEntry entry)
    {
        if (entry.IsVideo && entry.VideoSettings != null)
        {
            var v = entry.VideoSettings;
            ApplyBatch(() =>
            {
                SelectedCategory = v.Category;
                UpdateAvailableModels();
                SelectedModel = v.UpscaleModelName;
                EnableUpscale = v.EnableUpscale;
                EnableDeHaze = v.EnableDeHaze; DeHazeStrength = v.DeHazeStrength;
                EnableDenoise = v.EnableDenoise; DenoiseStrength = v.DenoiseStrength;
                EnableSharpen = v.EnableSharpen; SharpenStrength = v.SharpenStrength;
                EnableClarity = v.EnableClarity; ClarityStrength = v.ClarityStrength;
                EnableColor = v.EnableColor; ColorStrength = v.ColorStrength;
                EnableTonemap = v.EnableTonemap; TonemapStrength = v.TonemapStrength;
                EnableWhiteBalance = v.EnableWhiteBalance; Temperature = v.Temperature; Tint = v.Tint;
                Gamma = v.Gamma; Saturation = v.Saturation; Contrast = v.Contrast; Vibrance = v.Vibrance;
                EnableFaceRestore = v.EnableFaceRestore; FaceRestoreStrength = v.FaceRestoreStrength;
                EnableFilmGrain = v.EnableFilmGrain; FilmGrainStrength = v.FilmGrainStrength;
                EnableVignette = v.EnableVignette; VignetteStrength = v.VignetteStrength;
                InterpolateFps = v.InterpolateFps; TargetFps = v.TargetFps;
                SelectedCodec = v.VideoCodec; Crf = v.Crf; PreserveAudio = v.PreserveAudio;
                EnableSceneCutDetection = v.EnableSceneCutDetection; EnableTemporalSmoothing = v.EnableTemporalSmoothing;
            });
        }
        else if (entry.ImageSettings != null)
        {
            var i = entry.ImageSettings;
            ApplyBatch(() =>
            {
                SelectedCategory = i.Category;
                UpdateAvailableModels();
                SelectedModel = i.UpscaleModelName;
                EnableUpscale = i.EnableUpscale;
                EnableDeHaze = i.EnableDeHaze; DeHazeStrength = i.DeHazeStrength;
                EnableDenoise = i.EnableDenoise; DenoiseStrength = i.DenoiseStrength;
                EnableSharpen = i.EnableSharpen; SharpenStrength = i.SharpenStrength;
                EnableClarity = i.EnableClarity; ClarityStrength = i.ClarityStrength;
                EnableColor = i.EnableColor; ColorStrength = i.ColorStrength;
                EnableTonemap = i.EnableTonemap; TonemapStrength = i.TonemapStrength;
                EnableWhiteBalance = i.EnableWhiteBalance; Temperature = i.Temperature; Tint = i.Tint;
                Gamma = i.Gamma; Saturation = i.Saturation; Contrast = i.Contrast; Vibrance = i.Vibrance;
                EnableSubjectFocus = i.EnableSubjectFocus; SubjectFocusStrength = i.SubjectFocusStrength;
                BackgroundBlurStrength = i.BackgroundBlurStrength; BackgroundDesat = i.BackgroundDesat;
                EnableDepthDof = i.EnableDepthDof; DepthDofStrength = i.DepthDofStrength; FocusDepth = i.FocusDepth;
                EnableFaceRestore = i.EnableFaceRestore; FaceRestoreStrength = i.FaceRestoreStrength;
                EnableFilmGrain = i.EnableFilmGrain; FilmGrainStrength = i.FilmGrainStrength;
                EnableVignette = i.EnableVignette; VignetteStrength = i.VignetteStrength;
                SelectedExportFormat = i.ExportFormat; ExportQuality = i.ExportQuality;
                PreserveMetadata = i.PreserveMetadata; PreserveAlpha = i.PreserveAlpha;
                TileSize = i.TileSize;
                AlphaUpscaleModelName = i.AlphaUpscaleModelName ?? string.Empty;
                PrecisionOverride = i.PrecisionOverride ?? string.Empty;
                RgbaPreBleedTransparent = i.RgbaPreBleedTransparent;
                CropOpaqueBboxAlignPx = i.CropOpaqueBboxAlignPx;
                DownscaleFrom4xFilter = string.IsNullOrWhiteSpace(i.DownscaleFrom4xFilter) ? "area" : i.DownscaleFrom4xFilter;
                CudaEmptyCacheGb = i.CudaEmptyCacheGb;
            });
        }
    }

    public ImageProcessingOptions BuildImageOptions(string input, string output) => new()
    {
        InputPath = input,
        OutputPath = output,
        Category = SelectedCategory,
        UpscaleModelName = SelectedModel,
        ExportFormat = SelectedExportFormat,
        ExportQuality = ExportQuality,
        PreserveMetadata = PreserveMetadata,
        PreserveAlpha = PreserveAlpha,
        EnableUpscale = EnableUpscale,
        EnableDeHaze = EnableDeHaze,
        DeHazeStrength = DeHazeStrength,
        EnableDenoise = EnableDenoise,
        DenoiseStrength = DenoiseStrength,
        EnableSharpen = EnableSharpen,
        SharpenStrength = SharpenStrength,
        EnableClarity = EnableClarity,
        ClarityStrength = ClarityStrength,
        EnableColor = EnableColor,
        ColorStrength = ColorStrength,
        EnableTonemap = EnableTonemap,
        TonemapStrength = TonemapStrength,
        EnableWhiteBalance = EnableWhiteBalance,
        Temperature = Temperature,
        Tint = Tint,
        Gamma = Gamma,
        Saturation = Saturation,
        Contrast = Contrast,
        Vibrance = Vibrance,
        EnableSubjectFocus = EnableSubjectFocus,
        SubjectFocusStrength = SubjectFocusStrength,
        BackgroundBlurStrength = BackgroundBlurStrength,
        BackgroundDesat = BackgroundDesat,
        EnableDepthDof = EnableDepthDof,
        DepthDofStrength = DepthDofStrength,
        FocusDepth = FocusDepth,
        EnableFaceRestore = EnableFaceRestore,
        FaceRestoreStrength = FaceRestoreStrength,
        EnableFilmGrain = EnableFilmGrain,
        FilmGrainStrength = FilmGrainStrength,
        EnableVignette = EnableVignette,
        VignetteStrength = VignetteStrength,
        TileSize = TileSize,
        AlphaUpscaleModelName = string.IsNullOrWhiteSpace(AlphaUpscaleModelName) ? null : AlphaUpscaleModelName,
        PrecisionOverride = string.IsNullOrWhiteSpace(PrecisionOverride) ? null : PrecisionOverride,
        RgbaPreBleedTransparent = RgbaPreBleedTransparent,
        CropOpaqueBboxAlignPx = CropOpaqueBboxAlignPx,
        DownscaleFrom4xFilter = string.IsNullOrWhiteSpace(DownscaleFrom4xFilter) ? "area" : DownscaleFrom4xFilter,
        CudaEmptyCacheGb = CudaEmptyCacheGb
    };

    public VideoProcessingOptions BuildVideoOptions(string input, string output, double? trimStart = null, double? trimEnd = null) => new()
    {
        InputPath = input,
        OutputPath = output,
        Category = SelectedCategory,
        UpscaleModelName = SelectedModel,
        EnableUpscale = EnableUpscale,
        EnableDeHaze = EnableDeHaze,
        DeHazeStrength = DeHazeStrength,
        EnableDenoise = EnableDenoise,
        DenoiseStrength = DenoiseStrength,
        EnableSharpen = EnableSharpen,
        SharpenStrength = SharpenStrength,
        EnableClarity = EnableClarity,
        ClarityStrength = ClarityStrength,
        EnableColor = EnableColor,
        ColorStrength = ColorStrength,
        EnableTonemap = EnableTonemap,
        TonemapStrength = TonemapStrength,
        EnableWhiteBalance = EnableWhiteBalance,
        Temperature = Temperature,
        Tint = Tint,
        Gamma = Gamma,
        Saturation = Saturation,
        Contrast = Contrast,
        Vibrance = Vibrance,
        EnableFaceRestore = EnableFaceRestore,
        FaceRestoreStrength = FaceRestoreStrength,
        EnableFilmGrain = EnableFilmGrain,
        FilmGrainStrength = FilmGrainStrength,
        EnableVignette = EnableVignette,
        VignetteStrength = VignetteStrength,
        EnableSceneCutDetection = EnableSceneCutDetection,
        EnableTemporalSmoothing = EnableTemporalSmoothing,
        StartTimeSeconds = trimStart,
        EndTimeSeconds = trimEnd,
        InterpolateFps = InterpolateFps,
        TargetFps = TargetFps,
        VideoCodec = SelectedCodec,
        Crf = Crf,
        PreserveAudio = PreserveAudio,
        TileSize = TileSize
    };

    private void ApplyBatch(Action mutations)
    {
        _suppressNotifications = true;
        try
        {
            mutations();
        }
        finally
        {
            _suppressNotifications = false;
        }

        RecordUndoCheckpoint();
        ParametersChanged?.Invoke();
    }

    private void SyncUndoRedoFlags()
    {
        CanUndo = _undoStack.CanUndo;
        CanRedo = _undoStack.CanRedo;
    }

    public void RefreshModelInstallStates()
    {
        bool prev = _suppressNotifications;
        _suppressNotifications = true;
        try
        {
            UpdateAvailableModels();
        }
        finally
        {
            _suppressNotifications = prev;
        }
    }

    private void UpdateAvailableModels()
    {
        var entries = ModelCatalog.GetModelsForCategory(SelectedCategory).ToList();
        var ids = entries.Select(m => m.Id).ToList();

        AvailableModels.Clear();
        AvailableModelOptions.Clear();
        foreach (var entry in entries)
        {
            AvailableModels.Add(entry.Id);
            bool installed = _modelManager != null && _modelManager.GetStatus(entry.Id) == ModelInstallStatus.Installed;
            AvailableModelOptions.Add(new ModelOption(entry.Id, entry.DisplayName, entry.Architecture, entry.NativeScale, installed));
        }

        if (ids.Count > 0 && !ids.Contains(SelectedModel))
        {
            string defModel = ModelCatalog.GetDefaultModelForCategory(SelectedCategory);
            SelectedModel = ids.Contains(defModel) ? defModel : ids[0];
        }

        SelectedModelOption = AvailableModelOptions.FirstOrDefault(m => string.Equals(m.Id, SelectedModel, StringComparison.OrdinalIgnoreCase))
            ?? AvailableModelOptions.FirstOrDefault();
    }

    private void NotifyChanged()
    {
        if (_suppressNotifications) return;
        ParametersChanged?.Invoke();
    }

    // 2-way option sync hooks
    partial void OnSelectedCategoryOptionChanged(CategoryOption? value)
    {
        if (value != null && SelectedCategory != value.Value)
            SelectedCategory = value.Value;
    }

    partial void OnSelectedCategoryChanged(ProcessingCategory value)
    {
        var match = AvailableCategories.FirstOrDefault(c => c.Value == value);
        if (match != null && SelectedCategoryOption != match)
            SelectedCategoryOption = match;
        UpdateAvailableModels();
        NotifyChanged();
    }

    partial void OnSelectedFpsOptionChanged(FpsOption? value)
    {
        if (value != null && Math.Abs(TargetFps - value.Value) > 0.01)
            TargetFps = value.Value;
    }

    partial void OnTargetFpsChanged(double value)
    {
        var match = AvailableFpsOptions.FirstOrDefault(f => Math.Abs(f.Value - value) < 0.01);
        if (match != null && SelectedFpsOption != match)
            SelectedFpsOption = match;
        NotifyChanged();
    }

    partial void OnSelectedCodecOptionChanged(CodecOption? value)
    {
        if (value != null && SelectedCodec != value.Id)
            SelectedCodec = value.Id;
    }

    partial void OnSelectedCodecChanged(string value)
    {
        var match = AvailableCodecs.FirstOrDefault(c => string.Equals(c.Id, value, StringComparison.OrdinalIgnoreCase));
        if (match != null && SelectedCodecOption != match)
            SelectedCodecOption = match;
        NotifyChanged();
    }

    partial void OnSelectedExportFormatOptionChanged(ExportFormatOption? value)
    {
        if (value != null && SelectedExportFormat != value.Value)
            SelectedExportFormat = value.Value;
    }

    partial void OnSelectedExportFormatChanged(ImageExportFormat value)
    {
        var match = AvailableExportFormats.FirstOrDefault(f => f.Value == value);
        if (match != null && SelectedExportFormatOption != match)
            SelectedExportFormatOption = match;
        NotifyChanged();
    }

    // Live parameter change notifications
    partial void OnEnableUpscaleChanged(bool value) => NotifyChanged();

    partial void OnSelectedModelOptionChanged(ModelOption? value)
    {
        if (value != null && !string.Equals(SelectedModel, value.Id, StringComparison.OrdinalIgnoreCase))
            SelectedModel = value.Id;
    }

    partial void OnSelectedModelChanged(string value)
    {
        var match = AvailableModelOptions.FirstOrDefault(m => string.Equals(m.Id, value, StringComparison.OrdinalIgnoreCase));
        if (match != null && SelectedModelOption != match)
            SelectedModelOption = match;
        NotifyChanged();
    }

    partial void OnEnableDeHazeChanged(bool value) => NotifyChanged();
    partial void OnDeHazeStrengthChanged(double value) => NotifyChanged();
    partial void OnEnableDenoiseChanged(bool value) => NotifyChanged();

    partial void OnDenoiseStrengthChanged(double value)
    {
        if (!_suppressNotifications)
        {
            bool shouldEnable = value > 0.001;
            if (EnableDenoise != shouldEnable) EnableDenoise = shouldEnable;
        }
        NotifyChanged();
    }

    partial void OnEnableSharpenChanged(bool value) => NotifyChanged();

    partial void OnSharpenStrengthChanged(double value)
    {
        if (!_suppressNotifications)
        {
            bool shouldEnable = value > 0.001;
            if (EnableSharpen != shouldEnable) EnableSharpen = shouldEnable;
        }
        NotifyChanged();
    }

    partial void OnEnableClarityChanged(bool value) => NotifyChanged();
    partial void OnClarityStrengthChanged(double value) => NotifyChanged();
    partial void OnEnableColorChanged(bool value) => NotifyChanged();

    partial void OnColorStrengthChanged(double value)
    {
        if (!_suppressNotifications)
        {
            bool shouldEnable = value > 0.001;
            if (EnableColor != shouldEnable) EnableColor = shouldEnable;
        }
        NotifyChanged();
    }

    partial void OnEnableTonemapChanged(bool value) => NotifyChanged();

    partial void OnTonemapStrengthChanged(double value)
    {
        if (!_suppressNotifications)
        {
            bool shouldEnable = value > 0.001;
            if (EnableTonemap != shouldEnable) EnableTonemap = shouldEnable;
        }
        NotifyChanged();
    }
    partial void OnEnableWhiteBalanceChanged(bool value) => NotifyChanged();
    partial void OnTemperatureChanged(double value) => NotifyChanged();
    partial void OnTintChanged(double value) => NotifyChanged();
    partial void OnGammaChanged(double value) => NotifyChanged();
    partial void OnSaturationChanged(double value) => NotifyChanged();
    partial void OnContrastChanged(double value) => NotifyChanged();
    partial void OnVibranceChanged(double value) => NotifyChanged();
    partial void OnDepthDofStrengthChanged(double value) => NotifyChanged();
    partial void OnFocusDepthChanged(double value) => NotifyChanged();
    partial void OnSubjectFocusStrengthChanged(double value) => NotifyChanged();
    partial void OnBackgroundBlurStrengthChanged(double value) => NotifyChanged();
    partial void OnBackgroundDesatChanged(double value) => NotifyChanged();
    partial void OnEnableFaceRestoreChanged(bool value) => NotifyChanged();
    partial void OnFaceRestoreStrengthChanged(double value) => NotifyChanged();
    partial void OnEnableFilmGrainChanged(bool value) => NotifyChanged();
    partial void OnFilmGrainStrengthChanged(double value) => NotifyChanged();
    partial void OnEnableVignetteChanged(bool value) => NotifyChanged();
    partial void OnVignetteStrengthChanged(double value) => NotifyChanged();
    partial void OnInterpolateFpsChanged(bool value) => NotifyChanged();
    partial void OnCrfChanged(int value) => NotifyChanged();
    partial void OnPreserveAudioChanged(bool value) => NotifyChanged();
    partial void OnEnableSceneCutDetectionChanged(bool value) => NotifyChanged();
    partial void OnEnableTemporalSmoothingChanged(bool value) => NotifyChanged();

    partial void OnEnableDepthDofChanged(bool value)
    {
        if (value && !_suppressNotifications) DepthEnableActivated?.Invoke();
        NotifyChanged();
    }

    partial void OnEnableSubjectFocusChanged(bool value)
    {
        if (value && !_suppressNotifications) SubjectEnableActivated?.Invoke();
        NotifyChanged();
    }

    partial void OnRgbaPreBleedTransparentChanged(bool value)
    {
        if (!_suppressNotifications)
        {
            bool prev = _suppressNotifications;
            _suppressNotifications = true;
            try
            {
                if (value)
                {
                    if (string.IsNullOrWhiteSpace(AlphaUpscaleModelName))
                        AlphaUpscaleModelName = "4x-illustrationjanai-v3-fdat-m";
                    if (CropOpaqueBboxAlignPx <= 0)
                        CropOpaqueBboxAlignPx = 64;
                    if (string.Equals(DownscaleFrom4xFilter, "area", StringComparison.OrdinalIgnoreCase))
                        DownscaleFrom4xFilter = "lanczos";
                }
                else
                {
                    AlphaUpscaleModelName = string.Empty;
                    CropOpaqueBboxAlignPx = 0;
                }
            }
            finally
            {
                _suppressNotifications = prev;
            }
        }
        NotifyChanged();
    }
}
