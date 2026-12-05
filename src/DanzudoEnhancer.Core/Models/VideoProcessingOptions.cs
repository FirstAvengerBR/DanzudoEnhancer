namespace DanzudoEnhancer.Core.Models;

public class VideoProcessingOptions
{
    public string InputPath { get; set; } = string.Empty;
    public string OutputPath { get; set; } = string.Empty;
    public ProcessingCategory Category { get; set; } = ProcessingCategory.Upscale2xNatural;
    public string UpscaleModelName { get; set; } = "4x-clearreality-span";
    public string Mode { get; set; } = "full";

    // Filters
    public bool EnableUpscale { get; set; } = true;
    public bool EnableDenoise { get; set; } = true;
    public double DenoiseStrength { get; set; } = 0.10;
    public bool EnableSharpen { get; set; } = true;
    public double SharpenStrength { get; set; } = 0.28;
    public bool EnableClarity { get; set; } = false;
    public double ClarityStrength { get; set; } = 0.0;
    public bool EnableDeHaze { get; set; } = false;
    public double DeHazeStrength { get; set; } = 0.35;
    public bool EnableColor { get; set; } = true;
    public double ColorStrength { get; set; } = 0.20;
    public bool EnableTonemap { get; set; } = true;
    public double TonemapStrength { get; set; } = 0.08;
    public bool EnableWhiteBalance { get; set; } = false;
    public double Temperature { get; set; } = 0.0;
    public double Tint { get; set; } = 0.0;
    public double Gamma { get; set; } = 1.0;
    public double Saturation { get; set; } = 1.04;
    public double Contrast { get; set; } = 1.08;
    public double Vibrance { get; set; } = 0.0;
    public bool EnableFaceRestore { get; set; } = false;
    public double FaceRestoreStrength { get; set; } = 0.65;
    public bool EnableFilmGrain { get; set; } = false;
    public double FilmGrainStrength { get; set; } = 0.08;
    public bool EnableVignette { get; set; } = false;
    public double VignetteStrength { get; set; } = 0.15;

    // Temporal Consistency & Scene Cut Guard
    public bool EnableTemporalSmoothing { get; set; } = true;
    public bool EnableSceneCutDetection { get; set; } = true;
    public double SceneCutThreshold { get; set; } = 0.32;

    // Trim In / Out (null = full video)
    public double? StartTimeSeconds { get; set; }
    public double? EndTimeSeconds { get; set; }

    // Interpolation
    public bool InterpolateFps { get; set; } = false;
    public double TargetFps { get; set; } = 60.0;
    public string InterpolatorMethod { get; set; } = "rife_cuda";

    // Encoding & Tiling
    public string VideoCodec { get; set; } = "hevc_nvenc";
    public int Crf { get; set; } = 17;
    public string Preset { get; set; } = "medium";
    public bool PreserveAudio { get; set; } = true;
    public int TileSize { get; set; } = 1024;
    public int TileOverlap { get; set; } = 32;

    public VideoProcessingOptions Clone() => new()
    {
        InputPath = InputPath,
        OutputPath = OutputPath,
        Category = Category,
        UpscaleModelName = UpscaleModelName,
        Mode = Mode,
        EnableUpscale = EnableUpscale,
        EnableDenoise = EnableDenoise,
        DenoiseStrength = DenoiseStrength,
        EnableSharpen = EnableSharpen,
        SharpenStrength = SharpenStrength,
        EnableClarity = EnableClarity,
        ClarityStrength = ClarityStrength,
        EnableDeHaze = EnableDeHaze,
        DeHazeStrength = DeHazeStrength,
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
        EnableTemporalSmoothing = EnableTemporalSmoothing,
        EnableSceneCutDetection = EnableSceneCutDetection,
        SceneCutThreshold = SceneCutThreshold,
        StartTimeSeconds = StartTimeSeconds,
        EndTimeSeconds = EndTimeSeconds,
        InterpolateFps = InterpolateFps,
        TargetFps = TargetFps,
        InterpolatorMethod = InterpolatorMethod,
        VideoCodec = VideoCodec,
        Crf = Crf,
        Preset = Preset,
        PreserveAudio = PreserveAudio,
        TileSize = TileSize,
        TileOverlap = TileOverlap
    };
}
