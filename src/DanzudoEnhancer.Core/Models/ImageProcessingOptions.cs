namespace DanzudoEnhancer.Core.Models;

public enum ImageExportFormat
{
    Auto,
    Png,
    Png16,
    Jpeg,
    WebP,
    Avif,
    Tiff16
}

public class ImageProcessingOptions
{
    public string InputPath { get; set; } = string.Empty;
    public string OutputPath { get; set; } = string.Empty;
    public ProcessingCategory Category { get; set; } = ProcessingCategory.Upscale2xNatural;
    public string UpscaleModelName { get; set; } = "4x-ultrasharp-v2";
    public bool ForceOutputPng { get; set; } = false;

    // Export & Metadata
    public ImageExportFormat ExportFormat { get; set; } = ImageExportFormat.Auto;
    public int ExportQuality { get; set; } = 95;
    public bool PreserveMetadata { get; set; } = true;
    public bool PreserveAlpha { get; set; } = true;
    public int TargetLongEdge { get; set; } = 0;

    // Filters
    public bool EnableUpscale { get; set; } = true;
    public bool EnableDenoise { get; set; } = true;
    public double DenoiseStrength { get; set; } = 0.08;
    public bool EnableSharpen { get; set; } = true;
    public double SharpenStrength { get; set; } = 0.30;
    public bool EnableDeHaze { get; set; } = false;
    public double DeHazeStrength { get; set; } = 0.40;
    public bool EnableColor { get; set; } = true;
    public double ColorStrength { get; set; } = 0.22;
    public bool EnableTonemap { get; set; } = true;
    public double TonemapStrength { get; set; } = 0.08;
    public bool EnableWhiteBalance { get; set; } = false;
    public double Temperature { get; set; } = 0.0;
    public double Tint { get; set; } = 0.0;
    public double Gamma { get; set; } = 1.0;
    public double Saturation { get; set; } = 1.04;
    public double Contrast { get; set; } = 1.08;
    public double Vibrance { get; set; } = 0.0;
    public bool EnableClarity { get; set; } = false;
    public double ClarityStrength { get; set; } = 0.0;

    // Advanced features
    public bool EnableSubjectFocus { get; set; } = false;
    public double SubjectFocusStrength { get; set; } = 0.50;
    public double BackgroundBlurStrength { get; set; } = 0.25;
    public double BackgroundDesat { get; set; } = 0.10;

    public bool EnableDepthDof { get; set; } = false;
    public double DepthDofStrength { get; set; } = 0.30;
    public double FocusDepth { get; set; } = 0.50;

    public bool EnableFaceRestore { get; set; } = false;
    public double FaceRestoreStrength { get; set; } = 0.65;

    public bool EnableFilmGrain { get; set; } = false;
    public double FilmGrainStrength { get; set; } = 0.08;

    public bool EnableVignette { get; set; } = false;
    public double VignetteStrength { get; set; } = 0.15;

    public bool EnableWhiteCleanup { get; set; } = false;
    public double WhiteCleanupStrength { get; set; } = 0.50;

    public string AutoCropMode { get; set; } = "off";
    public int TileSize { get; set; } = 1024;
    public int TileOverlap { get; set; } = 32;

    // Advanced Neural RGBA & Supersampling Options (IllustrationJaNai V3 / Sprite HD parity)
    public string? AlphaUpscaleModelName { get; set; } = null;
    public string? PrecisionOverride { get; set; } = null;
    public bool RgbaPreBleedTransparent { get; set; } = false;
    public int CropOpaqueBboxAlignPx { get; set; } = 0;
    public string DownscaleFrom4xFilter { get; set; } = "area";
    public double CudaEmptyCacheGb { get; set; } = 4.5;

    // Fast preview ROI parameters (null for full image)
    public (int X, int Y, int Width, int Height)? RegionOfInterest { get; set; }
}
