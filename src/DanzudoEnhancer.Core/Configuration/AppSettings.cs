namespace DanzudoEnhancer.Core.Configuration;

public class AppSettings
{
    public string? AssetsRootDir { get; set; }
    public string DefaultOutputSubfolder { get; set; } = "output";
    public string? CustomOutputDirectory { get; set; }
    public string? TempScratchDirectory { get; set; }
    public string PreferredBackend { get; set; } = "Auto";
    public int GpuDeviceId { get; set; } = 0;
    public double MaxVramBudgetGb { get; set; } = 10.0;
    public string PrecisionMode { get; set; } = "Auto";
    public int DefaultTileSize { get; set; } = 1024;
    public string DefaultVideoCodec { get; set; } = "auto";
    public int DefaultCrf { get; set; } = 17;
    public string OutputNamingTemplate { get; set; } = "{name}_enhanced_{scale}";
    public bool AutoPauseQueueOnError { get; set; } = false;
    public bool OpenFolderOnComplete { get; set; } = false;
    public string Language { get; set; } = "pt-BR";
    public double WindowWidth { get; set; } = 1440;
    public double WindowHeight { get; set; } = 900;
}
