using System;
using System.Collections.ObjectModel;
using System.IO;
using System.Threading.Tasks;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Inference;
using DanzudoEnhancer.Core.Models;

namespace DanzudoEnhancer.UI.ViewModels;

/// <summary>
/// Persisted application settings dialog ViewModel (100% PT-BR).
/// </summary>
public partial class SettingsViewModel : ViewModelBase
{
    private readonly SettingsService _settingsService;
    private readonly SpandrelCudaEngine? _spandrelEngine;

    [ObservableProperty] private string _defaultOutputSubfolder = "output";
    [ObservableProperty] private string _customOutputDirectory = string.Empty;
    [ObservableProperty] private string _outputNamingTemplate = "{name}_enhanced_{scale}";
    [ObservableProperty] private string _namingPreviewText = "foto_enhanced_2x.png";

    [ObservableProperty] private double _maxVramBudgetGb = 10.0;
    [ObservableProperty] private string _precisionMode = "Auto";
    [ObservableProperty] private int _defaultTileSize = 1024;
    [ObservableProperty] private string _defaultVideoCodec = "auto";
    [ObservableProperty] private int _defaultCrf = 17;
    [ObservableProperty] private bool _autoPauseQueueOnError;
    [ObservableProperty] private bool _openFolderOnComplete;
    [ObservableProperty] private string _statusFeedback = string.Empty;

    public ObservableCollection<string> PrecisionOptions { get; } = new() { "Auto", "BF16", "FP16", "FP32" };
    public ObservableCollection<int> TileSizeOptions { get; } = new() { 0, 512, 768, 1024, 1536 };
    public ObservableCollection<string> CodecOptions { get; } = new() { "auto", "hevc_nvenc", "av1_nvenc", "hevc_nvenc_422", "h264_nvenc", "prores_ks", "libx264", "libx265", "libsvtav1" };

    public event Action? SettingsSaved;

    public SettingsViewModel(SettingsService settingsService, SpandrelCudaEngine? spandrelEngine = null)
    {
        _settingsService = settingsService;
        _spandrelEngine = spandrelEngine;
        LoadFromService();
    }

    public void LoadFromService()
    {
        var s = _settingsService.Current;
        DefaultOutputSubfolder = string.IsNullOrWhiteSpace(s.DefaultOutputSubfolder) ? "output" : s.DefaultOutputSubfolder;
        CustomOutputDirectory = s.CustomOutputDirectory ?? string.Empty;
        OutputNamingTemplate = string.IsNullOrWhiteSpace(s.OutputNamingTemplate) ? "{name}_enhanced_{scale}" : s.OutputNamingTemplate;
        MaxVramBudgetGb = Math.Clamp(s.MaxVramBudgetGb, 4.0, 24.0);
        PrecisionMode = string.IsNullOrWhiteSpace(s.PrecisionMode) ? "Auto" : s.PrecisionMode;
        DefaultTileSize = s.DefaultTileSize >= 0 ? s.DefaultTileSize : 1024;
        DefaultVideoCodec = string.IsNullOrWhiteSpace(s.DefaultVideoCodec) ? "auto" : s.DefaultVideoCodec;
        DefaultCrf = Math.Clamp(s.DefaultCrf, 10, 30);
        AutoPauseQueueOnError = s.AutoPauseQueueOnError;
        OpenFolderOnComplete = s.OpenFolderOnComplete;
        StatusFeedback = string.Empty;
        UpdateNamingPreview();
    }

    partial void OnOutputNamingTemplateChanged(string value) => UpdateNamingPreview();
    partial void OnCustomOutputDirectoryChanged(string value) => UpdateNamingPreview();
    partial void OnDefaultOutputSubfolderChanged(string value) => UpdateNamingPreview();

    private void UpdateNamingPreview()
    {
        var previewSettings = new AppSettings
        {
            CustomOutputDirectory = string.IsNullOrWhiteSpace(CustomOutputDirectory) ? null : CustomOutputDirectory,
            DefaultOutputSubfolder = DefaultOutputSubfolder,
            OutputNamingTemplate = OutputNamingTemplate
        };

        string sample = OutputPathResolver.ResolveOutputPath(
            @"C:\Midia\retrato_praia.jpg",
            previewSettings,
            isVideo: false,
            category: ProcessingCategory.Upscale2xNatural,
            modelId: "4x-ultrasharp-v2",
            videoCodec: "hevc_nvenc",
            exportFormat: ImageExportFormat.Png);

        NamingPreviewText = Path.GetFileName(sample);
    }

    [RelayCommand]
    public void SaveSettings()
    {
        var s = _settingsService.Current;
        s.DefaultOutputSubfolder = string.IsNullOrWhiteSpace(DefaultOutputSubfolder) ? "output" : DefaultOutputSubfolder.Trim();
        s.CustomOutputDirectory = string.IsNullOrWhiteSpace(CustomOutputDirectory) ? null : CustomOutputDirectory.Trim();
        s.OutputNamingTemplate = string.IsNullOrWhiteSpace(OutputNamingTemplate) ? "{name}_enhanced_{scale}" : OutputNamingTemplate.Trim();
        s.MaxVramBudgetGb = Math.Clamp(MaxVramBudgetGb, 4.0, 24.0);
        s.PrecisionMode = PrecisionMode;
        s.DefaultTileSize = DefaultTileSize;
        s.DefaultVideoCodec = DefaultVideoCodec;
        s.DefaultCrf = Math.Clamp(DefaultCrf, 10, 30);
        s.AutoPauseQueueOnError = AutoPauseQueueOnError;
        s.OpenFolderOnComplete = OpenFolderOnComplete;

        _settingsService.Save(s);
        StatusFeedback = "Configurações salvas com sucesso!";
        LoggerService.Instance.LogInfo("Configurações do aplicativo salvas em settings.json.");
        SettingsSaved?.Invoke();
    }

    [RelayCommand]
    public void RestoreDefaults()
    {
        var def = new AppSettings();
        _settingsService.Save(def);
        LoadFromService();
        StatusFeedback = "Valores padrão restaurados.";
    }

    [RelayCommand]
    public async Task UnloadVramModelsAsync()
    {
        if (_spandrelEngine == null) return;
        try
        {
            await _spandrelEngine.UnloadModelsAsync();
            StatusFeedback = "Cache de modelos na VRAM liberado com sucesso.";
        }
        catch (Exception ex)
        {
            StatusFeedback = $"Aviso ao liberar VRAM: {ex.Message}";
        }
    }
}
