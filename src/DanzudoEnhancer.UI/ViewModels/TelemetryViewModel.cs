using System;
using System.Globalization;
using System.Threading;
using CommunityToolkit.Mvvm.ComponentModel;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Models;
using DanzudoEnhancer.UI.Helpers;

namespace DanzudoEnhancer.UI.ViewModels;

/// <summary>
/// Manages real-time NVML GPU telemetry (VRAM, temperature, utilization) and active job execution metrics.
/// </summary>
public partial class TelemetryViewModel : ViewModelBase, IDisposable
{
    private static readonly CultureInfo PtBr = CultureInfo.GetCultureInfo("pt-BR");

    private readonly NvmlMonitor _nvmlMonitor;
    private readonly SettingsService _settingsService;
    private readonly Timer? _pollTimer;
    private bool _disposed;

    // Hardware & Live NVML
    [ObservableProperty] private string _gpuNameText = "Detectando GPU...";
    [ObservableProperty] private string _gpuSummaryBadge = "Detectando GPU...";
    [ObservableProperty] private string _hardwareProfile = "";
    [ObservableProperty] private string _hardwareTooltip = "";
    [ObservableProperty] private string _systemMemoryInfo = "";
    [ObservableProperty] private string _vramUsageText = "--";
    [ObservableProperty] private double _vramUsagePercent;
    [ObservableProperty] private string _gpuUtilizationText = "--";
    [ObservableProperty] private string _gpuTempText = "--";
    [ObservableProperty] private bool _isNvmlAvailable;

    // Job Progress Telemetry
    [ObservableProperty] private string _statusMessage = "Pronto";
    [ObservableProperty] private string _currentStageName = "";
    [ObservableProperty] private string _activeBackendText = "";
    [ObservableProperty] private double _progressPercentage;
    [ObservableProperty] private string _processingFpsText = "--";
    [ObservableProperty] private string _elapsedTimeText = "00:00";
    [ObservableProperty] private string _etaText = "--:--";

    public SystemHardwareInfo DetectedHardware { get; }

    public TelemetryViewModel(NvmlMonitor nvmlMonitor, SettingsService settingsService, bool enableLivePolling = true)
    {
        _nvmlMonitor = nvmlMonitor;
        _settingsService = settingsService;

        DetectedHardware = HardwareDetector.DetectHardware(_nvmlMonitor);
        HardwareProfile = DetectedHardware.RecommendedProfile;
        SystemMemoryInfo = DetectedHardware.TotalMemory;
        GpuNameText = DetectedHardware.GpuName;
        IsNvmlAvailable = _nvmlMonitor.IsAvailable;

        string shortGpu = ShortenGpuName(DetectedHardware.GpuName);
        GpuSummaryBadge = DetectedHardware.DedicatedVramGb > 0.1
            ? $"{shortGpu} • {DetectedHardware.DedicatedVramGb.ToString("0.0", PtBr)} GB"
            : shortGpu;

        HardwareTooltip =
            $"{DetectedHardware.GpuName}" +
            (DetectedHardware.DedicatedVramGb > 0.1 ? $" ({DetectedHardware.DedicatedVramGb.ToString("0.0", PtBr)} GB VRAM)" : "") +
            (DetectedHardware.HasNvidiaCuda && !string.IsNullOrWhiteSpace(DetectedHardware.CudaComputeCapability)
                ? $" • CUDA {DetectedHardware.CudaComputeCapability}"
                : "") +
            $"\n{DetectedHardware.RecommendedProfile}\nCPU: {DetectedHardware.CpuName} • RAM: {DetectedHardware.TotalMemory}";

        PollOnce();

        if (enableLivePolling && _nvmlMonitor.IsAvailable)
        {
            _pollTimer = new Timer(_ => PollOnce(), null, TimeSpan.FromSeconds(1.5), TimeSpan.FromSeconds(1.5));
        }
    }

    public void PollOnce()
    {
        if (_disposed || !_nvmlMonitor.IsAvailable)
            return;

        var snap = _nvmlMonitor.QueryTelemetry(_settingsService.Current.GpuDeviceId);
        if (!snap.IsAvailable)
            return;

        double usedGb = snap.VramUsedMb / 1024.0;
        double totalGb = Math.Max(0.1, snap.VramTotalMb / 1024.0);
        double pct = Math.Clamp((usedGb / totalGb) * 100.0, 0.0, 100.0);

        string vramText = $"{usedGb.ToString("0.0", PtBr)}/{totalGb.ToString("0.0", PtBr)} GB";
        string utilText = $"{snap.GpuUtilizationPercent}%";
        string tempText = $"{snap.TemperatureCelsius}°C";
        string badge = $"{ShortenGpuName(DetectedHardware.GpuName)} • {vramText} • {tempText} • {utilText}";

        UiThreadHelper.Post(() =>
        {
            if (_disposed) return;
            VramUsageText = vramText;
            VramUsagePercent = pct;
            GpuUtilizationText = utilText;
            GpuTempText = tempText;
            GpuSummaryBadge = badge;
        });
    }

    public static string ShortenGpuName(string gpuName)
    {
        if (string.IsNullOrWhiteSpace(gpuName))
            return "GPU";

        string trimmed = gpuName.Trim();
        foreach (string prefix in new[] { "NVIDIA GeForce ", "NVIDIA ", "AMD Radeon ", "Intel(R) ", "Intel " })
        {
            if (trimmed.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                return trimmed[prefix.Length..].Trim();
        }

        return trimmed;
    }

    public void ApplyJobTelemetry(TelemetrySnapshot snap)
    {
        CurrentStageName = snap.StageName;
        ActiveBackendText = snap.ActiveBackend;
        ProgressPercentage = Math.Clamp(snap.GlobalProgress * 100.0, 0.0, 100.0);
        ProcessingFpsText = snap.CurrentFps > 0 ? $"{snap.CurrentFps:0.0} FPS" : "--";
        ElapsedTimeText = FormatDuration(snap.Elapsed);
        EtaText = snap.Eta.HasValue ? FormatDuration(snap.Eta.Value) : "--:--";
    }

    public void ResetJobTelemetry(string status = "Pronto")
    {
        StatusMessage = status;
        CurrentStageName = "";
        ActiveBackendText = "";
        ProgressPercentage = 0;
        ProcessingFpsText = "--";
        ElapsedTimeText = "00:00";
        EtaText = "--:--";
    }

    public static string FormatDuration(TimeSpan ts)
    {
        if (ts < TimeSpan.Zero) ts = TimeSpan.Zero;
        return ts.TotalHours >= 1.0
            ? ts.ToString(@"hh\:mm\:ss")
            : ts.ToString(@"mm\:ss");
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _pollTimer?.Dispose();
    }
}
