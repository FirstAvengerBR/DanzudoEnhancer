using System;
using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.Threading;
using System.Threading.Tasks;
using Avalonia.Threading;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Inference;
using DanzudoEnhancer.Core.Inference.Contracts;

namespace DanzudoEnhancer.UI.ViewModels;

public partial class ModelItemViewModel : ViewModelBase
{
    private readonly ModelManagerService _modelManager;
    private readonly OnnxDirectMlEngine _onnxEngine;
    private readonly Action? _onDownloadCompleted;
    private CancellationTokenSource? _downloadCts;

    public ModelEntry Entry { get; }
    public string Id => Entry.Id;
    public string DisplayName => Entry.DisplayName;
    public string Description => Entry.Description;
    public string CategoryLabel => ModelCatalog.GetCategoryDisplayName(Entry.Category);
    public string Architecture => Entry.Architecture;
    public string SizeText => Entry.EstimatedSizeMb < 1.0 ? $"~{Entry.EstimatedSizeMb:0.0} MB" : $"~{Entry.EstimatedSizeMb:0} MB";
    public string VramText => $"{Entry.VramRequiredMb / 1024.0:0.0} GB VRAM";

    [ObservableProperty] private ModelInstallStatus _status;
    [ObservableProperty] private string _statusLabel = "Não instalado";
    [ObservableProperty] private bool _isInstalled;
    [ObservableProperty] private bool _canDownload = true;
    [ObservableProperty] private bool _isDownloading;
    [ObservableProperty] private double _downloadProgress;
    [ObservableProperty] private string _downloadStatusText = "";

    public ModelItemViewModel(ModelEntry entry, ModelManagerService modelManager, OnnxDirectMlEngine onnxEngine, Action? onDownloadCompleted = null)
    {
        Entry = entry;
        _modelManager = modelManager;
        _onnxEngine = onnxEngine;
        _onDownloadCompleted = onDownloadCompleted;
        RefreshStatus();
    }

    public void RefreshStatus()
    {
        Status = _modelManager.GetStatus(Entry.Id);
        IsInstalled = Status == ModelInstallStatus.Installed;
        IsDownloading = Status == ModelInstallStatus.Downloading;
        CanDownload = !IsInstalled && !IsDownloading;
        StatusLabel = Status switch
        {
            ModelInstallStatus.Installed => "Instalado",
            ModelInstallStatus.Downloading => "Baixando...",
            ModelInstallStatus.Corrupted => "Corrompido",
            _ => "Não instalado"
        };
    }

    [RelayCommand]
    private async Task DownloadAsync()
    {
        if (IsDownloading) return;

        _downloadCts?.Dispose();
        _downloadCts = new CancellationTokenSource();
        var token = _downloadCts.Token;

        IsDownloading = true;
        CanDownload = false;
        Status = ModelInstallStatus.Downloading;
        StatusLabel = "Baixando...";
        DownloadProgress = 0;
        DownloadStatusText = "Iniciando download...";

        var progress = new Progress<ModelDownloadProgress>(p =>
        {
            DownloadProgress = p.ProgressRatio * 100.0;
            DownloadStatusText = p.SpeedMbPerSec > 0.05
                ? $"{p.StatusText} ({p.SpeedMbPerSec:0.1} MB/s)"
                : p.StatusText;
        });

        try
        {
            await _modelManager.DownloadModelAsync(Entry.Id, progress, token).ConfigureAwait(true);

            if (Entry.Category is ModelCategory.DepthEstimation or ModelCategory.SubjectSegmentation)
            {
                await Task.Run(() => _onnxEngine.ReloadModels()).ConfigureAwait(true);
            }

            DownloadStatusText = "Concluído e verificado (SHA-256)";
            _onDownloadCompleted?.Invoke();
        }
        catch (OperationCanceledException)
        {
            DownloadStatusText = "Download pausado/cancelado (pode retomar depois)";
        }
        catch (Exception ex)
        {
            DownloadStatusText = $"Erro: {ex.Message}";
            LoggerService.Instance.LogError($"Erro ao baixar modelo '{Entry.DisplayName}': {ex.Message}");
        }
        finally
        {
            _downloadCts?.Dispose();
            _downloadCts = null;
            RefreshStatus();
        }
    }

    [RelayCommand]
    private void CancelDownload()
    {
        try { _downloadCts?.Cancel(); } catch { }
    }

    [RelayCommand]
    private void Delete()
    {
        if (IsDownloading) return;
        _modelManager.DeleteModel(Entry.Id);
        DownloadProgress = 0;
        DownloadStatusText = "";
        RefreshStatus();
    }
}

public partial class ModelManagerViewModel : ViewModelBase
{
    private readonly AssetPaths _paths;
    private readonly ModelManagerService _modelManager;
    private readonly SpandrelCudaEngine _spandrelEngine;
    private readonly OnnxDirectMlEngine _onnxEngine;

    [ObservableProperty] private string _workerStatusText = "Verificando motor CUDA / Spandrel...";
    [ObservableProperty] private bool _isWorkerReady;
    [ObservableProperty] private string _modelsDirectoryPath;

    public ObservableCollection<ModelItemViewModel> Models { get; } = new();

    public ModelManagerViewModel(
        AssetPaths paths,
        ModelManagerService modelManager,
        SpandrelCudaEngine spandrelEngine,
        OnnxDirectMlEngine onnxEngine)
    {
        _paths = paths;
        _modelManager = modelManager;
        _spandrelEngine = spandrelEngine;
        _onnxEngine = onnxEngine;
        _modelsDirectoryPath = _paths.ModelsDir;

        foreach (var entry in ModelCatalog.Models)
        {
            Models.Add(new ModelItemViewModel(entry, _modelManager, _onnxEngine, RefreshAllItemStatuses));
        }
    }

    private void RefreshAllItemStatuses()
    {
        foreach (var item in Models)
            item.RefreshStatus();
    }

    [RelayCommand]
    public async Task RefreshStatusAsync()
    {
        foreach (var item in Models)
            item.RefreshStatus();

        WorkerStatusText = "Sondando motor Python CUDA / Spandrel...";
        var status = await Task.Run(() => _spandrelEngine.GetStatusAsync()).ConfigureAwait(true);

        var ptBr = CultureInfo.GetCultureInfo("pt-BR");
        IsWorkerReady = status.IsRunning && status.CudaAvailable;
        if (status.IsRunning && status.CudaAvailable)
        {
            string bf16 = status.Bf16Supported ? " • BF16 Ativo" : "";
            double vramGb = status.VramTotalMb / 1024.0;
            WorkerStatusText = $"Motor CUDA Ativo • {status.DeviceName} ({vramGb.ToString("0.0", ptBr)} GB) • PyTorch {status.TorchVersion} • Spandrel {status.SpandrelVersion}{bf16}";
        }
        else if (status.IsRunning)
        {
            WorkerStatusText = $"Motor Spandrel em CPU • PyTorch {status.TorchVersion} • Spandrel {status.SpandrelVersion}";
        }
        else
        {
            WorkerStatusText = $"Motor CUDA indisponível: {status.DeviceName}";
        }
    }

    [RelayCommand]
    private async Task UnloadVramAsync()
    {
        try
        {
            await _spandrelEngine.UnloadModelsAsync().ConfigureAwait(true);
            await RefreshStatusAsync().ConfigureAwait(true);
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogWarning($"Falha ao liberar VRAM: {ex.Message}");
        }
    }

    [RelayCommand]
    private void OpenModelsFolder()
    {
        try
        {
            _paths.EnsureDirectories();
            Process.Start(new ProcessStartInfo
            {
                FileName = _paths.ModelsDir,
                UseShellExecute = true
            });
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogWarning($"Não foi possível abrir a pasta de modelos: {ex.Message}");
        }
    }
}
