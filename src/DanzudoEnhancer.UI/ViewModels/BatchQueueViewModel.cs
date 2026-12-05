using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Models;

namespace DanzudoEnhancer.UI.ViewModels;

/// <summary>
/// Manages the visible multi-file/folder batch queue, per-item option snapshots,
/// pause/resume gate, failed-job retry, and Explorer reveal.
/// </summary>
public partial class BatchQueueViewModel : ViewModelBase
{
    private readonly object _pauseLock = new();
    private TaskCompletionSource<bool> _resumeGate = CreateCompletedGate();

    public ObservableCollection<JobItem> Items { get; } = new();

    [ObservableProperty] private JobItem? _selectedJob;
    [ObservableProperty] private bool _isQueuePanelVisible;
    [ObservableProperty] private bool _isPaused;
    [ObservableProperty] private int _queuedCount;
    [ObservableProperty] private int _completedCount;
    [ObservableProperty] private int _failedCount;
    [ObservableProperty] private string _queueSummaryText = "Fila (0)";
    [ObservableProperty] private string _pauseButtonLabel = "Pausar Fila";

    public event Action? ApplySettingsToAllRequested;
    public event Action<JobItem>? JobSelectedForInspection;

    public BatchQueueViewModel()
    {
        Items.CollectionChanged += (_, _) => RefreshCounters();
    }

    partial void OnSelectedJobChanged(JobItem? value)
    {
        if (value != null)
            JobSelectedForInspection?.Invoke(value);
    }

    public int EnqueueFiles(IEnumerable<string> filePaths, Func<string, JobItem?> jobFactory)
    {
        int added = 0;
        foreach (string path in filePaths)
        {
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
                continue;

            bool alreadyPending = Items.Any(j =>
                string.Equals(j.SourcePath, path, StringComparison.OrdinalIgnoreCase) &&
                j.Status is JobStatus.Queued or JobStatus.Processing);

            if (alreadyPending)
                continue;

            JobItem? job = jobFactory(path);
            if (job != null)
            {
                Items.Add(job);
                added++;
            }
        }

        if (Items.Count > 1)
            IsQueuePanelVisible = true;

        RefreshCounters();
        return added;
    }

    public void ApplySettingsSnapshotToPending(Action<JobItem> updateJob)
    {
        int updated = 0;
        foreach (var item in Items.Where(j => j.Status is JobStatus.Queued or JobStatus.Failed or JobStatus.Cancelled))
        {
            updateJob(item);
            updated++;
        }

        if (updated > 0)
            LoggerService.Instance.LogInfo($"Configurações atuais aplicadas a {updated} item(ns) pendente(s) na fila.");
    }

    public void RefreshCounters()
    {
        QueuedCount = Items.Count(j => j.Status is JobStatus.Queued or JobStatus.Processing or JobStatus.Paused);
        CompletedCount = Items.Count(j => j.Status == JobStatus.Completed);
        FailedCount = Items.Count(j => j.Status is JobStatus.Failed or JobStatus.Cancelled);

        QueueSummaryText = Items.Count == 0
            ? "Fila (0)"
            : $"Fila ({Items.Count})";
    }

    public void Pause()
    {
        lock (_pauseLock)
        {
            if (IsPaused) return;
            IsPaused = true;
            PauseButtonLabel = "Retomar Fila";
            _resumeGate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        }
        LoggerService.Instance.LogWarning("Fila de processamento pausada (aguardando retomada entre itens).");
    }

    public void Resume()
    {
        lock (_pauseLock)
        {
            if (!IsPaused) return;
            IsPaused = false;
            PauseButtonLabel = "Pausar Fila";
            _resumeGate.TrySetResult(true);
        }
        LoggerService.Instance.LogInfo("Fila de processamento retomada.");
    }

    public async Task WaitIfPausedAsync(CancellationToken cancellationToken)
    {
        Task waitTask;
        lock (_pauseLock)
        {
            if (!IsPaused) return;
            waitTask = _resumeGate.Task;
        }

        await waitTask.WaitAsync(cancellationToken).ConfigureAwait(false);
    }

    [RelayCommand]
    public void ToggleQueuePanel() => IsQueuePanelVisible = !IsQueuePanelVisible;

    [RelayCommand]
    public void TogglePause()
    {
        if (IsPaused) Resume();
        else Pause();
    }

    [RelayCommand]
    public void ApplySettingsToAll() => ApplySettingsToAllRequested?.Invoke();

    [RelayCommand]
    public void RetryFailed()
    {
        int count = 0;
        foreach (var item in Items.Where(j => j.Status is JobStatus.Failed or JobStatus.Cancelled))
        {
            item.Status = JobStatus.Queued;
            item.ErrorMessage = string.Empty;
            item.Progress = 0;
            item.CurrentStage = "Na fila";
            count++;
        }

        RefreshCounters();
        if (count > 0)
            LoggerService.Instance.LogInfo($"{count} item(ns) com falha recolocado(s) na fila.");
    }

    [RelayCommand]
    public void RemoveItem(JobItem? job)
    {
        if (job == null || job.Status == JobStatus.Processing) return;
        Items.Remove(job);
        RefreshCounters();
    }

    [RelayCommand]
    public void ClearCompleted()
    {
        var completed = Items.Where(j => j.Status == JobStatus.Completed).ToList();
        foreach (var item in completed)
            Items.Remove(item);
        RefreshCounters();
    }

    [RelayCommand]
    public void ClearAll()
    {
        var removable = Items.Where(j => j.Status != JobStatus.Processing).ToList();
        foreach (var item in removable)
            Items.Remove(item);
        RefreshCounters();
        LoggerService.Instance.LogInfo("Itens inativos da fila removidos.");
    }

    [RelayCommand]
    public void OpenOutputInExplorer(JobItem? job)
    {
        if (job == null) return;
        OpenPathInExplorer(job.OutputPath);
    }

    public static void OpenPathInExplorer(string? filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath)) return;
        try
        {
            if (File.Exists(filePath))
            {
                Process.Start(new ProcessStartInfo
                {
                    FileName = "explorer.exe",
                    Arguments = $"/select,\"{filePath}\"",
                    UseShellExecute = true
                });
            }
            else
            {
                string? dir = Path.GetDirectoryName(filePath);
                if (!string.IsNullOrEmpty(dir) && Directory.Exists(dir))
                {
                    Process.Start(new ProcessStartInfo
                    {
                        FileName = "explorer.exe",
                        Arguments = $"\"{dir}\"",
                        UseShellExecute = true
                    });
                }
            }
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogWarning($"Não foi possível abrir o Explorer: {ex.Message}");
        }
    }

    private static TaskCompletionSource<bool> CreateCompletedGate()
    {
        var tcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        tcs.SetResult(true);
        return tcs;
    }
}
