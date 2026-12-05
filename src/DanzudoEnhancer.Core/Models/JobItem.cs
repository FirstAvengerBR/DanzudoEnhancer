using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.IO;
using System.Runtime.CompilerServices;

namespace DanzudoEnhancer.Core.Models;

public enum JobStatus
{
    Queued,
    Processing,
    Completed,
    Failed,
    Cancelled,
    Paused
}

public enum MediaType
{
    Image,
    Video
}

public class JobItem : INotifyPropertyChanged
{
    private JobStatus _status = JobStatus.Queued;
    private double _progress;
    private string _currentStage = "Na fila";
    private string _errorMessage = string.Empty;
    private DateTime? _startTime;
    private DateTime? _endTime;
    private double _processingFps;
    private string _estimatedTimeRemaining = "--:--";
    private string _optionsSummary = string.Empty;

    public event PropertyChangedEventHandler? PropertyChanged;

    public string Id { get; set; } = Guid.NewGuid().ToString("N");
    public string SourcePath { get; set; } = string.Empty;
    public string OutputPath { get; set; } = string.Empty;
    public string FileName => Path.GetFileName(SourcePath);
    public MediaType MediaType { get; set; } = MediaType.Image;
    public string MediaTypeDisplayPtBr => MediaType == MediaType.Video ? "Vídeo" : "Foto";

    public JobStatus Status
    {
        get => _status;
        set
        {
            if (SetField(ref _status, value))
            {
                OnPropertyChanged(nameof(StatusDisplayPtBr));
                OnPropertyChanged(nameof(IsRetryable));
                OnPropertyChanged(nameof(IsCompleted));
            }
        }
    }

    public string StatusDisplayPtBr => Status switch
    {
        JobStatus.Queued => "Na fila",
        JobStatus.Processing => "Processando",
        JobStatus.Completed => "Concluído",
        JobStatus.Failed => "Falhou",
        JobStatus.Cancelled => "Cancelado",
        JobStatus.Paused => "Pausado",
        _ => "Desconhecido"
    };

    public bool IsRetryable => Status is JobStatus.Failed or JobStatus.Cancelled;
    public bool IsCompleted => Status == JobStatus.Completed;

    public string OptionsSummary
    {
        get => _optionsSummary;
        set => SetField(ref _optionsSummary, value);
    }

    public double Progress
    {
        get => _progress;
        set => SetField(ref _progress, value);
    }

    public string CurrentStage
    {
        get => _currentStage;
        set => SetField(ref _currentStage, value);
    }

    public string ErrorMessage
    {
        get => _errorMessage;
        set => SetField(ref _errorMessage, value);
    }

    public DateTime? StartTime
    {
        get => _startTime;
        set
        {
            if (SetField(ref _startTime, value))
                OnPropertyChanged(nameof(ElapsedTime));
        }
    }

    public DateTime? EndTime
    {
        get => _endTime;
        set
        {
            if (SetField(ref _endTime, value))
                OnPropertyChanged(nameof(ElapsedTime));
        }
    }

    public TimeSpan ElapsedTime => StartTime.HasValue
        ? (EndTime ?? DateTime.UtcNow) - StartTime.Value
        : TimeSpan.Zero;

    public double ProcessingFps
    {
        get => _processingFps;
        set => SetField(ref _processingFps, value);
    }

    public string EstimatedTimeRemaining
    {
        get => _estimatedTimeRemaining;
        set => SetField(ref _estimatedTimeRemaining, value);
    }

    public ImageProcessingOptions? ImageOptions { get; set; }
    public VideoProcessingOptions? VideoOptions { get; set; }

    protected bool SetField<T>(ref T field, T value, [CallerMemberName] string? propertyName = null)
    {
        if (EqualityComparer<T>.Default.Equals(field, value))
            return false;
        field = value;
        OnPropertyChanged(propertyName);
        return true;
    }

    protected void OnPropertyChanged([CallerMemberName] string? propertyName = null) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
}

public class ProcessingStage
{
    public string Key { get; set; } = string.Empty;
    public string DisplayName { get; set; } = string.Empty;
    public int Weight { get; set; } = 1;
    public double Progress { get; set; } = 0.0;

    public ProcessingStage(string key, string displayName, int weight = 1)
    {
        Key = key;
        DisplayName = displayName;
        Weight = weight;
    }
}

public class TelemetrySnapshot
{
    public string StageName { get; set; } = string.Empty;
    public double GlobalProgress { get; set; }
    public double CurrentStageProgress { get; set; }
    public double CurrentFps { get; set; }
    public TimeSpan Elapsed { get; set; }
    public TimeSpan? Eta { get; set; }
    public string ActiveBackend { get; set; } = string.Empty;
    public string ActiveModel { get; set; } = string.Empty;
}
