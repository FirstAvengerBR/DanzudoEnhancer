using System;
using System.Globalization;
using System.Threading.Tasks;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DanzudoEnhancer.Core.Media;

namespace DanzudoEnhancer.UI.ViewModels;

/// <summary>
/// Manages video timeline scrubbing, frame-by-frame stepping, and Trim In / Trim Out markers.
/// </summary>
public partial class VideoTimelineViewModel : ViewModelBase
{
    private bool _suppressSeekEvent;

    [ObservableProperty] private bool _isVideoLoaded;
    [ObservableProperty] private double _durationSeconds;
    [ObservableProperty] private double _sliderMaxSeconds = 1.0;
    [ObservableProperty] private double _currentPositionSeconds;
    [ObservableProperty] private double _trimStartSeconds;
    [ObservableProperty] private double _trimEndSeconds;
    [ObservableProperty] private double _sourceFps = 30.0;
    [ObservableProperty] private bool _isScrubbingFrame;

    [ObservableProperty] private string _currentTimeDisplay = "00:00.0";
    [ObservableProperty] private string _durationDisplay = "00:00.0";
    [ObservableProperty] private string _trimRangeDisplay = "Vídeo completo";

    public event Func<double, Task>? SeekRequested;

    public void LoadVideoInfo(VideoInfo info)
    {
        _suppressSeekEvent = true;
        try
        {
            double dur = Math.Max(0.0, info.Duration.TotalSeconds);
            IsVideoLoaded = true;
            SourceFps = info.Fps > 0.1 ? info.Fps : 30.0;
            DurationSeconds = dur;
            SliderMaxSeconds = Math.Max(0.5, dur);
            CurrentPositionSeconds = 0.0;
            TrimStartSeconds = 0.0;
            TrimEndSeconds = Math.Round(dur, 2);
            DurationDisplay = FormatTimestamp(dur);
            CurrentTimeDisplay = FormatTimestamp(0.0);
            UpdateTrimRangeDisplay();
        }
        finally
        {
            _suppressSeekEvent = false;
        }
    }

    public void Reset()
    {
        _suppressSeekEvent = true;
        try
        {
            IsVideoLoaded = false;
            DurationSeconds = 0.0;
            SliderMaxSeconds = 1.0;
            CurrentPositionSeconds = 0.0;
            TrimStartSeconds = 0.0;
            TrimEndSeconds = 0.0;
            SourceFps = 30.0;
            CurrentTimeDisplay = "00:00.0";
            DurationDisplay = "00:00.0";
            TrimRangeDisplay = "Vídeo completo";
        }
        finally
        {
            _suppressSeekEvent = false;
        }
    }

    partial void OnCurrentPositionSecondsChanged(double value)
    {
        CurrentTimeDisplay = FormatTimestamp(value);
        if (!_suppressSeekEvent && IsVideoLoaded)
        {
            _ = SeekRequested?.Invoke(Math.Clamp(value, 0.0, Math.Max(0.0, DurationSeconds)));
        }
    }

    partial void OnTrimStartSecondsChanged(double value) => UpdateTrimRangeDisplay();
    partial void OnTrimEndSecondsChanged(double value) => UpdateTrimRangeDisplay();

    [RelayCommand]
    public void SetTrimInAtCurrent()
    {
        if (!IsVideoLoaded) return;
        double t = Math.Clamp(Math.Round(CurrentPositionSeconds, 2), 0.0, DurationSeconds);
        TrimStartSeconds = t;
        if (TrimEndSeconds <= TrimStartSeconds + 0.1 && DurationSeconds > TrimStartSeconds + 0.1)
            TrimEndSeconds = Math.Round(DurationSeconds, 2);
    }

    [RelayCommand]
    public void SetTrimOutAtCurrent()
    {
        if (!IsVideoLoaded) return;
        double t = Math.Clamp(Math.Round(CurrentPositionSeconds, 2), 0.0, DurationSeconds);
        TrimEndSeconds = t;
        if (TrimStartSeconds >= TrimEndSeconds - 0.1)
            TrimStartSeconds = Math.Max(0.0, Math.Round(TrimEndSeconds - 0.5, 2));
    }

    [RelayCommand]
    public void ResetTrim()
    {
        TrimStartSeconds = 0.0;
        TrimEndSeconds = Math.Round(DurationSeconds, 2);
    }

    [RelayCommand]
    public void StepFrameForward()
    {
        if (!IsVideoLoaded) return;
        double step = 1.0 / Math.Max(1.0, SourceFps);
        CurrentPositionSeconds = Math.Min(DurationSeconds, CurrentPositionSeconds + step);
    }

    [RelayCommand]
    public void StepFrameBackward()
    {
        if (!IsVideoLoaded) return;
        double step = 1.0 / Math.Max(1.0, SourceFps);
        CurrentPositionSeconds = Math.Max(0.0, CurrentPositionSeconds - step);
    }

    public (double? StartSeconds, double? EndSeconds) GetEffectiveTrim()
    {
        if (!IsVideoLoaded || DurationSeconds <= 0.1)
            return (null, null);

        double? start = TrimStartSeconds > 0.05 ? TrimStartSeconds : null;
        double? end = (TrimEndSeconds > 0.05 && TrimEndSeconds < DurationSeconds - 0.05) ? TrimEndSeconds : null;

        if (start.HasValue && end.HasValue && end.Value <= start.Value + 0.05)
            return (null, null);

        return (start, end);
    }

    private void UpdateTrimRangeDisplay()
    {
        var (start, end) = GetEffectiveTrim();
        if (!start.HasValue && !end.HasValue)
        {
            TrimRangeDisplay = "Vídeo completo";
        }
        else
        {
            double s = start ?? 0.0;
            double e = end ?? DurationSeconds;
            double len = Math.Max(0.0, e - s);
            TrimRangeDisplay = $"Recorte: {FormatTimestamp(s)} – {FormatTimestamp(e)} ({len.ToString("0.0", CultureInfo.InvariantCulture)}s)";
        }
    }

    public static string FormatTimestamp(double seconds)
    {
        if (seconds < 0 || double.IsNaN(seconds) || double.IsInfinity(seconds))
            seconds = 0;
        var ts = TimeSpan.FromSeconds(seconds);
        return ts.TotalHours >= 1.0
            ? $"{(int)ts.TotalHours:00}:{ts.Minutes:00}:{ts.Seconds:00}.{ts.Milliseconds / 100}"
            : $"{ts.Minutes:00}:{ts.Seconds:00}.{ts.Milliseconds / 100}";
    }
}
