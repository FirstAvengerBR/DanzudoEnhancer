using System;
using Avalonia.Media.Imaging;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DanzudoEnhancer.UI.Controls;

namespace DanzudoEnhancer.UI.ViewModels;

/// <summary>
/// Manages ComparisonCanvas v2 view mode state, bitmaps lifecycle, Space-peek, and Focus Pick Mode.
/// </summary>
public partial class CanvasViewModel : ViewModelBase, IDisposable
{
    private bool _disposed;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsSplitMode))]
    [NotifyPropertyChangedFor(nameof(IsSideBySideMode))]
    [NotifyPropertyChangedFor(nameof(IsSingleMode))]
    [NotifyPropertyChangedFor(nameof(IsDiffMode))]
    [NotifyPropertyChangedFor(nameof(IsDepthOverlayMode))]
    private ComparisonViewMode _selectedViewMode = ComparisonViewMode.SplitWipe;

    [ObservableProperty] private double _splitPosition = 0.5;
    [ObservableProperty] private bool _isPeekingOriginal;
    [ObservableProperty] private bool _isFocusPickMode;
    [ObservableProperty] private bool _isRunningAiRoiPreview;

    [ObservableProperty] private WriteableBitmap? _originalBitmap;
    [ObservableProperty] private WriteableBitmap? _enhancedBitmap;
    [ObservableProperty] private WriteableBitmap? _overlayBitmap;

    public bool IsSplitMode => SelectedViewMode == ComparisonViewMode.SplitWipe;
    public bool IsSideBySideMode => SelectedViewMode == ComparisonViewMode.SideBySide;
    public bool IsSingleMode => SelectedViewMode == ComparisonViewMode.SingleOriginalPeek;
    public bool IsDiffMode => SelectedViewMode == ComparisonViewMode.DifferenceMap;
    public bool IsDepthOverlayMode => SelectedViewMode == ComparisonViewMode.DepthMapOverlay;

    public event Action<ComparisonViewMode>? ViewModeChanged;

    partial void OnSelectedViewModeChanged(ComparisonViewMode value)
    {
        ViewModeChanged?.Invoke(value);
    }

    [RelayCommand] public void SetSplitMode() => SelectedViewMode = ComparisonViewMode.SplitWipe;
    [RelayCommand] public void SetSideBySideMode() => SelectedViewMode = ComparisonViewMode.SideBySide;
    [RelayCommand] public void SetSingleMode() => SelectedViewMode = ComparisonViewMode.SingleOriginalPeek;
    [RelayCommand] public void SetDiffMode() => SelectedViewMode = ComparisonViewMode.DifferenceMap;
    [RelayCommand] public void SetDepthOverlayMode() => SelectedViewMode = ComparisonViewMode.DepthMapOverlay;

    public void SetBothBitmaps(WriteableBitmap? orig, WriteableBitmap? enh)
    {
        var oldOrig = OriginalBitmap;
        var oldEnh = EnhancedBitmap;

        OriginalBitmap = orig;
        EnhancedBitmap = enh;

        if (oldOrig != null && !ReferenceEquals(oldOrig, orig) && !ReferenceEquals(oldOrig, enh))
            oldOrig.Dispose();
        if (oldEnh != null && !ReferenceEquals(oldEnh, oldOrig) && !ReferenceEquals(oldEnh, orig) && !ReferenceEquals(oldEnh, enh))
            oldEnh.Dispose();
    }

    public void ReplaceEnhancedBitmap(WriteableBitmap? next)
    {
        var oldEnh = EnhancedBitmap;
        EnhancedBitmap = next;

        if (oldEnh != null && !ReferenceEquals(oldEnh, OriginalBitmap) && !ReferenceEquals(oldEnh, next))
            oldEnh.Dispose();
    }

    public void ReplaceOverlayBitmap(WriteableBitmap? next)
    {
        var oldOverlay = OverlayBitmap;
        OverlayBitmap = next;

        if (oldOverlay != null && !ReferenceEquals(oldOverlay, next))
            oldOverlay.Dispose();
    }

    public void ClearAllBitmaps()
    {
        var oldOrig = OriginalBitmap;
        var oldEnh = EnhancedBitmap;
        var oldOverlay = OverlayBitmap;

        OriginalBitmap = null;
        EnhancedBitmap = null;
        OverlayBitmap = null;

        oldOrig?.Dispose();
        if (!ReferenceEquals(oldEnh, oldOrig))
            oldEnh?.Dispose();
        if (!ReferenceEquals(oldOverlay, oldOrig) && !ReferenceEquals(oldOverlay, oldEnh))
            oldOverlay?.Dispose();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        ClearAllBitmaps();
    }
}
