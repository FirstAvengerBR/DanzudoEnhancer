using System;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Media;
using Avalonia.Media.Imaging;

namespace DanzudoEnhancer.UI.Controls;

public partial class ComparisonCanvas : UserControl
{
    public static readonly StyledProperty<Bitmap?> OriginalBitmapProperty =
        AvaloniaProperty.Register<ComparisonCanvas, Bitmap?>(nameof(OriginalBitmap));

    public static readonly StyledProperty<Bitmap?> EnhancedBitmapProperty =
        AvaloniaProperty.Register<ComparisonCanvas, Bitmap?>(nameof(EnhancedBitmap));

    public static readonly StyledProperty<Bitmap?> OverlayBitmapProperty =
        AvaloniaProperty.Register<ComparisonCanvas, Bitmap?>(nameof(OverlayBitmap));

    public static readonly StyledProperty<ComparisonViewMode> ViewModeProperty =
        AvaloniaProperty.Register<ComparisonCanvas, ComparisonViewMode>(nameof(ViewMode), defaultValue: ComparisonViewMode.SplitWipe);

    public static readonly StyledProperty<double> SplitPositionProperty =
        AvaloniaProperty.Register<ComparisonCanvas, double>(nameof(SplitPosition), defaultValue: 0.5);

    public static readonly StyledProperty<bool> IsFocusPickModeProperty =
        AvaloniaProperty.Register<ComparisonCanvas, bool>(nameof(IsFocusPickMode), defaultValue: false);

    public static readonly StyledProperty<bool> IsPeekingOriginalProperty =
        AvaloniaProperty.Register<ComparisonCanvas, bool>(nameof(IsPeekingOriginal), defaultValue: false);

    public event Action<double, double>? FocusPointPicked;

    public Bitmap? OriginalBitmap
    {
        get => GetValue(OriginalBitmapProperty);
        set => SetValue(OriginalBitmapProperty, value);
    }

    public Bitmap? EnhancedBitmap
    {
        get => GetValue(EnhancedBitmapProperty);
        set => SetValue(EnhancedBitmapProperty, value);
    }

    public Bitmap? OverlayBitmap
    {
        get => GetValue(OverlayBitmapProperty);
        set => SetValue(OverlayBitmapProperty, value);
    }

    public ComparisonViewMode ViewMode
    {
        get => GetValue(ViewModeProperty);
        set => SetValue(ViewModeProperty, value);
    }

    public double SplitPosition
    {
        get => GetValue(SplitPositionProperty);
        set => SetValue(SplitPositionProperty, value);
    }

    public bool IsFocusPickMode
    {
        get => GetValue(IsFocusPickModeProperty);
        set => SetValue(IsFocusPickModeProperty, value);
    }

    public bool IsPeekingOriginal
    {
        get => GetValue(IsPeekingOriginalProperty);
        set => SetValue(IsPeekingOriginalProperty, value);
    }

    private readonly ScaleTransform _scaleTransform = new(1.0, 1.0);
    private readonly TranslateTransform _translateTransform = new(0.0, 0.0);

    private readonly ScaleTransform _sideLeftScale = new(1.0, 1.0);
    private readonly TranslateTransform _sideLeftTranslate = new(0.0, 0.0);
    private readonly ScaleTransform _sideRightScale = new(1.0, 1.0);
    private readonly TranslateTransform _sideRightTranslate = new(0.0, 0.0);

    private bool _isDraggingSplit;
    private bool _isPanning;
    private Point _lastPanPoint;
    private double _currentZoom = 1.0;
    private bool _hasAutoFit;
    private bool _isAtFitZoom = true;

    public ComparisonCanvas()
    {
        InitializeComponent();

        var mainGroup = new TransformGroup();
        mainGroup.Children.Add(_scaleTransform);
        mainGroup.Children.Add(_translateTransform);
        CanvasGrid.RenderTransform = mainGroup;

        var leftGroup = new TransformGroup();
        leftGroup.Children.Add(_sideLeftScale);
        leftGroup.Children.Add(_sideLeftTranslate);
        SideLeftGrid.RenderTransform = leftGroup;

        var rightGroup = new TransformGroup();
        rightGroup.Children.Add(_sideRightScale);
        rightGroup.Children.Add(_sideRightTranslate);
        SideRightGrid.RenderTransform = rightGroup;
    }

    public (int X, int Y, int Width, int Height)? GetVisibleImageRoi(int maxRoiSize = 512)
    {
        double baseW = GetBaseWidth();
        double baseH = GetBaseHeight();
        if (baseW <= 0 || baseH <= 0 || RootViewport == null)
            return null;

        int imgW = (int)Math.Round(baseW);
        int imgH = (int)Math.Round(baseH);

        double vpW = ViewMode == ComparisonViewMode.SideBySide ? RootViewport.Bounds.Width * 0.5 : RootViewport.Bounds.Width;
        double vpH = RootViewport.Bounds.Height;
        if (vpW <= 0 || vpH <= 0)
            return (0, 0, Math.Min(imgW, maxRoiSize), Math.Min(imgH, maxRoiSize));

        double zoom = Math.Max(0.05, _currentZoom);
        double centerImgX = (baseW * 0.5) - (_translateTransform.X / zoom);
        double centerImgY = (baseH * 0.5) - (_translateTransform.Y / zoom);

        int roiW = Math.Clamp((int)Math.Round(vpW / zoom), 64, Math.Min(imgW, maxRoiSize));
        int roiH = Math.Clamp((int)Math.Round(vpH / zoom), 64, Math.Min(imgH, maxRoiSize));

        int x0 = Math.Clamp((int)Math.Round(centerImgX - roiW * 0.5), 0, Math.Max(0, imgW - roiW));
        int y0 = Math.Clamp((int)Math.Round(centerImgY - roiH * 0.5), 0, Math.Max(0, imgH - roiH));

        return (x0, y0, roiW, roiH);
    }

    public void ZoomIn() => ApplyZoom(_currentZoom * 1.25);
    public void ZoomOut() => ApplyZoom(_currentZoom / 1.25);

    public void Zoom100()
    {
        SetPan(0, 0);
        ApplyZoom(1.0);
        _isAtFitZoom = false;
    }

    public void ZoomFit()
    {
        double baseW = GetBaseWidth();
        double baseH = GetBaseHeight();
        if (baseW <= 0 || baseH <= 0 || RootViewport == null) return;

        double vpW = ViewMode == ComparisonViewMode.SideBySide
            ? Math.Max(64, (RootViewport.Bounds.Width - 2) * 0.5)
            : RootViewport.Bounds.Width;
        double vpH = RootViewport.Bounds.Height;
        if (vpW <= 64 || vpH <= 64) return;

        double scaleX = (vpW - 40) / baseW;
        double scaleY = (vpH - 64) / baseH;
        double fitScale = Math.Min(scaleX, scaleY);

        SetPan(0, 0);
        ApplyZoom(fitScale);
        _isAtFitZoom = true;
    }

    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);

        if (change.Property == OriginalBitmapProperty)
        {
            var bmp = change.GetNewValue<Bitmap?>();
            if (OriginalImage != null) OriginalImage.Source = bmp;
            if (SideOriginalImage != null) SideOriginalImage.Source = bmp;
            _hasAutoFit = false;
            UpdateLayoutAndVisualMode();
            AutoFitIfPossible();
        }
        else if (change.Property == EnhancedBitmapProperty)
        {
            var bmp = change.GetNewValue<Bitmap?>();
            if (EnhancedImage != null) EnhancedImage.Source = bmp;
            if (SideEnhancedImage != null) SideEnhancedImage.Source = bmp;
            UpdateLayoutAndVisualMode();
        }
        else if (change.Property == OverlayBitmapProperty)
        {
            var bmp = change.GetNewValue<Bitmap?>();
            if (OverlayImage != null) OverlayImage.Source = bmp;
            UpdateLayoutAndVisualMode();
        }
        else if (change.Property == ViewModeProperty)
        {
            UpdateLayoutAndVisualMode();
            ZoomFit();
        }
        else if (change.Property == IsPeekingOriginalProperty)
        {
            UpdateLayoutAndVisualMode();
        }
        else if (change.Property == SplitPositionProperty)
        {
            UpdateSplitClipAndOverlay();
        }
        else if (change.Property == BoundsProperty)
        {
            UpdateLayoutAndVisualMode();
            AutoFitIfPossible();
        }
    }

    private double GetBaseWidth()
    {
        if (OriginalBitmap != null) return OriginalBitmap.Size.Width;
        if (EnhancedBitmap != null) return EnhancedBitmap.Size.Width;
        return 0;
    }

    private double GetBaseHeight()
    {
        if (OriginalBitmap != null) return OriginalBitmap.Size.Height;
        if (EnhancedBitmap != null) return EnhancedBitmap.Size.Height;
        return 0;
    }

    private void UpdateLayoutAndVisualMode()
    {
        double baseW = GetBaseWidth();
        double baseH = GetBaseHeight();
        if (CanvasGrid == null) return;

        bool hasImage = baseW > 0 && baseH > 0;
        if (!hasImage)
        {
            CanvasGrid.Width = double.NaN;
            CanvasGrid.Height = double.NaN;
            if (OriginalImage != null) OriginalImage.Clip = null;
            if (DividerOverlayCanvas != null) DividerOverlayCanvas.IsVisible = false;
            if (LeftBadge != null) LeftBadge.IsVisible = false;
            if (RightBadge != null) RightBadge.IsVisible = false;
            return;
        }

        // Apply native dimensions to all image containers
        CanvasGrid.Width = baseW;
        CanvasGrid.Height = baseH;
        if (OriginalImage != null) { OriginalImage.Width = baseW; OriginalImage.Height = baseH; }
        if (EnhancedImage != null) { EnhancedImage.Width = baseW; EnhancedImage.Height = baseH; }
        if (OverlayImage != null) { OverlayImage.Width = baseW; OverlayImage.Height = baseH; }

        if (SideLeftGrid != null) { SideLeftGrid.Width = baseW; SideLeftGrid.Height = baseH; }
        if (SideRightGrid != null) { SideRightGrid.Width = baseW; SideRightGrid.Height = baseH; }
        if (SideOriginalImage != null) { SideOriginalImage.Width = baseW; SideOriginalImage.Height = baseH; }
        if (SideEnhancedImage != null) { SideEnhancedImage.Width = baseW; SideEnhancedImage.Height = baseH; }

        bool isSideBySide = ViewMode == ComparisonViewMode.SideBySide && !IsPeekingOriginal;
        if (SingleViewportBorder != null) SingleViewportBorder.IsVisible = !isSideBySide;
        if (SideBySideContainer != null) SideBySideContainer.IsVisible = isSideBySide;

        if (IsPeekingOriginal)
        {
            // Instant hold-Space peek of full unclipped Original
            if (OriginalImage != null) { OriginalImage.IsVisible = true; OriginalImage.Clip = null; }
            if (EnhancedImage != null) EnhancedImage.IsVisible = false;
            if (OverlayImage != null) OverlayImage.IsVisible = false;
            if (DividerOverlayCanvas != null) DividerOverlayCanvas.IsVisible = false;

            SetBadges("ORIGINAL (SEGURANDO ESPAÇO)", null);
            return;
        }

        switch (ViewMode)
        {
            case ComparisonViewMode.SplitWipe:
                if (OriginalImage != null) OriginalImage.IsVisible = true;
                if (EnhancedImage != null) EnhancedImage.IsVisible = true;
                if (OverlayImage != null) OverlayImage.IsVisible = false;
                if (DividerOverlayCanvas != null) DividerOverlayCanvas.IsVisible = true;
                SetBadges("ORIGINAL (ANTES)", "APRIMORADO (DEPOIS)");
                UpdateSplitClipAndOverlay();
                break;

            case ComparisonViewMode.SideBySide:
                if (DividerOverlayCanvas != null) DividerOverlayCanvas.IsVisible = false;
                SetBadges("ORIGINAL (ANTES)", "APRIMORADO (DEPOIS)");
                break;

            case ComparisonViewMode.SingleOriginalPeek:
                if (OriginalImage != null) { OriginalImage.IsVisible = false; OriginalImage.Clip = null; }
                if (EnhancedImage != null) EnhancedImage.IsVisible = true;
                if (OverlayImage != null) OverlayImage.IsVisible = false;
                if (DividerOverlayCanvas != null) DividerOverlayCanvas.IsVisible = false;
                SetBadges(null, "APRIMORADO (SEGURE ESPAÇO P/ ORIGINAL)");
                break;

            case ComparisonViewMode.DifferenceMap:
                if (OriginalImage != null) { OriginalImage.IsVisible = false; OriginalImage.Clip = null; }
                if (EnhancedImage != null) EnhancedImage.IsVisible = OverlayBitmap == null;
                if (OverlayImage != null) OverlayImage.IsVisible = OverlayBitmap != null;
                if (DividerOverlayCanvas != null) DividerOverlayCanvas.IsVisible = false;
                SetBadges("MAPA DE DIFERENÇA (4X AMPLIFICADO)", null);
                break;

            case ComparisonViewMode.DepthMapOverlay:
                if (OriginalImage != null) { OriginalImage.IsVisible = false; OriginalImage.Clip = null; }
                if (EnhancedImage != null) EnhancedImage.IsVisible = OverlayBitmap == null;
                if (OverlayImage != null) OverlayImage.IsVisible = OverlayBitmap != null;
                if (DividerOverlayCanvas != null) DividerOverlayCanvas.IsVisible = false;
                SetBadges("MAPA DE PROFUNDIDADE (DEPTH ANYTHING V2)", null);
                break;
        }
    }

    private void SetBadges(string? leftText, string? rightText)
    {
        if (LeftBadge != null && LeftBadgeText != null)
        {
            LeftBadge.IsVisible = !string.IsNullOrEmpty(leftText);
            if (leftText != null) LeftBadgeText.Text = leftText;
        }

        if (RightBadge != null && RightBadgeText != null)
        {
            RightBadge.IsVisible = !string.IsNullOrEmpty(rightText);
            if (rightText != null) RightBadgeText.Text = rightText;
        }
    }

    private double ComputeDividerScreenX()
    {
        double baseW = GetBaseWidth();
        double vpW = RootViewport?.Bounds.Width ?? 0;
        double splitImgX = Math.Clamp(SplitPosition * baseW, 0, baseW);
        return (vpW * 0.5) + _translateTransform.X + ((splitImgX - baseW * 0.5) * _currentZoom);
    }

    private void UpdateSplitClipAndOverlay()
    {
        if (ViewMode != ComparisonViewMode.SplitWipe || IsPeekingOriginal)
            return;

        double baseW = GetBaseWidth();
        double baseH = GetBaseHeight();
        if (baseW <= 0 || baseH <= 0 || OriginalImage == null || DividerLine == null || DividerThumb == null || RootViewport == null)
            return;

        double splitImgX = Math.Clamp(SplitPosition * baseW, 0, baseW);
        OriginalImage.Clip = new RectangleGeometry(new Rect(0, 0, splitImgX, baseH));

        double vpW = RootViewport.Bounds.Width;
        double vpH = RootViewport.Bounds.Height;
        double screenX = ComputeDividerScreenX();

        // Compute visible vertical span of image in screen space so the 1:1 divider fits cleanly
        double imgScreenTop = Math.Max(0, (vpH * 0.5) + _translateTransform.Y - (baseH * 0.5 * _currentZoom));
        double imgScreenBottom = Math.Min(vpH, (vpH * 0.5) + _translateTransform.Y + (baseH * 0.5 * _currentZoom));
        double lineH = Math.Max(0, imgScreenBottom - imgScreenTop);

        bool inBounds = screenX >= -20 && screenX <= vpW + 20 && lineH > 2;
        if (DividerOverlayCanvas != null)
            DividerOverlayCanvas.IsVisible = inBounds;

        if (inBounds)
        {
            DividerLine.Height = lineH;
            Canvas.SetLeft(DividerLine, screenX - 1);
            Canvas.SetTop(DividerLine, imgScreenTop);

            Canvas.SetLeft(DividerThumb, screenX - 17);
            Canvas.SetTop(DividerThumb, imgScreenTop + (lineH * 0.5) - 17);
        }
    }

    private void AutoFitIfPossible()
    {
        if (_hasAutoFit) return;
        if (RootViewport == null || RootViewport.Bounds.Width <= 64 || RootViewport.Bounds.Height <= 64) return;
        if (GetBaseWidth() <= 0 || GetBaseHeight() <= 0) return;

        ZoomFit();
        _hasAutoFit = true;
    }

    private void OnViewportPointerPressed(object? sender, PointerPressedEventArgs e)
    {
        if (RootViewport == null) return;
        var vpPoint = e.GetCurrentPoint(RootViewport);

        double baseW = GetBaseWidth();
        double baseH = GetBaseHeight();
        if (baseW <= 0 || baseH <= 0) return;

        // Middle button or Alt+Left always pans
        if (vpPoint.Properties.IsMiddleButtonPressed ||
            (vpPoint.Properties.IsLeftButtonPressed && e.KeyModifiers.HasFlag(KeyModifiers.Alt)))
        {
            _isPanning = true;
            _lastPanPoint = vpPoint.Position;
            e.Pointer.Capture(RootViewport);
            return;
        }

        if (!vpPoint.Properties.IsLeftButtonPressed)
            return;

        // Focus point pick (Focus Pick Mode or Ctrl+Click)
        if (IsFocusPickMode || e.KeyModifiers.HasFlag(KeyModifiers.Control))
        {
            var imgPoint = e.GetCurrentPoint(ViewMode == ComparisonViewMode.SideBySide ? SideLeftGrid : CanvasGrid);
            double nx = Math.Clamp(imgPoint.Position.X / baseW, 0.0, 1.0);
            double ny = Math.Clamp(imgPoint.Position.Y / baseH, 0.0, 1.0);
            FocusPointPicked?.Invoke(nx, ny);
            e.Handled = true;
            return;
        }

        // In SplitWipe mode: grabbing within +-22px of the 1:1 divider line drags split; elsewhere pans naturally!
        if (ViewMode == ComparisonViewMode.SplitWipe && !IsPeekingOriginal)
        {
            double dividerX = ComputeDividerScreenX();
            if (Math.Abs(vpPoint.Position.X - dividerX) <= 22.0)
            {
                _isDraggingSplit = true;
                e.Pointer.Capture(RootViewport);
                UpdateSplitFromScreenX(vpPoint.Position.X);
                return;
            }
        }

        // Default natural pan on left drag
        _isPanning = true;
        _lastPanPoint = vpPoint.Position;
        e.Pointer.Capture(RootViewport);
    }

    private void OnViewportPointerMoved(object? sender, PointerEventArgs e)
    {
        if (RootViewport == null) return;
        var vpPoint = e.GetCurrentPoint(RootViewport);

        if (_isPanning)
        {
            var delta = vpPoint.Position - _lastPanPoint;
            SetPan(_translateTransform.X + delta.X, _translateTransform.Y + delta.Y);
            _lastPanPoint = vpPoint.Position;
            _isAtFitZoom = false;
            return;
        }

        if (_isDraggingSplit)
        {
            UpdateSplitFromScreenX(vpPoint.Position.X);
            return;
        }

        // Update hover cursor over the split handle
        if (ViewMode == ComparisonViewMode.SplitWipe && !IsPeekingOriginal && GetBaseWidth() > 0)
        {
            double dividerX = ComputeDividerScreenX();
            Cursor = Math.Abs(vpPoint.Position.X - dividerX) <= 22.0
                ? new Cursor(StandardCursorType.SizeWestEast)
                : (IsFocusPickMode ? new Cursor(StandardCursorType.Cross) : Cursor.Default);
        }
        else
        {
            Cursor = IsFocusPickMode ? new Cursor(StandardCursorType.Cross) : Cursor.Default;
        }
    }

    private void OnViewportPointerReleased(object? sender, PointerReleasedEventArgs e)
    {
        _isDraggingSplit = false;
        _isPanning = false;
        e.Pointer.Capture(null);
    }

    private void OnViewportPointerCaptureLost(object? sender, PointerCaptureLostEventArgs e)
    {
        _isDraggingSplit = false;
        _isPanning = false;
    }

    private void OnViewportDoubleTapped(object? sender, TappedEventArgs e)
    {
        if (GetBaseWidth() <= 0) return;
        if (_isAtFitZoom)
            Zoom100();
        else
            ZoomFit();
    }

    private void UpdateSplitFromScreenX(double screenX)
    {
        double baseW = GetBaseWidth();
        if (baseW <= 0 || RootViewport == null) return;

        double vpW = RootViewport.Bounds.Width;
        double imgX = (baseW * 0.5) + ((screenX - (vpW * 0.5) - _translateTransform.X) / Math.Max(0.05, _currentZoom));
        SplitPosition = Math.Clamp(imgX / baseW, 0.0, 1.0);
    }

    private void OnPointerWheelChanged(object? sender, PointerWheelEventArgs e)
    {
        if (RootViewport == null || GetBaseWidth() <= 0) return;

        double oldZoom = _currentZoom;
        double factor = e.Delta.Y > 0 ? 1.16 : (1.0 / 1.16);
        double newZoom = Math.Clamp(oldZoom * factor, 0.05, 12.0);

        if (Math.Abs(newZoom - oldZoom) < 1e-6)
            return;

        // Cursor-centered zoom: keep the pixel directly under the mouse cursor stationary!
        var pos = e.GetPosition(RootViewport);
        double vpW = RootViewport.Bounds.Width;
        double vpH = RootViewport.Bounds.Height;

        double centerX = vpW * 0.5;
        if (ViewMode == ComparisonViewMode.SideBySide)
        {
            double halfW = vpW * 0.5;
            centerX = pos.X < halfW ? halfW * 0.5 : halfW + halfW * 0.5;
        }
        double centerY = vpH * 0.5;

        double mx = pos.X - centerX;
        double my = pos.Y - centerY;
        double scaleRatio = newZoom / oldZoom;

        double nextPanX = mx - (mx - _translateTransform.X) * scaleRatio;
        double nextPanY = my - (my - _translateTransform.Y) * scaleRatio;

        ApplyZoom(newZoom);
        SetPan(nextPanX, nextPanY);
        _isAtFitZoom = false;
        e.Handled = true;
    }

    private void ApplyZoom(double newZoom)
    {
        _currentZoom = Math.Clamp(newZoom, 0.05, 12.0);
        _scaleTransform.ScaleX = _currentZoom;
        _scaleTransform.ScaleY = _currentZoom;
        _sideLeftScale.ScaleX = _currentZoom;
        _sideLeftScale.ScaleY = _currentZoom;
        _sideRightScale.ScaleX = _currentZoom;
        _sideRightScale.ScaleY = _currentZoom;

        ClampPan();
        UpdateSplitClipAndOverlay();

        if (ZoomLabel != null)
            ZoomLabel.Text = $"{Math.Round(_currentZoom * 100)}%";
    }

    private void SetPan(double x, double y)
    {
        _translateTransform.X = x;
        _translateTransform.Y = y;
        ClampPan();
        UpdateSplitClipAndOverlay();
    }

    private void ClampPan()
    {
        double baseW = GetBaseWidth();
        double baseH = GetBaseHeight();
        if (baseW <= 0 || baseH <= 0 || RootViewport == null)
            return;

        double vpW = ViewMode == ComparisonViewMode.SideBySide ? RootViewport.Bounds.Width * 0.5 : RootViewport.Bounds.Width;
        double vpH = RootViewport.Bounds.Height;

        double maxPanX = Math.Max(60.0, (baseW * _currentZoom * 0.5) + (vpW * 0.35));
        double maxPanY = Math.Max(60.0, (baseH * _currentZoom * 0.5) + (vpH * 0.35));

        double cx = Math.Clamp(_translateTransform.X, -maxPanX, maxPanX);
        double cy = Math.Clamp(_translateTransform.Y, -maxPanY, maxPanY);

        _translateTransform.X = cx;
        _translateTransform.Y = cy;
        _sideLeftTranslate.X = cx;
        _sideLeftTranslate.Y = cy;
        _sideRightTranslate.X = cx;
        _sideRightTranslate.Y = cy;
    }

    private void OnZoomInClicked(object? sender, RoutedEventArgs e) => ZoomIn();
    private void OnZoomOutClicked(object? sender, RoutedEventArgs e) => ZoomOut();
    private void OnZoom100Clicked(object? sender, RoutedEventArgs e) => Zoom100();
    private void OnZoomFitClicked(object? sender, RoutedEventArgs e) => ZoomFit();
}
