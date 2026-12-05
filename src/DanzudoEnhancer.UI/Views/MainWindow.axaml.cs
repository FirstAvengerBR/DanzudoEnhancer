using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Models;
using DanzudoEnhancer.UI.ViewModels;

namespace DanzudoEnhancer.UI.Views;

public partial class MainWindow : Window
{
    public MainWindow()
    {
        InitializeComponent();
        AddHandler(DragDrop.DropEvent, OnDrop);
        AddHandler(DragDrop.DragOverEvent, OnDragOver);
        AddHandler(DragDrop.DragEnterEvent, OnDragOver);
        AddHandler(DragDrop.DragLeaveEvent, OnDragLeave);
    }

    protected override void OnKeyDown(KeyEventArgs e)
    {
        base.OnKeyDown(e);

        if (DataContext is not MainViewModel vm) return;

        // Ignore single-key shortcuts while user is typing in a TextBox
        bool isTypingInTextBox = TopLevel.GetTopLevel(this)?.FocusManager?.GetFocusedElement() is TextBox;
        bool ctrl = e.KeyModifiers.HasFlag(KeyModifiers.Control);
        bool shift = e.KeyModifiers.HasFlag(KeyModifiers.Shift);

        if (ctrl && e.Key == Key.O)
        {
            if (!vm.IsProcessing) OnOpenFileClick(this, new RoutedEventArgs());
            e.Handled = true;
            return;
        }

        if (ctrl && e.Key == Key.Z && !shift && !isTypingInTextBox)
        {
            if (!vm.IsProcessing) vm.Inspector.Undo();
            e.Handled = true;
            return;
        }

        if ((ctrl && e.Key == Key.Y) || (ctrl && shift && e.Key == Key.Z))
        {
            if (!isTypingInTextBox && !vm.IsProcessing) vm.Inspector.Redo();
            e.Handled = true;
            return;
        }

        if (ctrl && e.Key == Key.D1)
        {
            MainComparisonCanvas?.Zoom100();
            e.Handled = true;
            return;
        }

        if (e.Key == Key.F5)
        {
            if (!vm.IsProcessing && vm.HasMedia) OnRunAiRoiPreviewClick(this, new RoutedEventArgs());
            e.Handled = true;
            return;
        }

        if (e.Key == Key.Escape)
        {
            if (vm.IsProcessing)
                vm.CancelProcessing();
            else if (vm.Canvas.IsFocusPickMode)
                vm.Canvas.IsFocusPickMode = false;
            e.Handled = true;
            return;
        }

        if (isTypingInTextBox) return;

        switch (e.Key)
        {
            case Key.Space when vm.HasMedia:
                vm.Canvas.IsPeekingOriginal = true;
                e.Handled = true;
                break;
            case Key.D1 when !ctrl && vm.HasMedia:
                vm.Canvas.SetSplitMode();
                e.Handled = true;
                break;
            case Key.D2 when !ctrl && vm.HasMedia:
                vm.Canvas.SetSideBySideMode();
                e.Handled = true;
                break;
            case Key.D3 when !ctrl && vm.HasMedia:
                vm.Canvas.SetSingleMode();
                e.Handled = true;
                break;
            case Key.D4 when !ctrl && vm.HasMedia:
                vm.Canvas.SetDiffMode();
                e.Handled = true;
                break;
            case Key.D5 when !ctrl && vm.HasMedia:
                vm.Canvas.SetDepthOverlayMode();
                e.Handled = true;
                break;
            case Key.I when !ctrl && vm.Timeline.IsVideoLoaded:
                vm.Timeline.SetTrimInAtCurrent();
                e.Handled = true;
                break;
            case Key.O when !ctrl && vm.Timeline.IsVideoLoaded:
                vm.Timeline.SetTrimOutAtCurrent();
                e.Handled = true;
                break;
            case Key.D0 when !ctrl && vm.HasMedia:
            case Key.F when !ctrl && vm.HasMedia:
                MainComparisonCanvas?.ZoomFit();
                e.Handled = true;
                break;
        }
    }

    protected override void OnKeyUp(KeyEventArgs e)
    {
        base.OnKeyUp(e);
        if (e.Key == Key.Space && DataContext is MainViewModel vm && vm.Canvas.IsPeekingOriginal)
        {
            vm.Canvas.IsPeekingOriginal = false;
            e.Handled = true;
        }
    }

    private void OnDragOver(object? sender, DragEventArgs e)
    {
        if (DataContext is MainViewModel vm)
        {
            if (vm.IsProcessing)
            {
                vm.IsDragOver = false;
                e.DragEffects = DragDropEffects.None;
                e.Handled = true;
                return;
            }
            vm.IsDragOver = true;
        }

        e.DragEffects = DragDropEffects.Copy;
        e.Handled = true;
    }

    private void OnDragLeave(object? sender, DragEventArgs e)
    {
        if (DataContext is MainViewModel vm)
            vm.IsDragOver = false;
    }

    private async void OnDrop(object? sender, DragEventArgs e)
    {
        if (DataContext is not MainViewModel vm) return;
        vm.IsDragOver = false;
        if (vm.IsProcessing) return;

        try
        {
            var items = e.DataTransfer?.TryGetFiles();
            if (items == null) return;

            var paths = new List<string>();
            foreach (var item in items)
            {
                string? path = item.TryGetLocalPath() ?? item.Path.LocalPath;
                if (!string.IsNullOrEmpty(path) && (File.Exists(path) || Directory.Exists(path)))
                    paths.Add(path);
            }

            if (paths.Count > 0)
            {
                await vm.LoadFilesAsync(paths);
            }
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogError($"Erro ao processar arquivos arrastados: {ex.Message}");
        }
    }

    private async void OnOpenFileClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is not MainViewModel vm || vm.IsProcessing) return;

        try
        {
            var topLevel = GetTopLevel(this);
            if (topLevel == null) return;

            var files = await topLevel.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
            {
                Title = "Selecionar Fotos ou Vídeos para Aprimoramento",
                AllowMultiple = true,
                FileTypeFilter = new[]
                {
                    new FilePickerFileType("Todos os arquivos suportados")
                    {
                        Patterns = new[] { "*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp", "*.tif", "*.tiff", "*.mp4", "*.mkv", "*.mov", "*.avi", "*.webm", "*.m4v" }
                    },
                    new FilePickerFileType("Imagens")
                    {
                        Patterns = new[] { "*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp", "*.tif", "*.tiff" }
                    },
                    new FilePickerFileType("Vídeos")
                    {
                        Patterns = new[] { "*.mp4", "*.mkv", "*.mov", "*.avi", "*.webm", "*.m4v" }
                    }
                }
            });

            if (files.Count > 0)
            {
                var paths = files
                    .Select(f => f.TryGetLocalPath() ?? f.Path.LocalPath)
                    .Where(p => !string.IsNullOrEmpty(p) && File.Exists(p))
                    .ToList();

                if (paths.Count > 0)
                    await vm.LoadFilesAsync(paths);
            }
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogError($"Erro ao abrir seletor de arquivos: {ex.Message}");
        }
    }

    private async void OnOpenFolderClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is not MainViewModel vm || vm.IsProcessing) return;

        try
        {
            var topLevel = GetTopLevel(this);
            if (topLevel == null) return;

            var folders = await topLevel.StorageProvider.OpenFolderPickerAsync(new FolderPickerOpenOptions
            {
                Title = "Selecionar Pasta com Fotos ou Vídeos (Lote)",
                AllowMultiple = true
            });

            if (folders.Count > 0)
            {
                var paths = folders
                    .Select(f => f.TryGetLocalPath() ?? f.Path.LocalPath)
                    .Where(p => !string.IsNullOrEmpty(p) && Directory.Exists(p))
                    .ToList();

                if (paths.Count > 0)
                    await vm.LoadFilesAsync(paths);
            }
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogError($"Erro ao abrir seletor de pastas: {ex.Message}");
        }
    }

    private async void OnOpenModelManagerClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is not MainViewModel vm) return;

        try
        {
            var win = new ModelManagerWindow { DataContext = vm.ModelManager };
            await win.ShowDialog(this);
            vm.Inspector.RefreshModelInstallStates();
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogError($"Erro ao abrir Central de Modelos: {ex.Message}");
        }
    }

    private async void OnOpenSettingsClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is not MainViewModel vm) return;

        try
        {
            vm.Settings.LoadFromService();
            var win = new SettingsWindow { DataContext = vm.Settings };
            await win.ShowDialog(this);
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogError($"Erro ao abrir Configurações: {ex.Message}");
        }
    }

    private void OnCanvasFocusPointPicked(double nx, double ny)
    {
        if (DataContext is MainViewModel vm)
            vm.PickFocusAtNormalizedPoint(nx, ny);
    }

    private async void OnRunAiRoiPreviewClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is not MainViewModel vm) return;

        try
        {
            var roi = MainComparisonCanvas?.GetVisibleImageRoi(512);
            await vm.RunAiRoiPreviewAsync(roi);
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogError($"Erro na prévia IA ROI: {ex.Message}");
        }
    }

    private void OnQueueItemSelectClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is MainViewModel vm && sender is Control ctrl && ctrl.DataContext is JobItem job)
            vm.Queue.SelectedJob = job;
    }

    private void OnQueueItemOpenExplorerClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is MainViewModel vm && sender is Control ctrl && ctrl.DataContext is JobItem job)
            vm.Queue.OpenOutputInExplorer(job);
    }

    private void OnQueueItemRemoveClick(object? sender, RoutedEventArgs e)
    {
        if (DataContext is MainViewModel vm && sender is Control ctrl && ctrl.DataContext is JobItem job)
            vm.Queue.RemoveItem(job);
    }
}
