using System;
using System.IO;
using System.Linq;
using System.Xml.Linq;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Media;
using DanzudoEnhancer.Core.Models;
using DanzudoEnhancer.Core.Presets;
using DanzudoEnhancer.UI.Controls;
using DanzudoEnhancer.UI.ViewModels;
using Xunit;

namespace DanzudoEnhancer.Tests;

public class StudioUiAndMvvmTests
{
    [Fact]
    public void UndoRedoStack_ShouldPushUndoRedoDeduplicateAndCapHistory()
    {
        var stack = new UndoRedoStack<int>(maxCapacity: 3);
        stack.Reset(10);
        Assert.False(stack.CanUndo);
        Assert.False(stack.CanRedo);
        Assert.Equal(10, stack.Current);

        // Consecutive duplicate should be ignored
        Assert.False(stack.Push(10));
        Assert.Equal(1, stack.Count);

        Assert.True(stack.Push(20));
        Assert.True(stack.Push(30));
        Assert.True(stack.Push(40)); // Caps at 3 -> [20, 30, 40]
        Assert.Equal(3, stack.Count);
        Assert.Equal(40, stack.Current);

        Assert.Equal(30, stack.Undo());
        Assert.Equal(20, stack.Undo());
        Assert.False(stack.CanUndo);
        Assert.True(stack.CanRedo);

        Assert.Equal(30, stack.Redo());
        // Pushing after undo truncates redo branch
        Assert.True(stack.Push(99));
        Assert.False(stack.CanRedo);
        Assert.Equal(99, stack.Current);
    }

    [Fact]
    public void UserPresetStore_ShouldSaveLoadUpdateAndDeleteCustomPresetsJson()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), $"danzudo_presets_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempRoot);

        try
        {
            var paths = new AssetPaths(tempRoot);
            var store = new UserPresetStore(paths);

            Assert.Empty(store.LoadAll());

            store.SaveOrUpdate(new UserPresetEntry
            {
                Name = "Meu Retrato Quente",
                Description = "Teste personalizado",
                IsVideo = false,
                ImageSettings = new ImageProcessingOptions { Saturation = 1.25, DeHazeStrength = 0.6 }
            });

            var loaded = store.LoadAll();
            Assert.Single(loaded);
            Assert.Equal("Meu Retrato Quente", loaded[0].Name);
            Assert.Equal(1.25, loaded[0].ImageSettings!.Saturation, 2);

            // Update existing
            store.SaveOrUpdate(new UserPresetEntry
            {
                Name = "Meu Retrato Quente",
                Description = "Atualizado",
                IsVideo = false,
                ImageSettings = new ImageProcessingOptions { Saturation = 1.40 }
            });

            var updated = store.LoadAll();
            Assert.Single(updated);
            Assert.Equal(1.40, updated[0].ImageSettings!.Saturation, 2);

            // Delete
            Assert.True(store.Delete("Meu Retrato Quente"));
            Assert.Empty(store.LoadAll());
        }
        finally
        {
            try { if (Directory.Exists(tempRoot)) Directory.Delete(tempRoot, recursive: true); } catch { }
        }
    }

    [Fact]
    public void OutputPathResolver_ShouldApplyNamingTemplatesAndCustomDirectory()
    {
        var settings = new AppSettings
        {
            CustomOutputDirectory = @"C:\ExportStudio",
            OutputNamingTemplate = "{name}_{scale}_{model}"
        };

        string photoOut = OutputPathResolver.ResolveOutputPath(
            @"D:\Fotos\viagem.jpg",
            settings,
            isVideo: false,
            category: ProcessingCategory.Upscale4xNatural,
            modelId: "4x-ultrasharp-v2",
            videoCodec: "hevc_nvenc",
            exportFormat: ImageExportFormat.Tiff16);

        Assert.Equal(@"C:\ExportStudio\viagem_4x_4x-ultrasharp-v2.tiff", photoOut);

        string proResOut = OutputPathResolver.ResolveOutputPath(
            @"D:\Videos\clip.mp4",
            settings,
            isVideo: true,
            category: ProcessingCategory.Upscale2xNatural,
            modelId: "4x-clearreality-span",
            videoCodec: "prores_ks");

        Assert.Equal(@"C:\ExportStudio\clip_2x_4x-clearreality-span.mov", proResOut);
    }

    [Fact]
    public void InspectorViewModel_ShouldSupportUndoRedoAndSectionResets()
    {
        var vm = new InspectorViewModel();
        double initialContrast = vm.Contrast;
        Assert.False(vm.CanUndo);

        vm.Contrast = 1.38;
        vm.Saturation = 1.45;
        vm.RecordUndoCheckpoint();

        Assert.True(vm.CanUndo);
        Assert.Equal(1.38, vm.Contrast, 2);

        vm.Undo();
        Assert.Equal(initialContrast, vm.Contrast, 2);
        Assert.True(vm.CanRedo);

        vm.Redo();
        Assert.Equal(1.38, vm.Contrast, 2);

        vm.ResetColor();
        Assert.Equal(1.08, vm.Contrast, 2);
        Assert.Equal(1.04, vm.Saturation, 2);
    }

    [Fact]
    public void BatchQueueViewModel_ShouldEnqueueApplySettingsToAllRetryFailedAndTrackCounts()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"danzudo_queue_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        try
        {
            string f1 = Path.Combine(tempDir, "a.png");
            string f2 = Path.Combine(tempDir, "b.png");
            File.WriteAllBytes(f1, new byte[] { 1, 2, 3 });
            File.WriteAllBytes(f2, new byte[] { 4, 5, 6 });

            var queue = new BatchQueueViewModel();
            int added = queue.EnqueueFiles(new[] { f1, f2 }, p => new JobItem
            {
                SourcePath = p,
                OutputPath = p + ".out.png",
                MediaType = MediaType.Image,
                OptionsSummary = "Inicial"
            });

            Assert.Equal(2, added);
            Assert.True(queue.IsQueuePanelVisible);
            Assert.Equal(2, queue.QueuedCount);

            // Simulate failure on item 0 and retry
            queue.Items[0].Status = JobStatus.Failed;
            queue.RefreshCounters();
            Assert.Equal(1, queue.FailedCount);
            Assert.Equal("Falhou", queue.Items[0].StatusDisplayPtBr);

            queue.RetryFailed();
            Assert.Equal(0, queue.FailedCount);
            Assert.Equal(JobStatus.Queued, queue.Items[0].Status);

            // Apply settings snapshot to all pending
            queue.ApplySettingsSnapshotToPending(j => j.OptionsSummary = "4X • UltraSharpV2");
            Assert.All(queue.Items, j => Assert.Equal("4X • UltraSharpV2", j.OptionsSummary));
        }
        finally
        {
            try { if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public void SettingsViewModel_ShouldPersistAndReloadAppSettings()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), $"danzudo_settings_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempRoot);

        try
        {
            var paths = new AssetPaths(tempRoot);
            var service = new SettingsService(paths);
            var vm = new SettingsViewModel(service);

            vm.MaxVramBudgetGb = 9.5;
            vm.PrecisionMode = "BF16";
            vm.DefaultTileSize = 768;
            vm.OutputNamingTemplate = "{name}_{scale}_pro";
            vm.AutoPauseQueueOnError = true;
            vm.SaveSettings();

            var reloadedService = new SettingsService(paths);
            Assert.Equal(9.5, reloadedService.Current.MaxVramBudgetGb, 2);
            Assert.Equal("BF16", reloadedService.Current.PrecisionMode);
            Assert.Equal(768, reloadedService.Current.DefaultTileSize);
            Assert.Equal("{name}_{scale}_pro", reloadedService.Current.OutputNamingTemplate);
            Assert.True(reloadedService.Current.AutoPauseQueueOnError);
        }
        finally
        {
            try { if (Directory.Exists(tempRoot)) Directory.Delete(tempRoot, recursive: true); } catch { }
        }
    }

    [Fact]
    public void CanvasAndTimelineViewModels_ShouldManageViewModesAndTrimMarkers()
    {
        using var canvas = new CanvasViewModel();
        Assert.True(canvas.IsSplitMode);

        canvas.SetSideBySideMode();
        Assert.True(canvas.IsSideBySideMode);
        Assert.False(canvas.IsSplitMode);

        canvas.SetDiffMode();
        Assert.True(canvas.IsDiffMode);

        var timeline = new VideoTimelineViewModel();
        timeline.LoadVideoInfo(new VideoInfo(1920, 1080, 30.0, 300, TimeSpan.FromSeconds(10.0), "h264", true, "aac"));
        Assert.True(timeline.IsVideoLoaded);

        timeline.CurrentPositionSeconds = 2.0;
        timeline.SetTrimInAtCurrent();
        timeline.CurrentPositionSeconds = 7.5;
        timeline.SetTrimOutAtCurrent();

        var (start, end) = timeline.GetEffectiveTrim();
        Assert.Equal(2.0, start!.Value, 2);
        Assert.Equal(7.5, end!.Value, 2);
        Assert.Contains("Recorte:", timeline.TrimRangeDisplay);

        timeline.ResetTrim();
        var (rStart, rEnd) = timeline.GetEffectiveTrim();
        Assert.Null(rStart);
        Assert.Null(rEnd);
    }

    [Fact]
    public void StudioRefinements_ShouldShortenGpuBadge_TrackActivePreset_AndAutoEnableSliders()
    {
        // 1. Compact GPU badge formatting (prevents top-bar truncation)
        Assert.Equal("RTX 5070", TelemetryViewModel.ShortenGpuName("NVIDIA GeForce RTX 5070"));
        Assert.Equal("RX 6600", TelemetryViewModel.ShortenGpuName("AMD Radeon RX 6600"));

        // 2. Friendly model options + section active indicators + interactive slider auto-enable UX fix
        var inspector = new InspectorViewModel();
        Assert.NotEmpty(inspector.AvailableModelOptions);
        Assert.NotNull(inspector.SelectedModelOption);
        Assert.NotEqual(inspector.SelectedModelOption!.Id, inspector.SelectedModelOption.DisplayName);

        var janaiPreset = PresetCatalog.ImagePresets.First(p => p.UpscaleModelName == "4x-illustrationjanai-v3-dat2");
        inspector.ApplyImagePreset(janaiPreset);
        Assert.False(inspector.EnableSharpen);
        Assert.False(inspector.IsDetailActive);
        Assert.False(inspector.IsColorActive);

        // Dragging SharpenStrength interactively after preset disabled sharpening should re-enable it automatically
        inspector.SharpenStrength = 0.25;
        Assert.True(inspector.EnableSharpen);
        Assert.True(inspector.IsDetailActive);

        // 3. Preset active chip highlight tracking
        string tempRoot = Path.Combine(Path.GetTempPath(), $"danzudo_preset_ui_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempRoot);
        try
        {
            var presetVm = new PresetViewModel(new UserPresetStore(new AssetPaths(tempRoot)));
            presetVm.MarkActivePreset(janaiPreset.Name);
            var activeChip = presetVm.VisiblePresets.First(c => c.Name == janaiPreset.Name);
            Assert.True(activeChip.IsSelected);
            Assert.Equal(1, presetVm.VisiblePresets.Count(c => c.IsSelected));

            presetVm.ClearActivePreset();
            Assert.False(activeChip.IsSelected);
        }
        finally
        {
            try { if (Directory.Exists(tempRoot)) Directory.Delete(tempRoot, recursive: true); } catch { }
        }
    }

    [Fact]
    public void AllXamlScrollViewers_ShouldNotSetPaddingDirectly_ToPreventAvaloniaBottomClipping()
    {
        string? wsRoot = AssetPaths.FindWorkspaceRoot();
        Assert.False(string.IsNullOrEmpty(wsRoot), "Raiz do workspace não encontrada.");

        string uiDir = Path.Combine(wsRoot!, "src", "DanzudoEnhancer.UI");
        var axamlFiles = Directory.GetFiles(uiDir, "*.axaml", SearchOption.AllDirectories);
        Assert.NotEmpty(axamlFiles);

        foreach (string file in axamlFiles)
        {
            XDocument doc = XDocument.Load(file);
            var scrollViewers = doc.Descendants().Where(e => e.Name.LocalName == "ScrollViewer");
            foreach (XElement sv in scrollViewers)
            {
                XAttribute? paddingAttr = sv.Attribute("Padding");
                Assert.True(paddingAttr == null,
                    $"'{Path.GetFileName(file)}' define Padding='{paddingAttr?.Value}' diretamente em <ScrollViewer>, o que causa corte no fim da rolagem no Avalonia (use Margin no painel interno).");
            }
        }
    }
}
