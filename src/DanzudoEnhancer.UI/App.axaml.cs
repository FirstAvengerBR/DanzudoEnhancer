using System;
using Avalonia;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Markup.Xaml;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Inference;
using DanzudoEnhancer.Core.Media;
using DanzudoEnhancer.Core.Pipelines;
using DanzudoEnhancer.Core.Presets;
using DanzudoEnhancer.UI.ViewModels;
using DanzudoEnhancer.UI.Views;
using Microsoft.Extensions.DependencyInjection;

namespace DanzudoEnhancer.UI;

public partial class App : Application
{
    private ServiceProvider? _serviceProvider;

    public override void Initialize()
    {
        AvaloniaXamlLoader.Load(this);
    }

    public override void OnFrameworkInitializationCompleted()
    {
        var services = new ServiceCollection();
        ConfigureServices(services);
        _serviceProvider = services.BuildServiceProvider();

        if (ApplicationLifetime is IClassicDesktopStyleApplicationLifetime desktop)
        {
            var mainVm = _serviceProvider.GetRequiredService<MainViewModel>();
            desktop.MainWindow = new MainWindow
            {
                DataContext = mainVm,
            };

            desktop.ShutdownRequested += (_, _) =>
            {
                try
                {
                    mainVm.CancelProcessing();
                }
                catch { }

                _serviceProvider?.Dispose();
                _serviceProvider = null;
            };
        }

        base.OnFrameworkInitializationCompleted();
    }

    private static void ConfigureServices(IServiceCollection services)
    {
        services.AddSingleton(_ => AssetPaths.Default);
        services.AddSingleton<SettingsService>();
        services.AddSingleton<UserPresetStore>();
        services.AddSingleton<NvmlMonitor>();
        services.AddSingleton<FFmpegService>();
        services.AddSingleton<ImageIoService>();
        services.AddSingleton<NcnnVulkanEngine>();
        services.AddSingleton<PythonWorkerBridge>();
        services.AddSingleton<ModelManagerService>();
        services.AddSingleton<SpandrelCudaEngine>();
        services.AddSingleton<InferenceRouter>();
        services.AddSingleton(sp =>
        {
            var settings = sp.GetRequiredService<SettingsService>().Current;
            var paths = sp.GetRequiredService<AssetPaths>();
            return new OnnxDirectMlEngine(settings.GpuDeviceId, paths);
        });
        services.AddSingleton<ImagePipeline>();
        services.AddSingleton<VideoPipeline>();

        // Modular Studio ViewModels
        services.AddSingleton<TelemetryViewModel>();
        services.AddSingleton<CanvasViewModel>();
        services.AddSingleton<InspectorViewModel>();
        services.AddSingleton<VideoTimelineViewModel>();
        services.AddSingleton<BatchQueueViewModel>();
        services.AddSingleton<PresetViewModel>();
        services.AddSingleton<SettingsViewModel>();
        services.AddSingleton<ModelManagerViewModel>();
        services.AddSingleton<MainViewModel>();
    }
}
