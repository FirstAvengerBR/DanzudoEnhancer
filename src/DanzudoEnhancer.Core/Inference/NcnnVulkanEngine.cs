using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Configuration;

namespace DanzudoEnhancer.Core.Inference;

public class NcnnVulkanEngine
{
    private static readonly Regex ProgressRegex = new(@"([0-9]+(?:\.[0-9]+)?)%", RegexOptions.Compiled);
    private readonly AssetPaths _paths;

    public string? RealEsrganExePath { get; private set; }
    public string? RealEsrganModelsDir { get; private set; }
    public string? RifeExePath { get; private set; }
    public string? RifeModelsDir { get; private set; }

    public NcnnVulkanEngine(AssetPaths? paths = null)
    {
        _paths = paths ?? AssetPaths.Default;
        ResolvePaths();
    }

    public void ResolvePaths()
    {
        RealEsrganExePath = null;
        RealEsrganModelsDir = null;
        RifeExePath = null;
        RifeModelsDir = null;

        foreach (string root in _paths.GetToolSearchRoots())
        {
            if (!Directory.Exists(root)) continue;

            if (RealEsrganExePath == null)
            {
                string nestedExe = Path.Combine(root, "realesrgan-ncnn-vulkan", "realesrgan-ncnn-vulkan.exe");
                string directExe = Path.Combine(root, "realesrgan-ncnn-vulkan.exe");
                if (File.Exists(nestedExe))
                {
                    RealEsrganExePath = nestedExe;
                    RealEsrganModelsDir = Path.Combine(Path.GetDirectoryName(nestedExe)!, "models");
                }
                else if (File.Exists(directExe))
                {
                    RealEsrganExePath = directExe;
                    RealEsrganModelsDir = Path.Combine(root, "models");
                }
            }

            if (RifeExePath == null)
            {
                string nestedRife = Path.Combine(root, "rife-ncnn-vulkan", "rife-ncnn-vulkan.exe");
                string directRife = Path.Combine(root, "rife-ncnn-vulkan.exe");
                if (File.Exists(nestedRife))
                {
                    RifeExePath = nestedRife;
                    RifeModelsDir = Path.GetDirectoryName(nestedRife);
                }
                else if (File.Exists(directRife))
                {
                    RifeExePath = directRife;
                    RifeModelsDir = root;
                }
            }
        }

        if (RealEsrganExePath == null)
        {
            string? inPath = AssetPaths.FindExecutableInPath("realesrgan-ncnn-vulkan");
            if (!string.IsNullOrEmpty(inPath))
            {
                RealEsrganExePath = inPath;
                RealEsrganModelsDir = Path.Combine(Path.GetDirectoryName(inPath)!, "models");
            }
        }

        if (RifeExePath == null)
        {
            string? inPath = AssetPaths.FindExecutableInPath("rife-ncnn-vulkan");
            if (!string.IsNullOrEmpty(inPath))
            {
                RifeExePath = inPath;
                RifeModelsDir = Path.GetDirectoryName(inPath);
            }
        }
    }

    public bool IsRealEsrganAvailable => !string.IsNullOrEmpty(RealEsrganExePath) && File.Exists(RealEsrganExePath);
    public bool IsRifeAvailable => !string.IsNullOrEmpty(RifeExePath) && File.Exists(RifeExePath);

    public async Task RunRealEsrganAsync(
        string inputPath,
        string outputPath,
        string modelName,
        int scale,
        int tileSize = 1024,
        int gpuId = 0,
        IProgress<double>? progress = null,
        Action<string>? logCallback = null,
        CancellationToken cancellationToken = default)
    {
        if (!IsRealEsrganAvailable)
            throw new FileNotFoundException("Executável 'realesrgan-ncnn-vulkan.exe' não foi encontrado.");

        var argsBuilder = new StringBuilder();
        argsBuilder.Append($"-i \"{inputPath}\" -o \"{outputPath}\" -s {scale} -n {modelName} -t {tileSize} -g {gpuId} -j 2:2:2");

        if (!string.IsNullOrEmpty(RealEsrganModelsDir) && Directory.Exists(RealEsrganModelsDir))
        {
            argsBuilder.Append($" -m \"{RealEsrganModelsDir}\"");
        }

        await RunProcessAsync(
            RealEsrganExePath!,
            argsBuilder.ToString(),
            Path.GetDirectoryName(RealEsrganExePath)!,
            progress,
            logCallback,
            cancellationToken).ConfigureAwait(false);
    }

    public async Task RunRifeInterpolationAsync(
        string inputFolder,
        string outputFolder,
        int? targetFrameCount = null,
        string modelName = "rife-v4",
        int gpuId = 0,
        IProgress<double>? progress = null,
        Action<string>? logCallback = null,
        CancellationToken cancellationToken = default)
    {
        if (!IsRifeAvailable)
            throw new FileNotFoundException("Executável 'rife-ncnn-vulkan.exe' não foi encontrado.");

        Directory.CreateDirectory(outputFolder);

        var argsBuilder = new StringBuilder();
        argsBuilder.Append($"-i \"{inputFolder}\" -o \"{outputFolder}\" -m {modelName} -g {gpuId} -j 2:2:2");

        if (targetFrameCount.HasValue && targetFrameCount.Value > 0)
        {
            argsBuilder.Append($" -n {targetFrameCount.Value}");
        }

        await RunProcessAsync(
            RifeExePath!,
            argsBuilder.ToString(),
            Path.GetDirectoryName(RifeExePath)!,
            progress,
            logCallback,
            cancellationToken).ConfigureAwait(false);
    }

    private static async Task RunProcessAsync(
        string exePath,
        string arguments,
        string workingDir,
        IProgress<double>? progress,
        Action<string>? logCallback,
        CancellationToken cancellationToken)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = exePath,
            Arguments = arguments,
            WorkingDirectory = workingDir,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        using var process = new Process { StartInfo = startInfo };
        if (!process.Start())
            throw new InvalidOperationException($"Falha ao iniciar processo: {exePath}");

        using var reg = cancellationToken.Register(() =>
        {
            try
            {
                if (!process.HasExited)
                    process.Kill(entireProcessTree: true);
            }
            catch { }
        });

        void HandleOutputLine(string? line)
        {
            if (string.IsNullOrWhiteSpace(line)) return;
            logCallback?.Invoke(line);

            var match = ProgressRegex.Match(line);
            if (match.Success && double.TryParse(match.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out double pct))
            {
                progress?.Report(Math.Clamp(pct / 100.0, 0.0, 1.0));
            }
        }

        Task stdoutTask = Task.Run(async () =>
        {
            string? line;
            while ((line = await process.StandardOutput.ReadLineAsync(cancellationToken).ConfigureAwait(false)) != null)
                HandleOutputLine(line);
        }, cancellationToken);

        Task stderrTask = Task.Run(async () =>
        {
            string? line;
            while ((line = await process.StandardError.ReadLineAsync(cancellationToken).ConfigureAwait(false)) != null)
                HandleOutputLine(line);
        }, cancellationToken);

        await Task.WhenAll(stdoutTask, stderrTask).ConfigureAwait(false);
        await process.WaitForExitAsync(cancellationToken).ConfigureAwait(false);

        if (process.ExitCode != 0 && !cancellationToken.IsCancellationRequested)
        {
            throw new InvalidOperationException($"Processo '{Path.GetFileName(exePath)}' encerrou com código de erro {process.ExitCode}.");
        }
    }
}
