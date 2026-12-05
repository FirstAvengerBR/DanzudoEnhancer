using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;

namespace DanzudoEnhancer.Core.Configuration;

/// <summary>
/// Centralizes all model, tool, cache, and configuration paths without hardcoded drive locations.
/// </summary>
public class AssetPaths
{
    private static readonly Lazy<AssetPaths> _default = new(() => new AssetPaths());
    public static AssetPaths Default => _default.Value;

    public string AssetsRoot { get; }

    public string ModelsDir => Path.Combine(AssetsRoot, "models");
    public string UpscaleModelsDir => Path.Combine(ModelsDir, "upscale");
    public string Restore1xModelsDir => Path.Combine(ModelsDir, "restore_1x");
    public string FaceModelsDir => Path.Combine(ModelsDir, "face");
    public string DepthModelsDir => Path.Combine(ModelsDir, "depth");
    public string SubjectModelsDir => Path.Combine(ModelsDir, "subject");
    public string RifeModelsDir => Path.Combine(ModelsDir, "rife");
    public string DiffusionVsrModelsDir => Path.Combine(ModelsDir, "diffusion_vsr");
    public string TensorRtCacheDir => Path.Combine(AssetsRoot, "cache", "tensorrt");
    public string ToolsDir => Path.Combine(AssetsRoot, "tools");
    public string PythonVenvDir => Path.Combine(AssetsRoot, "runtime", "python-venv");
    public string LogsDir => Path.Combine(AssetsRoot, "logs");
    public string SettingsFilePath => Path.Combine(AssetsRoot, "settings.json");
    public string UserPresetsFilePath => Path.Combine(AssetsRoot, "user_presets.json");

    public AssetPaths(string? customRoot = null)
    {
        AssetsRoot = ResolveAssetsRoot(customRoot);
    }

    private static string ResolveAssetsRoot(string? customRoot)
    {
        if (!string.IsNullOrWhiteSpace(customRoot))
            return Path.GetFullPath(customRoot);

        string? envRoot = Environment.GetEnvironmentVariable("DANZUDO_ASSETS_DIR");
        if (!string.IsNullOrWhiteSpace(envRoot))
            return Path.GetFullPath(envRoot);

        string portableAssets = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "assets");
        if (Directory.Exists(portableAssets))
            return portableAssets;

        string? repoRoot = FindWorkspaceRoot();
        if (!string.IsNullOrEmpty(repoRoot))
        {
            string repoAssets = Path.Combine(repoRoot, "assets");
            if (Directory.Exists(repoAssets))
                return repoAssets;
        }

        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (!string.IsNullOrWhiteSpace(localAppData))
            return Path.Combine(localAppData, "DanzudoEnhancer");

        return Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "assets");
    }

    /// <summary>
    /// Creates managed asset directories on demand (never creates user media output folders).
    /// </summary>
    public void EnsureDirectories()
    {
        Directory.CreateDirectory(AssetsRoot);
        Directory.CreateDirectory(ModelsDir);
        Directory.CreateDirectory(UpscaleModelsDir);
        Directory.CreateDirectory(Restore1xModelsDir);
        Directory.CreateDirectory(FaceModelsDir);
        Directory.CreateDirectory(DepthModelsDir);
        Directory.CreateDirectory(SubjectModelsDir);
        Directory.CreateDirectory(RifeModelsDir);
        Directory.CreateDirectory(DiffusionVsrModelsDir);
        Directory.CreateDirectory(TensorRtCacheDir);
        Directory.CreateDirectory(ToolsDir);
        Directory.CreateDirectory(LogsDir);
    }

    /// <summary>
    /// Searches system PATH for an executable name (adding .exe on Windows when needed).
    /// </summary>
    public static string? FindExecutableInPath(string exeName) =>
        FindAllExecutablesInPath(exeName).FirstOrDefault();

    /// <summary>
    /// Returns all unique occurrences of an executable found across PATH.
    /// </summary>
    public static IReadOnlyList<string> FindAllExecutablesInPath(string exeName)
    {
        var results = new List<string>();
        if (string.IsNullOrWhiteSpace(exeName))
            return results;

        if (Path.IsPathRooted(exeName) && File.Exists(exeName))
        {
            results.Add(exeName);
            return results;
        }

        bool isWindows = RuntimeInformation.IsOSPlatform(OSPlatform.Windows);
        var candidates = new List<string> { exeName };
        if (isWindows && !exeName.EndsWith(".exe", StringComparison.OrdinalIgnoreCase))
        {
            candidates.Add(exeName + ".exe");
        }

        string? pathEnv = Environment.GetEnvironmentVariable("PATH");
        if (string.IsNullOrWhiteSpace(pathEnv))
            return results;

        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string rawDir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            string dir = rawDir.Trim().Trim('"');
            if (string.IsNullOrWhiteSpace(dir)) continue;

            foreach (string candidate in candidates)
            {
                try
                {
                    string fullPath = Path.Combine(dir, candidate);
                    if (File.Exists(fullPath) && seen.Add(fullPath))
                        results.Add(fullPath);
                }
                catch
                {
                    // Ignore invalid path entries in PATH
                }
            }
        }

        return results;
    }

    /// <summary>
    /// Searches managed model directories, local BaseDirectory, and repository weight folders for a model file.
    /// </summary>
    public string? FindModelFile(string subFolder, params string[] candidateFileNames)
    {
        if (candidateFileNames == null || candidateFileNames.Length == 0)
            return null;

        var searchDirs = new List<string>
        {
            Path.Combine(ModelsDir, subFolder),
            ModelsDir,
            Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "models", subFolder),
            Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "models"),
            Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "gfpgan", "weights"),
        };

        string? workspaceRoot = FindWorkspaceRoot();
        if (!string.IsNullOrEmpty(workspaceRoot))
        {
            searchDirs.Add(Path.Combine(workspaceRoot, "models", subFolder));
            searchDirs.Add(Path.Combine(workspaceRoot, "models"));
            searchDirs.Add(Path.Combine(workspaceRoot, "gfpgan", "weights"));
        }

        foreach (string dir in searchDirs.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (!Directory.Exists(dir)) continue;

            foreach (string fileName in candidateFileNames)
            {
                if (string.IsNullOrWhiteSpace(fileName)) continue;
                string full = Path.Combine(dir, fileName);
                if (File.Exists(full))
                    return full;
            }
        }

        return null;
    }

    /// <summary>
    /// Returns candidate tool directories (managed ToolsDir, app base, and repo tools).
    /// </summary>
    public IReadOnlyList<string> GetToolSearchRoots()
    {
        var roots = new List<string>
        {
            ToolsDir,
            Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "tools"),
            AppDomain.CurrentDomain.BaseDirectory,
        };

        string? workspaceRoot = FindWorkspaceRoot();
        if (!string.IsNullOrEmpty(workspaceRoot))
        {
            roots.Add(Path.Combine(workspaceRoot, "tools"));
        }

        return roots.Distinct(StringComparer.OrdinalIgnoreCase).ToList();
    }

    public static string? FindWorkspaceRoot()
    {
        return WalkUpForWorkspaceRoot(AppDomain.CurrentDomain.BaseDirectory)
            ?? WalkUpForWorkspaceRoot(Environment.CurrentDirectory);
    }

    private static string? WalkUpForWorkspaceRoot(string? startDir)
    {
        if (string.IsNullOrWhiteSpace(startDir))
            return null;

        string? dir = Path.TrimEndingDirectorySeparator(startDir);
        for (int i = 0; i < 10 && !string.IsNullOrEmpty(dir); i++)
        {
            if (File.Exists(Path.Combine(dir, "DanzudoEnhancerV2.slnx")) ||
                File.Exists(Path.Combine(dir, "DanzudoEnhancer.slnx")) ||
                Directory.Exists(Path.Combine(dir, ".venv")) ||
                Directory.Exists(Path.Combine(dir, "gfpgan")))
            {
                return dir;
            }

            dir = Directory.GetParent(dir)?.FullName;
        }

        return null;
    }
}
