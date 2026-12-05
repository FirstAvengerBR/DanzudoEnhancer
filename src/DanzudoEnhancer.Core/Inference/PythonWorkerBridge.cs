using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Diagnostics;

namespace DanzudoEnhancer.Core.Inference;

/// <summary>
/// Transitional Python bridge (replaced by the persistent Shared-Memory Spandrel CUDA worker in Phase 1).
/// Free of hardcoded legacy paths and pipe deadlocks.
/// </summary>
public class PythonWorkerBridge
{
    private readonly AssetPaths _paths;

    public string? PythonExePath { get; private set; }

    public PythonWorkerBridge(AssetPaths? paths = null)
    {
        _paths = paths ?? AssetPaths.Default;
        ResolvePythonPath();
    }

    public void ResolvePythonPath()
    {
        PythonExePath = null;

        string managedVenvPython = Path.Combine(_paths.PythonVenvDir, "Scripts", "python.exe");
        if (File.Exists(managedVenvPython))
        {
            PythonExePath = managedVenvPython;
            return;
        }

        string? workspaceRoot = AssetPaths.FindWorkspaceRoot();
        if (!string.IsNullOrEmpty(workspaceRoot))
        {
            string localVenv = Path.Combine(workspaceRoot, ".venv", "Scripts", "python.exe");
            if (File.Exists(localVenv))
            {
                PythonExePath = localVenv;
                return;
            }
        }

        PythonExePath = AssetPaths.FindExecutableInPath("python");
    }

    public bool IsPythonAvailable => !string.IsNullOrEmpty(PythonExePath) && File.Exists(PythonExePath);

    public async Task<bool> RunFaceRestoreScriptAsync(
        string inputImagePath,
        string outputImagePath,
        double strength,
        CancellationToken cancellationToken = default)
    {
        if (!IsPythonAvailable)
            return false;

        string? modelPath = _paths.FindModelFile("face", "GFPGANv1.4.pth", "codeformer.pth");
        if (string.IsNullOrEmpty(modelPath) || !File.Exists(modelPath))
        {
            LoggerService.Instance.LogWarning("Modelo de restauração facial (GFPGANv1.4 / CodeFormer) ainda não instalado na pasta de modelos.");
            return false;
        }

        // Arguments passed safely via ProcessStartInfo.ArgumentList (zero code injection)
        const string scriptContent = @"
import sys, cv2
from pathlib import Path
from gfpgan import GFPGANer

in_path, out_path, model_path, strength_str = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
weight = max(0.0, min(1.0, float(strength_str)))
img = cv2.imread(in_path, cv2.IMREAD_COLOR)
if img is None:
    sys.exit(2)
restorer = GFPGANer(model_path=model_path, upscale=1, arch='clean', channel_multiplier=2, bg_upsampler=None)
_, _, restored = restorer.enhance(img, has_aligned=False, only_center_face=False, paste_back=True, weight=weight)
if restored is None:
    sys.exit(3)
cv2.imwrite(out_path, restored)
";

        string tempScript = Path.Combine(Path.GetTempPath(), $"danzudo_face_{Guid.NewGuid():N}.py");
        await File.WriteAllTextAsync(tempScript, scriptContent, cancellationToken).ConfigureAwait(false);

        try
        {
            var startInfo = new ProcessStartInfo
            {
                FileName = PythonExePath!,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            startInfo.ArgumentList.Add(tempScript);
            startInfo.ArgumentList.Add(inputImagePath);
            startInfo.ArgumentList.Add(outputImagePath);
            startInfo.ArgumentList.Add(modelPath);
            startInfo.ArgumentList.Add(strength.ToString("0.00", CultureInfo.InvariantCulture));

            using var proc = new Process { StartInfo = startInfo };
            if (!proc.Start())
                return false;

            using var reg = cancellationToken.Register(() =>
            {
                try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch { }
            });

            Task<string> outTask = proc.StandardOutput.ReadToEndAsync(cancellationToken);
            Task<string> errTask = proc.StandardError.ReadToEndAsync(cancellationToken);

            await Task.WhenAll(outTask, errTask).ConfigureAwait(false);
            await proc.WaitForExitAsync(cancellationToken).ConfigureAwait(false);

            if (proc.ExitCode != 0 && !string.IsNullOrWhiteSpace(errTask.Result))
            {
                LoggerService.Instance.LogWarning($"Restauração facial Python falhou (código {proc.ExitCode}): {errTask.Result.Trim()}");
            }

            return proc.ExitCode == 0 && File.Exists(outputImagePath);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogWarning($"Erro ao executar restauração facial Python: {ex.Message}");
            return false;
        }
        finally
        {
            try { if (File.Exists(tempScript)) File.Delete(tempScript); } catch { }
        }
    }
}
