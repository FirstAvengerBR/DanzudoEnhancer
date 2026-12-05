using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Filters;
using DanzudoEnhancer.Core.Inference.Contracts;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Inference;

public record DetectedFaceBox(double X, double Y, double Width, double Height, double Score);

/// <summary>
/// Pre-allocated Windows Named Shared Memory pair reused across all frames of a video stream
/// to avoid per-frame kernel handle allocation overhead.
/// </summary>
public sealed class SpandrelVideoFrameSession : IDisposable
{
    public string InShmName { get; }
    public string OutShmName { get; }
    public int InWidth { get; }
    public int InHeight { get; }
    public int OutWidth { get; }
    public int OutHeight { get; }
    internal MemoryMappedFile InMmf { get; }
    internal MemoryMappedFile OutMmf { get; }
    private bool _disposed;

    internal SpandrelVideoFrameSession(int inWidth, int inHeight, int outWidth, int outHeight)
    {
        InWidth = inWidth;
        InHeight = inHeight;
        OutWidth = outWidth;
        OutHeight = outHeight;

        long inBytes = (long)inWidth * inHeight * 3;
        long outBytes = (long)outWidth * outHeight * 3;
        InShmName = $"danzudo_vin_{Guid.NewGuid():N}";
        OutShmName = $"danzudo_vout_{Guid.NewGuid():N}";

        InMmf = MemoryMappedFile.CreateNew(InShmName, inBytes, MemoryMappedFileAccess.ReadWrite);
        try
        {
            OutMmf = MemoryMappedFile.CreateNew(OutShmName, outBytes, MemoryMappedFileAccess.ReadWrite);
        }
        catch
        {
            InMmf.Dispose();
            throw;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        InMmf.Dispose();
        OutMmf.Dispose();
    }
}

/// <summary>
/// Persistent PyTorch CUDA + Spandrel inference engine communicating via Windows Named Shared Memory
/// and JSON-Lines over stdin/stdout (zero temp PNG disk I/O, resident VRAM LRU cache).
/// </summary>
public sealed class SpandrelCudaEngine : IUpscalerEngine, IRestoration1xEngine, IDisposable
{
    private readonly AssetPaths _paths;
    private readonly SettingsService? _settingsService;
    private readonly SemaphoreSlim _ioLock = new(1, 1);

    private string? _resolvedPythonExe;
    private bool _pythonProbed;
    private Process? _workerProcess;
    private Task? _stderrDrainTask;
    private int _nextRequestId;
    private bool _disposed;

    public WorkerStatusInfo LastStatus { get; private set; } = WorkerStatusInfo.Unavailable("Não inicializado");

    public bool IsAvailable => !string.IsNullOrEmpty(ResolveBestPythonPath()) && !string.IsNullOrEmpty(ResolveWorkerScriptPath());
    public string BackendName => LastStatus.CudaAvailable
        ? $"CUDA ({LastStatus.DeviceName} • PyTorch {LastStatus.TorchVersion} • Spandrel)"
        : "PyTorch Spandrel";

    public SpandrelCudaEngine(AssetPaths? paths = null, SettingsService? settingsService = null)
    {
        _paths = paths ?? AssetPaths.Default;
        _settingsService = settingsService;
    }

    public string? ResolveWorkerScriptPath()
    {
        string[] candidates =
        {
            Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "Inference", "SpandrelWorker", "spandrel_worker.py"),
            Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "spandrel_worker.py")
        };

        foreach (string c in candidates)
        {
            if (File.Exists(c)) return c;
        }

        string? ws = AssetPaths.FindWorkspaceRoot();
        if (!string.IsNullOrEmpty(ws))
        {
            string srcScript = Path.Combine(ws, "src", "DanzudoEnhancer.Core", "Inference", "SpandrelWorker", "spandrel_worker.py");
            if (File.Exists(srcScript)) return srcScript;
        }

        return null;
    }

    public string? ResolveBestPythonPath()
    {
        if (_pythonProbed) return _resolvedPythonExe;
        _pythonProbed = true;

        var candidates = new List<string>();
        string managedVenv = Path.Combine(_paths.PythonVenvDir, "Scripts", "python.exe");
        if (File.Exists(managedVenv)) candidates.Add(managedVenv);

        string? ws = AssetPaths.FindWorkspaceRoot();
        if (!string.IsNullOrEmpty(ws))
        {
            string wsVenv = Path.Combine(ws, ".venv", "Scripts", "python.exe");
            if (File.Exists(wsVenv)) candidates.Add(wsVenv);
        }

        candidates.AddRange(AssetPaths.FindAllExecutablesInPath("python"));

        string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (!string.IsNullOrEmpty(userProfile))
        {
            foreach (string rel in new[] { @"anaconda3\python.exe", @"miniconda3\python.exe", @"miniforge3\python.exe" })
            {
                string full = Path.Combine(userProfile, rel);
                if (File.Exists(full)) candidates.Add(full);
            }
        }

        string? cpuFallbackPython = null;
        foreach (string py in candidates.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (!File.Exists(py)) continue;
            // Skip Windows Store alias stub
            if (py.Contains("WindowsApps", StringComparison.OrdinalIgnoreCase)) continue;

            var probe = ProbePythonForSpandrel(py);
            if (probe.HasSpandrelAndTorch)
            {
                if (probe.HasCuda)
                {
                    _resolvedPythonExe = py;
                    return _resolvedPythonExe;
                }
                cpuFallbackPython ??= py;
            }
        }

        _resolvedPythonExe = cpuFallbackPython;
        return _resolvedPythonExe;
    }

    private static readonly object _probeLock = new();
    private static readonly Dictionary<string, (bool HasSpandrelAndTorch, bool HasCuda)> _probeCache =
        new(StringComparer.OrdinalIgnoreCase);

    private static (bool HasSpandrelAndTorch, bool HasCuda) ProbePythonForSpandrel(string pythonExe)
    {
        lock (_probeLock)
        {
            if (_probeCache.TryGetValue(pythonExe, out var cached))
                return cached;

            var probed = ProbePythonForSpandrelUncached(pythonExe);
            _probeCache[pythonExe] = probed;
            return probed;
        }
    }

    private static (bool HasSpandrelAndTorch, bool HasCuda) ProbePythonForSpandrelUncached(string pythonExe)
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = pythonExe,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            psi.ArgumentList.Add("-c");
            psi.ArgumentList.Add(
                "import torch, spandrel, cv2; " +
                "ok = False\n" +
                "if torch.cuda.is_available():\n" +
                "    try:\n" +
                "        _ = torch.backends.cudnn.version()\n" +
                "        x = torch.zeros(1, 3, 16, 16, device='cuda', dtype=torch.float16)\n" +
                "        w = torch.zeros(4, 3, 3, 3, device='cuda', dtype=torch.float16)\n" +
                "        _ = torch.nn.functional.conv2d(x, w, padding=1)\n" +
                "        torch.cuda.synchronize()\n" +
                "        ok = True\n" +
                "    except Exception:\n" +
                "        ok = False\n" +
                "print('CUDA=1' if ok else 'CUDA=0')");

            using var proc = new Process { StartInfo = psi };
            if (!proc.Start()) return (false, false);

            var outTask = Task.Run(() => proc.StandardOutput.ReadToEnd());
            var errTask = Task.Run(() => proc.StandardError.ReadToEnd());
            if (!proc.WaitForExit(30000))
            {
                try { proc.Kill(entireProcessTree: true); } catch { }
                return (false, false);
            }

            string output = outTask.Wait(2000) ? outTask.Result : "";
            _ = errTask.Wait(1000);
            if (proc.ExitCode == 0)
            {
                return (true, output.Contains("CUDA=1", StringComparison.Ordinal));
            }
        }
        catch { }

        return (false, false);
    }

    public async Task<WorkerStatusInfo> GetStatusAsync(CancellationToken cancellationToken = default)
    {
        await _ioLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await EnsureStartedLockedAsync(cancellationToken).ConfigureAwait(false);
            return LastStatus;
        }
        catch (Exception ex)
        {
            LastStatus = WorkerStatusInfo.Unavailable(ex.Message);
            return LastStatus;
        }
        finally
        {
            _ioLock.Release();
        }
    }

    public async Task<Mat> EchoSharedMemoryAsync(Mat inputBgr, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Mat bgr = FilterMatHelper.EnsureBgr8(inputBgr, out bool disposeBgr);

        await _ioLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await EnsureStartedLockedAsync(cancellationToken).ConfigureAwait(false);

            int w = bgr.Width;
            int h = bgr.Height;
            long byteLen = (long)w * h * 3;

            string inName = $"danzudo_in_{Guid.NewGuid():N}";
            string outName = $"danzudo_out_{Guid.NewGuid():N}";

            using var inMmf = MemoryMappedFile.CreateNew(inName, byteLen, MemoryMappedFileAccess.ReadWrite);
            using var outMmf = MemoryMappedFile.CreateNew(outName, byteLen, MemoryMappedFileAccess.ReadWrite);

            CopyMatToMmf(bgr, inMmf);

            int reqId = Interlocked.Increment(ref _nextRequestId);
            var req = new
            {
                id = reqId,
                cmd = "echo_shm",
                in_shm = inName,
                out_shm = outName,
                width = w,
                height = h
            };

            using var resp = await SendRequestLockedAsync(reqId, req, null, cancellationToken).ConfigureAwait(false);
            EnsureOkResponse(resp.RootElement);

            return CopyMmfToMat(outMmf, w, h);
        }
        finally
        {
            _ioLock.Release();
            if (disposeBgr) bgr.Dispose();
        }
    }

    public Task<Mat> UpscaleAsync(
        Mat inputBgr,
        string modelPath,
        int targetScale,
        int tileSize = 1024,
        int tileOverlap = 32,
        string precision = "auto",
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default) =>
        RunSpandrelInternalAsync(inputBgr, modelPath, Math.Max(1, targetScale), tileSize, tileOverlap, precision, "area", 4.5, progress, cancellationToken);

    public Task<Mat> UpscaleAsync(
        Mat inputBgr,
        string modelPath,
        int targetScale,
        int tileSize,
        int tileOverlap,
        string precision,
        string downscaleFilter,
        double cudaEmptyCacheGb,
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default) =>
        RunSpandrelInternalAsync(
            inputBgr,
            modelPath,
            Math.Max(1, targetScale),
            tileSize,
            tileOverlap,
            precision,
            string.IsNullOrWhiteSpace(downscaleFilter) ? "area" : downscaleFilter,
            cudaEmptyCacheGb,
            progress,
            cancellationToken);

    public async Task<(Mat OutBgr, Mat OutAlpha)> UpscaleRgbaAsync(
        Mat inputBgr,
        Mat inputAlpha,
        string rgbModelPath,
        string? alphaModelPath,
        int targetScale,
        int tileSize = 0,
        int tileOverlap = 32,
        string precision = "auto",
        bool preBleedRgbIntoTransparent = true,
        int cropOpaqueBboxAlignPx = 64,
        string downscaleFilter = "lanczos",
        double cudaEmptyCacheGb = 4.5,
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!File.Exists(rgbModelPath))
            throw new FileNotFoundException($"Arquivo de modelo RGB não encontrado: {rgbModelPath}");

        Mat bgr = FilterMatHelper.EnsureBgr8(inputBgr, out bool disposeBgr);
        Mat alpha8 = EnsureAlpha8(inputAlpha, bgr.Width, bgr.Height, out bool disposeAlpha);

        await _ioLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await EnsureStartedLockedAsync(cancellationToken).ConfigureAwait(false);

            int inW = bgr.Width;
            int inH = bgr.Height;
            int effectiveScale = Math.Max(1, targetScale);
            int outW = inW * effectiveScale;
            int outH = inH * effectiveScale;
            long inBytes = (long)inW * inH * 4;
            long outBytes = (long)outW * outH * 4;

            string inName = $"danzudo_rgba_in_{Guid.NewGuid():N}";
            string outName = $"danzudo_rgba_out_{Guid.NewGuid():N}";

            using var inMmf = MemoryMappedFile.CreateNew(inName, inBytes, MemoryMappedFileAccess.ReadWrite);
            using var outMmf = MemoryMappedFile.CreateNew(outName, outBytes, MemoryMappedFileAccess.ReadWrite);

            CopyBgrAlphaToMmf(bgr, alpha8, inMmf);

            double maxVramGb = _settingsService?.Current.MaxVramBudgetGb ?? 10.0;
            int reqId = Interlocked.Increment(ref _nextRequestId);
            var req = new
            {
                id = reqId,
                cmd = "infer_spandrel_rgba",
                model_path = rgbModelPath,
                alpha_model_path = !string.IsNullOrWhiteSpace(alphaModelPath) && File.Exists(alphaModelPath) ? alphaModelPath : "",
                in_shm = inName,
                out_shm = outName,
                width = inW,
                height = inH,
                target_scale = effectiveScale,
                tile_size = tileSize,
                tile_overlap = tileOverlap,
                precision = string.IsNullOrWhiteSpace(precision) ? "auto" : precision,
                max_vram_gb = maxVramGb,
                rgba_pre_bleed = preBleedRgbIntoTransparent,
                crop_opaque_bbox_align = Math.Max(0, cropOpaqueBboxAlignPx),
                downscale_filter = string.IsNullOrWhiteSpace(downscaleFilter) ? "lanczos" : downscaleFilter,
                cuda_empty_cache_gb = cudaEmptyCacheGb,
                fallback_fp32_on_nonfinite = true
            };

            using var resp = await SendRequestLockedAsync(reqId, req, progress, cancellationToken).ConfigureAwait(false);
            var root = resp.RootElement;
            EnsureOkResponse(root);

            double elapsedMs = root.TryGetProperty("elapsed_ms", out var em) ? em.GetDouble() : 0;
            string dtypeUsed = root.TryGetProperty("dtype", out var dt) ? dt.GetString() ?? "" : "";
            double vramMb = root.TryGetProperty("vram_allocated_mb", out var vm) ? vm.GetDouble() : 0;
            bool usedAlpha = root.TryGetProperty("used_alpha_model", out var ua) && ua.GetBoolean();
            LoggerService.Instance.LogInfo(
                $"[Spandrel CUDA RGBA] {Path.GetFileName(rgbModelPath)} + Alfa={(usedAlpha ? Path.GetFileName(alphaModelPath) : "Lanczos")} ({inW}x{inH} → {outW}x{outH}) em {elapsedMs:0.0} ms [{dtypeUsed} | VRAM {vramMb:0} MB]");

            return CopyMmfToBgrAlpha(outMmf, outW, outH);
        }
        finally
        {
            _ioLock.Release();
            if (disposeBgr) bgr.Dispose();
            if (disposeAlpha) alpha8.Dispose();
        }
    }

    public Task<Mat> Restore1xAsync(
        Mat inputBgr,
        string modelPath,
        int tileSize = 1024,
        int tileOverlap = 32,
        string precision = "auto",
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default) =>
        RunSpandrelInternalAsync(inputBgr, modelPath, 1, tileSize, tileOverlap, precision, "area", 4.5, progress, cancellationToken);

    public async Task<Mat> RestoreFaceCropAsync(
        Mat faceCropBgr,
        string modelPath,
        double strength = 0.7,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Mat bgr = FilterMatHelper.EnsureBgr8(faceCropBgr, out bool disposeBgr);

        await _ioLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await EnsureStartedLockedAsync(cancellationToken).ConfigureAwait(false);

            int w = bgr.Width;
            int h = bgr.Height;
            long byteLen = (long)w * h * 3;
            string inName = $"danzudo_fin_{Guid.NewGuid():N}";
            string outName = $"danzudo_fout_{Guid.NewGuid():N}";

            using var inMmf = MemoryMappedFile.CreateNew(inName, byteLen, MemoryMappedFileAccess.ReadWrite);
            using var outMmf = MemoryMappedFile.CreateNew(outName, byteLen, MemoryMappedFileAccess.ReadWrite);

            CopyMatToMmf(bgr, inMmf);

            int reqId = Interlocked.Increment(ref _nextRequestId);
            var req = new
            {
                id = reqId,
                cmd = "infer_face_crop",
                model_path = modelPath,
                in_shm = inName,
                out_shm = outName,
                width = w,
                height = h,
                strength = Math.Clamp(strength, 0.0, 1.0)
            };

            using var resp = await SendRequestLockedAsync(reqId, req, null, cancellationToken).ConfigureAwait(false);
            EnsureOkResponse(resp.RootElement);

            return CopyMmfToMat(outMmf, w, h);
        }
        finally
        {
            _ioLock.Release();
            if (disposeBgr) bgr.Dispose();
        }
    }

    public async Task<IReadOnlyList<DetectedFaceBox>> DetectFacesAsync(
        Mat inputBgr,
        string detectorModelPath,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!File.Exists(detectorModelPath))
            return Array.Empty<DetectedFaceBox>();

        Mat bgr = FilterMatHelper.EnsureBgr8(inputBgr, out bool disposeBgr);
        await _ioLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await EnsureStartedLockedAsync(cancellationToken).ConfigureAwait(false);

            int w = bgr.Width;
            int h = bgr.Height;
            long byteLen = (long)w * h * 3;
            string inName = $"danzudo_fdin_{Guid.NewGuid():N}";

            using var inMmf = MemoryMappedFile.CreateNew(inName, byteLen, MemoryMappedFileAccess.ReadWrite);
            CopyMatToMmf(bgr, inMmf);

            int reqId = Interlocked.Increment(ref _nextRequestId);
            var req = new
            {
                id = reqId,
                cmd = "detect_faces",
                detector_path = detectorModelPath,
                in_shm = inName,
                width = w,
                height = h
            };

            using var resp = await SendRequestLockedAsync(reqId, req, null, cancellationToken).ConfigureAwait(false);
            EnsureOkResponse(resp.RootElement);

            var list = new List<DetectedFaceBox>();
            if (resp.RootElement.TryGetProperty("faces", out var facesProp))
            {
                foreach (var f in facesProp.EnumerateArray())
                {
                    list.Add(new DetectedFaceBox(
                        f.GetProperty("x").GetDouble(),
                        f.GetProperty("y").GetDouble(),
                        f.GetProperty("w").GetDouble(),
                        f.GetProperty("h").GetDouble(),
                        f.GetProperty("score").GetDouble()));
                }
            }

            return list;
        }
        finally
        {
            _ioLock.Release();
            if (disposeBgr) bgr.Dispose();
        }
    }

    public async Task<(Mat Result, int FacesRestored)> RestoreFacesFullAsync(
        Mat inputBgr,
        string faceModelPath,
        string detectorModelPath,
        double strength = 0.65,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Mat bgr = FilterMatHelper.EnsureBgr8(inputBgr, out bool disposeBgr);

        await _ioLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await EnsureStartedLockedAsync(cancellationToken).ConfigureAwait(false);

            int w = bgr.Width;
            int h = bgr.Height;
            long byteLen = (long)w * h * 3;
            string inName = $"danzudo_frin_{Guid.NewGuid():N}";
            string outName = $"danzudo_frout_{Guid.NewGuid():N}";

            using var inMmf = MemoryMappedFile.CreateNew(inName, byteLen, MemoryMappedFileAccess.ReadWrite);
            using var outMmf = MemoryMappedFile.CreateNew(outName, byteLen, MemoryMappedFileAccess.ReadWrite);
            CopyMatToMmf(bgr, inMmf);

            int reqId = Interlocked.Increment(ref _nextRequestId);
            var req = new
            {
                id = reqId,
                cmd = "restore_faces_full",
                face_model_path = faceModelPath,
                detector_path = detectorModelPath,
                in_shm = inName,
                out_shm = outName,
                width = w,
                height = h,
                strength = Math.Clamp(strength, 0.0, 1.0)
            };

            using var resp = await SendRequestLockedAsync(reqId, req, null, cancellationToken).ConfigureAwait(false);
            EnsureOkResponse(resp.RootElement);

            int faces = resp.RootElement.TryGetProperty("faces_restored", out var fr) ? fr.GetInt32() : 0;
            double ms = resp.RootElement.TryGetProperty("elapsed_ms", out var em) ? em.GetDouble() : 0;
            LoggerService.Instance.LogInfo($"[Restauração Facial CUDA] {faces} rosto(s) restaurado(s) em {ms:0.0} ms.");

            return (CopyMmfToMat(outMmf, w, h), faces);
        }
        finally
        {
            _ioLock.Release();
            if (disposeBgr) bgr.Dispose();
        }
    }

    public SpandrelVideoFrameSession CreateVideoFrameSession(int inWidth, int inHeight, int outWidth, int outHeight)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new SpandrelVideoFrameSession(inWidth, inHeight, outWidth, outHeight);
    }

    public async Task<Mat> UpscaleFrameWithSessionAsync(
        SpandrelVideoFrameSession session,
        Mat inputBgr,
        string modelPath,
        int targetScale,
        int tileSize = 1024,
        int tileOverlap = 32,
        string precision = "auto",
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Arquivo de modelo não encontrado: {modelPath}");
        if (inputBgr.Width != session.InWidth || inputBgr.Height != session.InHeight)
            throw new ArgumentException($"Dimensões do quadro ({inputBgr.Width}x{inputBgr.Height}) diferem da sessão ({session.InWidth}x{session.InHeight}).");

        Mat bgr = FilterMatHelper.EnsureBgr8(inputBgr, out bool disposeBgr);
        await _ioLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await EnsureStartedLockedAsync(cancellationToken).ConfigureAwait(false);

            CopyMatToMmf(bgr, session.InMmf);

            double maxVramGb = _settingsService?.Current.MaxVramBudgetGb ?? 10.0;
            int reqId = Interlocked.Increment(ref _nextRequestId);
            var req = new
            {
                id = reqId,
                cmd = "infer_spandrel",
                model_path = modelPath,
                in_shm = session.InShmName,
                out_shm = session.OutShmName,
                width = session.InWidth,
                height = session.InHeight,
                target_scale = Math.Max(1, targetScale),
                tile_size = tileSize,
                tile_overlap = tileOverlap,
                precision = string.IsNullOrWhiteSpace(precision) ? "auto" : precision,
                max_vram_gb = maxVramGb,
                emit_progress = false
            };

            using var resp = await SendRequestLockedAsync(reqId, req, null, cancellationToken).ConfigureAwait(false);
            EnsureOkResponse(resp.RootElement);

            return CopyMmfToMat(session.OutMmf, session.OutWidth, session.OutHeight);
        }
        finally
        {
            _ioLock.Release();
            if (disposeBgr) bgr.Dispose();
        }
    }

    public async Task<List<Mat>> InterpolateRifeBatchAsync(
        Mat frame0Bgr,
        Mat frame1Bgr,
        string modelPath,
        IReadOnlyList<double> timesteps,
        string precision = "auto",
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Arquivo de modelo RIFE não encontrado: {modelPath}");
        if (timesteps == null || timesteps.Count == 0)
            return new List<Mat>();
        if (frame0Bgr.Width != frame1Bgr.Width || frame0Bgr.Height != frame1Bgr.Height)
            throw new ArgumentException("Os dois quadros para interpolação RIFE precisam ter as mesmas dimensões.");

        Mat bgr0 = FilterMatHelper.EnsureBgr8(frame0Bgr, out bool dispose0);
        Mat bgr1 = FilterMatHelper.EnsureBgr8(frame1Bgr, out bool dispose1);

        await _ioLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await EnsureStartedLockedAsync(cancellationToken).ConfigureAwait(false);

            int w = bgr0.Width;
            int h = bgr0.Height;
            long frameBytes = (long)w * h * 3;
            long outTotalBytes = frameBytes * timesteps.Count;

            string inName0 = $"danzudo_r0_{Guid.NewGuid():N}";
            string inName1 = $"danzudo_r1_{Guid.NewGuid():N}";
            string outName = $"danzudo_ro_{Guid.NewGuid():N}";

            using var inMmf0 = MemoryMappedFile.CreateNew(inName0, frameBytes, MemoryMappedFileAccess.ReadWrite);
            using var inMmf1 = MemoryMappedFile.CreateNew(inName1, frameBytes, MemoryMappedFileAccess.ReadWrite);
            using var outMmf = MemoryMappedFile.CreateNew(outName, outTotalBytes, MemoryMappedFileAccess.ReadWrite);

            CopyMatToMmf(bgr0, inMmf0);
            CopyMatToMmf(bgr1, inMmf1);

            int reqId = Interlocked.Increment(ref _nextRequestId);
            var req = new
            {
                id = reqId,
                cmd = "interpolate_rife",
                model_path = modelPath,
                in_shm_0 = inName0,
                in_shm_1 = inName1,
                out_shm = outName,
                width = w,
                height = h,
                timesteps = timesteps,
                precision = string.IsNullOrWhiteSpace(precision) ? "auto" : precision
            };

            using var resp = await SendRequestLockedAsync(reqId, req, null, cancellationToken).ConfigureAwait(false);
            EnsureOkResponse(resp.RootElement);

            var results = new List<Mat>(timesteps.Count);
            try
            {
                for (int i = 0; i < timesteps.Count; i++)
                {
                    results.Add(CopyMmfSliceToMat(outMmf, i * frameBytes, w, h));
                }
                return results;
            }
            catch
            {
                foreach (var m in results) m.Dispose();
                throw;
            }
        }
        finally
        {
            _ioLock.Release();
            if (dispose0) bgr0.Dispose();
            if (dispose1) bgr1.Dispose();
        }
    }

    public async Task<DiffusionCapabilitiesInfo> GetDiffusionCapabilitiesAsync(CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        await _ioLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await EnsureStartedLockedAsync(cancellationToken).ConfigureAwait(false);
            double maxVramGb = _settingsService?.Current.MaxVramBudgetGb ?? 10.0;
            int reqId = Interlocked.Increment(ref _nextRequestId);
            using var resp = await SendRequestLockedAsync(
                reqId,
                new { id = reqId, cmd = "diffusion_status", max_vram_gb = maxVramGb },
                null,
                cancellationToken).ConfigureAwait(false);

            var root = resp.RootElement;
            EnsureOkResponse(root);

            return new DiffusionCapabilitiesInfo(
                CudaAvailable: root.TryGetProperty("cuda_available", out var ca) && ca.GetBoolean(),
                Bf16Supported: root.TryGetProperty("bf16_supported", out var bf) && bf.GetBoolean(),
                Fp8Supported: root.TryGetProperty("fp8_supported", out var fp8) && fp8.GetBoolean(),
                DiffusersInstalled: root.TryGetProperty("diffusers_installed", out var di) && di.GetBoolean(),
                RecommendedTileSize: root.TryGetProperty("recommended_tile_size", out var ts) ? ts.GetInt32() : 512,
                RecommendedBlockSwapLayers: root.TryGetProperty("recommended_block_swap_layers", out var bs) ? bs.GetInt32() : 12,
                VramTotalGb: root.TryGetProperty("vram_total_gb", out var vt) ? vt.GetDouble() : 0.0,
                SummaryPtBr: root.TryGetProperty("summary_ptbr", out var sum) ? sum.GetString() ?? "" : "");
        }
        catch (Exception ex)
        {
            return DiffusionCapabilitiesInfo.Unavailable(ex.Message);
        }
        finally
        {
            _ioLock.Release();
        }
    }

    public async Task UnloadModelsAsync(CancellationToken cancellationToken = default)
    {
        await _ioLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (_workerProcess == null || _workerProcess.HasExited) return;
            int reqId = Interlocked.Increment(ref _nextRequestId);
            using var resp = await SendRequestLockedAsync(reqId, new { id = reqId, cmd = "unload_all" }, null, cancellationToken).ConfigureAwait(false);
            EnsureOkResponse(resp.RootElement);
            LoggerService.Instance.LogInfo("Cache de modelos na VRAM liberado com sucesso.");
        }
        finally
        {
            _ioLock.Release();
        }
    }

    private async Task<Mat> RunSpandrelInternalAsync(
        Mat inputBgr,
        string modelPath,
        int targetScale,
        int tileSize,
        int tileOverlap,
        string precision,
        string downscaleFilter,
        double cudaEmptyCacheGb,
        IProgress<double>? progress,
        CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Arquivo de modelo não encontrado: {modelPath}");

        Mat bgr = FilterMatHelper.EnsureBgr8(inputBgr, out bool disposeBgr);

        await _ioLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await EnsureStartedLockedAsync(cancellationToken).ConfigureAwait(false);

            int inW = bgr.Width;
            int inH = bgr.Height;
            int outW = inW * targetScale;
            int outH = inH * targetScale;
            long inBytes = (long)inW * inH * 3;
            long outBytes = (long)outW * outH * 3;

            string inName = $"danzudo_in_{Guid.NewGuid():N}";
            string outName = $"danzudo_out_{Guid.NewGuid():N}";

            using var inMmf = MemoryMappedFile.CreateNew(inName, inBytes, MemoryMappedFileAccess.ReadWrite);
            using var outMmf = MemoryMappedFile.CreateNew(outName, outBytes, MemoryMappedFileAccess.ReadWrite);

            CopyMatToMmf(bgr, inMmf);

            double maxVramGb = _settingsService?.Current.MaxVramBudgetGb ?? 10.0;
            int reqId = Interlocked.Increment(ref _nextRequestId);
            var req = new
            {
                id = reqId,
                cmd = "infer_spandrel",
                model_path = modelPath,
                in_shm = inName,
                out_shm = outName,
                width = inW,
                height = inH,
                target_scale = targetScale,
                tile_size = tileSize,
                tile_overlap = tileOverlap,
                precision = string.IsNullOrWhiteSpace(precision) ? "auto" : precision,
                max_vram_gb = maxVramGb,
                downscale_filter = string.IsNullOrWhiteSpace(downscaleFilter) ? "area" : downscaleFilter,
                cuda_empty_cache_gb = cudaEmptyCacheGb,
                fallback_fp32_on_nonfinite = true
            };

            using var resp = await SendRequestLockedAsync(reqId, req, progress, cancellationToken).ConfigureAwait(false);
            var root = resp.RootElement;
            EnsureOkResponse(root);

            double elapsedMs = root.TryGetProperty("elapsed_ms", out var em) ? em.GetDouble() : 0;
            string dtypeUsed = root.TryGetProperty("dtype", out var dt) ? dt.GetString() ?? "" : "";
            double vramMb = root.TryGetProperty("vram_allocated_mb", out var vm) ? vm.GetDouble() : 0;
            LoggerService.Instance.LogInfo($"[Spandrel CUDA] {Path.GetFileName(modelPath)} ({inW}x{inH} → {outW}x{outH}) em {elapsedMs:0.0} ms [{dtypeUsed} | VRAM {vramMb:0} MB]");

            return CopyMmfToMat(outMmf, outW, outH);
        }
        finally
        {
            _ioLock.Release();
            if (disposeBgr) bgr.Dispose();
        }
    }

    private async Task EnsureStartedLockedAsync(CancellationToken cancellationToken)
    {
        if (_workerProcess != null && !_workerProcess.HasExited)
            return;

        CleanupDeadProcess();

        string? pythonExe = ResolveBestPythonPath();
        if (string.IsNullOrEmpty(pythonExe))
            throw new InvalidOperationException("Nenhum interpretador Python com PyTorch e Spandrel foi encontrado.");

        string? scriptPath = ResolveWorkerScriptPath();
        if (string.IsNullOrEmpty(scriptPath))
            throw new FileNotFoundException("Script 'spandrel_worker.py' não encontrado.");

        var psi = new ProcessStartInfo
        {
            FileName = pythonExe,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };
        psi.ArgumentList.Add("-u");
        psi.ArgumentList.Add(scriptPath);

        var proc = new Process { StartInfo = psi };
        if (!proc.Start())
            throw new InvalidOperationException("Falha ao iniciar o worker persistente Python CUDA.");

        _workerProcess = proc;

        _stderrDrainTask = Task.Run(async () =>
        {
            try
            {
                string? line;
                while ((line = await proc.StandardError.ReadLineAsync().ConfigureAwait(false)) != null)
                {
                    if (!string.IsNullOrWhiteSpace(line))
                        LoggerService.Instance.LogDebug($"[Worker Py] {line}");
                }
            }
            catch { }
        });

        int pingId = Interlocked.Increment(ref _nextRequestId);
        using var pingResp = await SendRequestLockedAsync(pingId, new { id = pingId, cmd = "ping" }, null, cancellationToken).ConfigureAwait(false);
        var root = pingResp.RootElement;
        EnsureOkResponse(root);

        LastStatus = new WorkerStatusInfo(
            IsRunning: true,
            CudaAvailable: root.TryGetProperty("cuda_available", out var ca) && ca.GetBoolean(),
            DeviceName: root.TryGetProperty("device_name", out var dn) ? dn.GetString() ?? "GPU" : "GPU",
            TorchVersion: root.TryGetProperty("torch_version", out var tv) ? tv.GetString() ?? "" : "",
            SpandrelVersion: root.TryGetProperty("spandrel_version", out var sv) ? sv.GetString() ?? "" : "",
            Bf16Supported: root.TryGetProperty("bf16_supported", out var bf) && bf.GetBoolean(),
            VramTotalMb: root.TryGetProperty("vram_total_mb", out var vt) ? vt.GetDouble() : 0,
            VramAllocatedMb: root.TryGetProperty("vram_allocated_mb", out var va) ? va.GetDouble() : 0,
            PythonExecutable: pythonExe
        );

        LoggerService.Instance.LogInfo($"Worker Spandrel CUDA iniciado: {LastStatus.DeviceName} | PyTorch {LastStatus.TorchVersion} | Spandrel {LastStatus.SpandrelVersion} | BF16: {LastStatus.Bf16Supported}");
    }

    private async Task<JsonDocument> SendRequestLockedAsync(
        int reqId,
        object payload,
        IProgress<double>? progress,
        CancellationToken cancellationToken)
    {
        if (_workerProcess == null || _workerProcess.HasExited)
            throw new InvalidOperationException("Worker Python não está em execução.");

        string jsonLine = JsonSerializer.Serialize(payload);
        await _workerProcess.StandardInput.WriteLineAsync(jsonLine.AsMemory(), cancellationToken).ConfigureAwait(false);
        await _workerProcess.StandardInput.FlushAsync(cancellationToken).ConfigureAwait(false);

        while (true)
        {
            string? line = await _workerProcess.StandardOutput.ReadLineAsync(cancellationToken).ConfigureAwait(false);
            if (line == null)
            {
                CleanupDeadProcess();
                throw new IOException("Worker Python encerrou inesperadamente durante a inferência.");
            }

            if (string.IsNullOrWhiteSpace(line))
                continue;

            var doc = JsonDocument.Parse(line);
            var root = doc.RootElement;

            if (root.TryGetProperty("event", out var evProp) &&
                string.Equals(evProp.GetString(), "progress", StringComparison.Ordinal))
            {
                if (root.TryGetProperty("progress", out var pProp))
                    progress?.Report(Math.Clamp(pProp.GetDouble(), 0.0, 1.0));
                doc.Dispose();
                continue;
            }

            if (root.TryGetProperty("id", out var idProp) && idProp.GetInt32() == reqId)
                return doc;

            doc.Dispose();
        }
    }

    private static void EnsureOkResponse(JsonElement root)
    {
        if (root.TryGetProperty("ok", out var okProp) && okProp.GetBoolean())
            return;

        string err = root.TryGetProperty("error", out var errProp)
            ? errProp.GetString() ?? "Erro desconhecido no worker Python."
            : "Resposta inválida do worker Python.";
        throw new InvalidOperationException($"Falha na inferência CUDA Spandrel: {err}");
    }

    private static Mat EnsureAlpha8(Mat inputAlpha, int targetW, int targetH, out bool disposeTemp)
    {
        if (inputAlpha.Type() == MatType.CV_8UC1 && inputAlpha.Width == targetW && inputAlpha.Height == targetH)
        {
            disposeTemp = false;
            return inputAlpha;
        }

        disposeTemp = true;
        Mat working = inputAlpha;
        bool disposeWorking = false;
        try
        {
            if (working.Channels() > 1)
            {
                Mat[] ch = Cv2.Split(working);
                try
                {
                    working = ch[ch.Length - 1].Clone();
                    disposeWorking = true;
                }
                finally
                {
                    FilterMatHelper.DisposeAll(ch);
                }
            }

            Mat gray8;
            if (working.Depth() != MatType.CV_8U)
            {
                gray8 = new Mat();
                double scale = working.Depth() == MatType.CV_16U ? 1.0 / 257.0 : 255.0;
                working.ConvertTo(gray8, MatType.CV_8UC1, scale);
            }
            else
            {
                gray8 = working.Clone();
            }

            if (gray8.Width != targetW || gray8.Height != targetH)
            {
                Mat resized = new Mat();
                Cv2.Resize(gray8, resized, new Size(targetW, targetH), 0, 0, InterpolationFlags.Lanczos4);
                gray8.Dispose();
                return resized;
            }

            return gray8;
        }
        finally
        {
            if (disposeWorking) working.Dispose();
        }
    }

    private static void CopyBgrAlphaToMmf(Mat bgr, Mat alpha, MemoryMappedFile mmf)
    {
        int w = bgr.Width;
        int h = bgr.Height;
        long totalBytes = (long)w * h * 4;
        long bgrStep = bgr.Step();
        long alphaStep = alpha.Step();

        using var accessor = mmf.CreateViewAccessor(0, totalBytes, MemoryMappedFileAccess.Write);
        unsafe
        {
            byte* dstBase = null;
            accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref dstBase);
            try
            {
                byte* alignedDst = dstBase + accessor.PointerOffset;
                byte* bgrBase = (byte*)bgr.Data.ToPointer();
                byte* alphaBase = (byte*)alpha.Data.ToPointer();

                for (int y = 0; y < h; y++)
                {
                    byte* bRow = bgrBase + y * bgrStep;
                    byte* aRow = alphaBase + y * alphaStep;
                    byte* dRow = alignedDst + (long)y * w * 4;
                    for (int x = 0; x < w; x++)
                    {
                        int sIdx = x * 3;
                        int dIdx = x * 4;
                        dRow[dIdx] = bRow[sIdx];
                        dRow[dIdx + 1] = bRow[sIdx + 1];
                        dRow[dIdx + 2] = bRow[sIdx + 2];
                        dRow[dIdx + 3] = aRow[x];
                    }
                }
            }
            finally
            {
                accessor.SafeMemoryMappedViewHandle.ReleasePointer();
            }
        }
    }

    private static (Mat OutBgr, Mat OutAlpha) CopyMmfToBgrAlpha(MemoryMappedFile mmf, int width, int height)
    {
        long totalBytes = (long)width * height * 4;
        Mat bgr = new Mat(height, width, MatType.CV_8UC3);
        Mat alpha = new Mat(height, width, MatType.CV_8UC1);
        long bgrStep = bgr.Step();
        long alphaStep = alpha.Step();

        try
        {
            using var accessor = mmf.CreateViewAccessor(0, totalBytes, MemoryMappedFileAccess.Read);
            unsafe
            {
                byte* srcBase = null;
                accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref srcBase);
                try
                {
                    byte* alignedSrc = srcBase + accessor.PointerOffset;
                    byte* bgrBase = (byte*)bgr.Data.ToPointer();
                    byte* alphaBase = (byte*)alpha.Data.ToPointer();

                    for (int y = 0; y < height; y++)
                    {
                        byte* sRow = alignedSrc + (long)y * width * 4;
                        byte* bRow = bgrBase + y * bgrStep;
                        byte* aRow = alphaBase + y * alphaStep;
                        for (int x = 0; x < width; x++)
                        {
                            int sIdx = x * 4;
                            int dIdx = x * 3;
                            bRow[dIdx] = sRow[sIdx];
                            bRow[dIdx + 1] = sRow[sIdx + 1];
                            bRow[dIdx + 2] = sRow[sIdx + 2];
                            aRow[x] = sRow[sIdx + 3];
                        }
                    }
                }
                finally
                {
                    accessor.SafeMemoryMappedViewHandle.ReleasePointer();
                }
            }

            return (bgr, alpha);
        }
        catch
        {
            bgr.Dispose();
            alpha.Dispose();
            throw;
        }
    }

    private static void CopyMatToMmf(Mat bgr, MemoryMappedFile mmf)
    {
        int w = bgr.Width;
        int h = bgr.Height;
        int rowBytes = w * 3;
        long srcStep = bgr.Step();

        using var accessor = mmf.CreateViewAccessor(0, (long)rowBytes * h, MemoryMappedFileAccess.Write);
        unsafe
        {
            byte* dstBase = null;
            accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref dstBase);
            try
            {
                byte* srcBase = (byte*)bgr.Data.ToPointer();
                for (int y = 0; y < h; y++)
                {
                    Buffer.MemoryCopy(
                        srcBase + y * srcStep,
                        dstBase + y * (long)rowBytes,
                        rowBytes,
                        rowBytes);
                }
            }
            finally
            {
                accessor.SafeMemoryMappedViewHandle.ReleasePointer();
            }
        }
    }

    private static Mat CopyMmfToMat(MemoryMappedFile mmf, int width, int height) =>
        CopyMmfSliceToMat(mmf, 0, width, height);

    private static Mat CopyMmfSliceToMat(MemoryMappedFile mmf, long byteOffset, int width, int height)
    {
        int rowBytes = width * 3;
        Mat dst = new Mat(height, width, MatType.CV_8UC3);
        long dstStep = dst.Step();

        using var accessor = mmf.CreateViewAccessor(byteOffset, (long)rowBytes * height, MemoryMappedFileAccess.Read);
        unsafe
        {
            byte* srcBase = null;
            accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref srcBase);
            try
            {
                // Adjust for PointerOffset when byteOffset is not page-aligned!
                byte* alignedSrc = srcBase + accessor.PointerOffset;
                byte* dstBase = (byte*)dst.Data.ToPointer();
                for (int y = 0; y < height; y++)
                {
                    Buffer.MemoryCopy(
                        alignedSrc + y * (long)rowBytes,
                        dstBase + y * dstStep,
                        rowBytes,
                        rowBytes);
                }
            }
            finally
            {
                accessor.SafeMemoryMappedViewHandle.ReleasePointer();
            }
        }

        return dst;
    }

    private void CleanupDeadProcess()
    {
        if (_workerProcess != null)
        {
            try { if (!_workerProcess.HasExited) _workerProcess.Kill(entireProcessTree: true); } catch { }
            _workerProcess.Dispose();
            _workerProcess = null;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        if (_workerProcess != null && !_workerProcess.HasExited)
        {
            try
            {
                string shutdownJson = JsonSerializer.Serialize(new { id = Interlocked.Increment(ref _nextRequestId), cmd = "shutdown" });
                _workerProcess.StandardInput.WriteLine(shutdownJson);
                _workerProcess.StandardInput.Flush();
                _workerProcess.WaitForExit(1500);
            }
            catch { }
        }

        CleanupDeadProcess();
        _ioLock.Dispose();
    }
}
