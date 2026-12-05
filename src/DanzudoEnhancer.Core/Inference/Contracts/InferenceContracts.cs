using System;
using System.Threading;
using System.Threading.Tasks;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Inference.Contracts;

public enum InferenceBackendKind
{
    Auto,
    PyTorchCudaSpandrel,
    OnnxDirectMl,
    NcnnVulkan,
    CpuFallback
}

public enum ModelCategory
{
    UpscalePhoto,
    UpscaleAnime,
    Restore1x,
    FaceRestore,
    DepthEstimation,
    SubjectSegmentation,
    FrameInterpolation,
    DeHazeAi,
    DiffusionVsr
}

public record DiffusionCapabilitiesInfo(
    bool CudaAvailable,
    bool Bf16Supported,
    bool Fp8Supported,
    bool DiffusersInstalled,
    int RecommendedTileSize,
    int RecommendedBlockSwapLayers,
    double VramTotalGb,
    string SummaryPtBr
)
{
    public static DiffusionCapabilitiesInfo Unavailable(string reason = "Worker CUDA indisponível") =>
        new(false, false, false, false, 512, 16, 0.0, reason);
}

public enum ModelInstallStatus
{
    NotInstalled,
    Installed,
    Downloading,
    Corrupted
}

public record WorkerStatusInfo(
    bool IsRunning,
    bool CudaAvailable,
    string DeviceName,
    string TorchVersion,
    string SpandrelVersion,
    bool Bf16Supported,
    double VramTotalMb,
    double VramAllocatedMb,
    string PythonExecutable
)
{
    public static WorkerStatusInfo Unavailable(string reason = "Indisponível") =>
        new(false, false, reason, "", "", false, 0, 0, "");
}

public record ModelDownloadProgress(
    string ModelId,
    long BytesDownloaded,
    long TotalBytes,
    double ProgressRatio,
    double SpeedMbPerSec,
    string StatusText
);

public interface IUpscalerEngine
{
    bool IsAvailable { get; }
    string BackendName { get; }

    Task<Mat> UpscaleAsync(
        Mat inputBgr,
        string modelPath,
        int targetScale,
        int tileSize = 1024,
        int tileOverlap = 32,
        string precision = "auto",
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default);
}

public interface IRestoration1xEngine
{
    Task<Mat> Restore1xAsync(
        Mat inputBgr,
        string modelPath,
        int tileSize = 1024,
        int tileOverlap = 32,
        string precision = "auto",
        IProgress<double>? progress = null,
        CancellationToken cancellationToken = default);
}

public interface IDepthEngine
{
    bool IsModelLoaded { get; }
    Task<Mat> EstimateDepthAsync(Mat inputBgr, CancellationToken cancellationToken = default);
}

public interface ISubjectMaskEngine
{
    bool IsSubjectModelLoaded { get; }
    Task<Mat> EstimateSubjectMaskAsync(Mat inputBgr, CancellationToken cancellationToken = default);
}
