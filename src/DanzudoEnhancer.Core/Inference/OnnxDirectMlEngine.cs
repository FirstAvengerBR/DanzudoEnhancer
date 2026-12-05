using System;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Inference.Contracts;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Inference;

public class OnnxDirectMlEngine : IDepthEngine, ISubjectMaskEngine, IDisposable
{
    private readonly AssetPaths _paths;
    private readonly int _gpuDeviceId;
    private readonly object _sessionLock = new();

    private InferenceSession? _depthSession;
    private string? _depthInputName;
    private string? _depthOutputName;
    private int _depthInputH = 518;
    private int _depthInputW = 518;
    private bool _depthFallbackWarningLogged;

    private InferenceSession? _subjectSession;
    private string? _subjectInputName;
    private string? _subjectOutputName;
    private int _subjectInputH = 1024;
    private int _subjectInputW = 1024;
    private bool _subjectFallbackWarningLogged;

    private bool _disposed;

    public bool IsModelLoaded
    {
        get
        {
            lock (_sessionLock) { return _depthSession != null; }
        }
    }

    public bool IsSubjectModelLoaded
    {
        get
        {
            lock (_sessionLock) { return _subjectSession != null; }
        }
    }

    public string ActiveProvider { get; private set; } = "Nenhum";

    public OnnxDirectMlEngine(int gpuDeviceId = 0, AssetPaths? paths = null)
    {
        _gpuDeviceId = gpuDeviceId;
        _paths = paths ?? AssetPaths.Default;
    }

    public string? FindModelPath(params string[] modelFileNames) =>
        _paths.FindModelFile("depth", modelFileNames);

    public string? FindSubjectModelPath(params string[] modelFileNames) =>
        _paths.FindModelFile("subject", modelFileNames);

    public void ReloadModels()
    {
        lock (_sessionLock)
        {
            if (_disposed) return;

            _depthSession?.Dispose();
            _depthSession = null;
            _depthFallbackWarningLogged = false;

            _subjectSession?.Dispose();
            _subjectSession = null;
            _subjectFallbackWarningLogged = false;
        }

        LoadDepthModel();
        LoadSubjectModel();
    }

    public void LoadDepthModel(string? modelPath = null)
    {
        lock (_sessionLock)
        {
            if (_disposed || _depthSession != null) return;

            modelPath ??= FindModelPath("depth_anything_v2_vits.onnx", "model-small.onnx", "model-f6b98070.onnx");
            if (string.IsNullOrEmpty(modelPath) || !File.Exists(modelPath))
            {
                if (!_depthFallbackWarningLogged)
                {
                    _depthFallbackWarningLogged = true;
                    LoggerService.Instance.LogWarning("Modelo ONNX de profundidade (Depth Anything V2) não instalado. Baixe em 'Modelos de IA' para Bokeh real.");
                }
                return;
            }

            if (TryCreateSession(modelPath, 518, 518, out var sess, out var inName, out var outName, out int h, out int w))
            {
                _depthSession = sess;
                _depthInputName = inName;
                _depthOutputName = outName;
                _depthInputH = h;
                _depthInputW = w;
                LoggerService.Instance.LogInfo($"Modelo de profundidade carregado ({Path.GetFileName(modelPath)}) via {ActiveProvider} ({w}x{h}).");
            }
        }
    }

    public void LoadSubjectModel(string? modelPath = null)
    {
        lock (_sessionLock)
        {
            if (_disposed || _subjectSession != null) return;

            modelPath ??= FindSubjectModelPath("rmbg_1_4.onnx", "birefnet.onnx", "isnet-general-use.onnx");
            if (string.IsNullOrEmpty(modelPath) || !File.Exists(modelPath))
            {
                if (!_subjectFallbackWarningLogged)
                {
                    _subjectFallbackWarningLogged = true;
                    LoggerService.Instance.LogWarning("Modelo ONNX de segmentação de sujeito (RMBG 1.4) não instalado. Baixe em 'Modelos de IA' para Foco no Sujeito.");
                }
                return;
            }

            if (TryCreateSession(modelPath, 1024, 1024, out var sess, out var inName, out var outName, out int h, out int w))
            {
                _subjectSession = sess;
                _subjectInputName = inName;
                _subjectOutputName = outName;
                _subjectInputH = h;
                _subjectInputW = w;
                LoggerService.Instance.LogInfo($"Modelo de segmentação carregado ({Path.GetFileName(modelPath)}) via {ActiveProvider} ({w}x{h}).");
            }
        }
    }

    private bool TryCreateSession(
        string modelPath,
        int defaultH,
        int defaultW,
        out InferenceSession? session,
        out string? inputName,
        out string? outputName,
        out int inputH,
        out int inputW)
    {
        if (TryCreateSessionWithProvider(modelPath, defaultH, defaultW, useDirectMl: true, out session, out inputName, out outputName, out inputH, out inputW))
            return true;

        return TryCreateSessionWithProvider(modelPath, defaultH, defaultW, useDirectMl: false, out session, out inputName, out outputName, out inputH, out inputW);
    }

    private bool TryCreateSessionWithProvider(
        string modelPath,
        int defaultH,
        int defaultW,
        bool useDirectMl,
        out InferenceSession? session,
        out string? inputName,
        out string? outputName,
        out int inputH,
        out int inputW)
    {
        session = null;
        inputName = null;
        outputName = null;
        inputH = defaultH;
        inputW = defaultW;

        using var sessionOptions = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            EnableMemoryPattern = !useDirectMl
        };

        try
        {
            if (useDirectMl)
            {
                sessionOptions.AppendExecutionProvider_DML(_gpuDeviceId);
                ActiveProvider = "DirectML (GPU)";
            }
            else
            {
                sessionOptions.AppendExecutionProvider_CPU();
                ActiveProvider = "CPU";
            }

            session = new InferenceSession(modelPath, sessionOptions);
            var input = session.InputMetadata.First();
            inputName = input.Key;
            outputName = session.OutputMetadata.First().Key;

            var dims = input.Value.Dimensions;
            if (dims.Length >= 4)
            {
                inputH = dims[2] > 0 ? dims[2] : defaultH;
                inputW = dims[3] > 0 ? dims[3] : defaultW;
            }

            return true;
        }
        catch (Exception ex)
        {
            session?.Dispose();
            session = null;
            ActiveProvider = "Nenhum";
            LoggerService.Instance.LogWarning($"Falha ao inicializar sessão ONNX ({(useDirectMl ? "DirectML" : "CPU")}): {ex.Message}");
            return false;
        }
    }

    public Task<Mat> EstimateDepthAsync(Mat inputBgr, CancellationToken cancellationToken = default) =>
        Task.Run(() =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            return EstimateDepth(inputBgr);
        }, cancellationToken);

    public Mat EstimateDepth(Mat frameBgr)
    {
        lock (_sessionLock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);

            if (_depthSession == null || string.IsNullOrEmpty(_depthInputName) || string.IsNullOrEmpty(_depthOutputName))
                LoadDepthModel();

            if (_depthSession == null || string.IsNullOrEmpty(_depthInputName) || string.IsNullOrEmpty(_depthOutputName))
                return CreateFallbackDepthMap(frameBgr.Width, frameBgr.Height);

            return RunSingleChannelMapInference(
                _depthSession,
                _depthInputName,
                _depthOutputName,
                _depthInputW,
                _depthInputH,
                frameBgr,
                new Scalar(0.485, 0.456, 0.406),
                new Scalar(0.229, 0.224, 0.225));
        }
    }

    public Task<Mat> EstimateSubjectMaskAsync(Mat inputBgr, CancellationToken cancellationToken = default) =>
        Task.Run(() =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            return EstimateSubjectMask(inputBgr);
        }, cancellationToken);

    public Mat EstimateSubjectMask(Mat frameBgr)
    {
        lock (_sessionLock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);

            if (_subjectSession == null || string.IsNullOrEmpty(_subjectInputName) || string.IsNullOrEmpty(_subjectOutputName))
                LoadSubjectModel();

            if (_subjectSession == null || string.IsNullOrEmpty(_subjectInputName) || string.IsNullOrEmpty(_subjectOutputName))
                return new Mat(frameBgr.Height, frameBgr.Width, MatType.CV_32FC1, Scalar.All(1.0));

            // RMBG-1.4 normalization: (x/255 - 0.5) / 1.0
            return RunSingleChannelMapInference(
                _subjectSession,
                _subjectInputName,
                _subjectOutputName,
                _subjectInputW,
                _subjectInputH,
                frameBgr,
                new Scalar(0.5, 0.5, 0.5),
                new Scalar(1.0, 1.0, 1.0));
        }
    }

    private static Mat RunSingleChannelMapInference(
        InferenceSession session,
        string inputName,
        string outputName,
        int netW,
        int netH,
        Mat frameBgr,
        Scalar mean,
        Scalar std)
    {
        int origW = frameBgr.Width;
        int origH = frameBgr.Height;

        using Mat rgb = new Mat();
        if (frameBgr.Channels() == 4)
            Cv2.CvtColor(frameBgr, rgb, ColorConversionCodes.BGRA2RGB);
        else if (frameBgr.Channels() == 1)
            Cv2.CvtColor(frameBgr, rgb, ColorConversionCodes.GRAY2RGB);
        else
            Cv2.CvtColor(frameBgr, rgb, ColorConversionCodes.BGR2RGB);

        using Mat resized = new Mat();
        Cv2.Resize(rgb, resized, new Size(netW, netH), 0, 0, InterpolationFlags.Linear);

        using Mat rgbFloat = new Mat();
        resized.ConvertTo(rgbFloat, MatType.CV_32FC3, 1.0 / 255.0);

        Cv2.Subtract(rgbFloat, mean, rgbFloat);
        Cv2.Divide(rgbFloat, std, rgbFloat);

        var tensor = new DenseTensor<float>(new[] { 1, 3, netH, netW });
        int channelPixels = netH * netW;
        int rowBytes = netW * sizeof(float);

        Mat[]? channels = null;
        try
        {
            channels = Cv2.Split(rgbFloat);
            Span<float> tensorSpan = tensor.Buffer.Span;

            for (int c = 0; c < 3; c++)
            {
                Mat ch = channels[c];
                long step = ch.Step();
                unsafe
                {
                    byte* srcBase = (byte*)ch.DataPointer;
                    fixed (float* dstBase = &tensorSpan[c * channelPixels])
                    {
                        for (int y = 0; y < netH; y++)
                        {
                            Buffer.MemoryCopy(
                                srcBase + y * step,
                                dstBase + y * netW,
                                rowBytes,
                                rowBytes);
                        }
                    }
                }
            }
        }
        finally
        {
            if (channels != null)
            {
                foreach (var ch in channels) ch?.Dispose();
            }
        }

        var inputs = new[] { NamedOnnxValue.CreateFromTensor(inputName, tensor) };
        using var results = session.Run(inputs);
        var rawTensor = results.First(r => r.Name == outputName).AsTensor<float>();

        int outH = netH;
        int outW = netW;
        var outDims = rawTensor.Dimensions;
        if (outDims.Length >= 2)
        {
            int dimH = outDims[outDims.Length - 2];
            int dimW = outDims[outDims.Length - 1];
            if (dimH > 0 && dimW > 0)
            {
                outH = dimH;
                outW = dimW;
            }
        }

        ReadOnlySpan<float> outSpan = rawTensor is DenseTensor<float> dense
            ? dense.Buffer.Span
            : rawTensor.ToArray().AsSpan();

        int totalOut = Math.Min(outSpan.Length, outH * outW);
        float minVal = float.MaxValue;
        float maxVal = float.MinValue;
        for (int i = 0; i < totalOut; i++)
        {
            float v = outSpan[i];
            if (!float.IsFinite(v)) continue;
            if (v < minVal) minVal = v;
            if (v > maxVal) maxVal = v;
        }

        if (minVal >= maxVal)
        {
            minVal = 0f;
            maxVal = 1f;
        }

        float invRange = 1.0f / Math.Max(maxVal - minVal, 1e-6f);

        using Mat mapSmall = new Mat(outH, outW, MatType.CV_32FC1);
        long dstStep = mapSmall.Step();
        unsafe
        {
            byte* dstBase = (byte*)mapSmall.DataPointer;
            for (int y = 0; y < outH; y++)
            {
                float* dstRow = (float*)(dstBase + y * dstStep);
                int srcRowOffset = y * outW;
                for (int x = 0; x < outW; x++)
                {
                    int idx = srcRowOffset + x;
                    float val = idx < totalOut ? outSpan[idx] : minVal;
                    dstRow[x] = float.IsFinite(val) ? Math.Clamp((val - minVal) * invRange, 0f, 1f) : 0f;
                }
            }
        }

        Mat fullMap = new Mat();
        Cv2.Resize(mapSmall, fullMap, new Size(origW, origH), 0, 0, InterpolationFlags.Linear);
        return fullMap;
    }

    private static Mat CreateFallbackDepthMap(int width, int height)
    {
        Mat depth = new Mat(height, width, MatType.CV_32FC1);
        long step = depth.Step();
        float invH = height > 0 ? 1.0f / height : 0f;

        unsafe
        {
            byte* basePtr = (byte*)depth.DataPointer;
            for (int y = 0; y < height; y++)
            {
                float* row = (float*)(basePtr + y * step);
                float v = y * invH;
                for (int x = 0; x < width; x++)
                {
                    row[x] = v;
                }
            }
        }

        return depth;
    }

    public void Dispose()
    {
        lock (_sessionLock)
        {
            if (_disposed) return;
            _disposed = true;
            _depthSession?.Dispose();
            _depthSession = null;
            _subjectSession?.Dispose();
            _subjectSession = null;
        }
    }
}
