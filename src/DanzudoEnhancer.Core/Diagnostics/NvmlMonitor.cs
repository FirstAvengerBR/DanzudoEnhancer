using System;
using System.Runtime.InteropServices;
using System.Text;

namespace DanzudoEnhancer.Core.Diagnostics;

public record NvmlDeviceInfo(
    int Index,
    string Name,
    ulong TotalVramBytes,
    int ComputeMajor,
    int ComputeMinor
)
{
    public double TotalVramGb => TotalVramBytes / (1024.0 * 1024.0 * 1024.0);
    public string ComputeCapabilityString => ComputeMajor > 0 ? $"{ComputeMajor}.{ComputeMinor}" : "Desconhecida";
}

public record LiveGpuTelemetry(
    double VramUsedMb,
    double VramTotalMb,
    int GpuUtilizationPercent,
    int TemperatureCelsius,
    bool IsAvailable
)
{
    public static LiveGpuTelemetry Unavailable { get; } = new(0, 0, 0, 0, false);
}

/// <summary>
/// Safe P/Invoke wrapper for NVIDIA Management Library (nvml.dll).
/// Gracefully degrades on non-NVIDIA systems without throwing.
/// </summary>
public sealed class NvmlMonitor : IDisposable
{
    private const uint NvmlSuccess = 0;
    private const uint NvmlTemperatureGpu = 0;

    [StructLayout(LayoutKind.Sequential)]
    private struct NvmlMemory
    {
        // Official NVML nvmlMemory_t field order: total, free, used
        public ulong Total;
        public ulong Free;
        public ulong Used;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct NvmlUtilization
    {
        public uint Gpu;
        public uint Memory;
    }

    [DllImport("nvml.dll", EntryPoint = "nvmlInit_v2", CallingConvention = CallingConvention.Cdecl)]
    private static extern uint NvmlInitV2();

    [DllImport("nvml.dll", EntryPoint = "nvmlShutdown", CallingConvention = CallingConvention.Cdecl)]
    private static extern uint NvmlShutdown();

    [DllImport("nvml.dll", EntryPoint = "nvmlDeviceGetCount_v2", CallingConvention = CallingConvention.Cdecl)]
    private static extern uint NvmlDeviceGetCountV2(out uint deviceCount);

    [DllImport("nvml.dll", EntryPoint = "nvmlDeviceGetHandleByIndex_v2", CallingConvention = CallingConvention.Cdecl)]
    private static extern uint NvmlDeviceGetHandleByIndexV2(uint index, out IntPtr device);

    [DllImport("nvml.dll", EntryPoint = "nvmlDeviceGetName", CallingConvention = CallingConvention.Cdecl)]
    private static extern uint NvmlDeviceGetName(IntPtr device, [Out] byte[] name, uint length);

    [DllImport("nvml.dll", EntryPoint = "nvmlDeviceGetMemoryInfo", CallingConvention = CallingConvention.Cdecl)]
    private static extern uint NvmlDeviceGetMemoryInfo(IntPtr device, out NvmlMemory memory);

    [DllImport("nvml.dll", EntryPoint = "nvmlDeviceGetCudaComputeCapability", CallingConvention = CallingConvention.Cdecl)]
    private static extern uint NvmlDeviceGetCudaComputeCapability(IntPtr device, out int major, out int minor);

    [DllImport("nvml.dll", EntryPoint = "nvmlDeviceGetTemperature", CallingConvention = CallingConvention.Cdecl)]
    private static extern uint NvmlDeviceGetTemperature(IntPtr device, uint sensorType, out uint temp);

    [DllImport("nvml.dll", EntryPoint = "nvmlDeviceGetUtilizationRates", CallingConvention = CallingConvention.Cdecl)]
    private static extern uint NvmlDeviceGetUtilizationRates(IntPtr device, out NvmlUtilization utilization);

    private readonly object _lock = new();
    private bool _initialized;
    private bool _disposed;

    public bool IsAvailable { get; }
    public int DeviceCount { get; }

    public NvmlMonitor()
    {
        if (!RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
            return;

        try
        {
            if (!NativeLibrary.TryLoad("nvml.dll", out nint handle))
                return;

            NativeLibrary.Free(handle);

            if (NvmlInitV2() == NvmlSuccess)
            {
                _initialized = true;
                if (NvmlDeviceGetCountV2(out uint count) == NvmlSuccess && count > 0)
                {
                    DeviceCount = (int)count;
                    IsAvailable = true;
                }
            }
        }
        catch
        {
            IsAvailable = false;
            _initialized = false;
        }
    }

    public NvmlDeviceInfo? GetDeviceInfo(int index = 0)
    {
        lock (_lock)
        {
            if (!IsAvailable || _disposed || index < 0 || index >= DeviceCount)
                return null;

            try
            {
                if (NvmlDeviceGetHandleByIndexV2((uint)index, out IntPtr dev) != NvmlSuccess)
                    return null;

                byte[] nameBuf = new byte[128];
                string name = "NVIDIA GPU";
                if (NvmlDeviceGetName(dev, nameBuf, (uint)nameBuf.Length) == NvmlSuccess)
                {
                    int nullIdx = Array.IndexOf(nameBuf, (byte)0);
                    int len = nullIdx >= 0 ? nullIdx : nameBuf.Length;
                    string decoded = Encoding.UTF8.GetString(nameBuf, 0, len).Trim();
                    if (!string.IsNullOrWhiteSpace(decoded))
                        name = decoded;
                }

                ulong totalVram = 0;
                if (NvmlDeviceGetMemoryInfo(dev, out NvmlMemory mem) == NvmlSuccess)
                {
                    totalVram = mem.Total;
                }

                int major = 0, minor = 0;
                NvmlDeviceGetCudaComputeCapability(dev, out major, out minor);

                return new NvmlDeviceInfo(index, name, totalVram, major, minor);
            }
            catch
            {
                return null;
            }
        }
    }

    public LiveGpuTelemetry QueryTelemetry(int index = 0)
    {
        lock (_lock)
        {
            if (!IsAvailable || _disposed || index < 0 || index >= DeviceCount)
                return LiveGpuTelemetry.Unavailable;

            try
            {
                if (NvmlDeviceGetHandleByIndexV2((uint)index, out IntPtr dev) != NvmlSuccess)
                    return LiveGpuTelemetry.Unavailable;

                double usedMb = 0;
                double totalMb = 0;
                if (NvmlDeviceGetMemoryInfo(dev, out NvmlMemory mem) == NvmlSuccess)
                {
                    usedMb = mem.Used / (1024.0 * 1024.0);
                    totalMb = mem.Total / (1024.0 * 1024.0);
                }

                int util = 0;
                if (NvmlDeviceGetUtilizationRates(dev, out NvmlUtilization u) == NvmlSuccess)
                {
                    util = (int)u.Gpu;
                }

                int temp = 0;
                if (NvmlDeviceGetTemperature(dev, NvmlTemperatureGpu, out uint t) == NvmlSuccess)
                {
                    temp = (int)t;
                }

                return new LiveGpuTelemetry(usedMb, totalMb, util, temp, true);
            }
            catch
            {
                return LiveGpuTelemetry.Unavailable;
            }
        }
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
            if (_initialized)
            {
                try { NvmlShutdown(); } catch { }
                _initialized = false;
            }
        }
    }
}
