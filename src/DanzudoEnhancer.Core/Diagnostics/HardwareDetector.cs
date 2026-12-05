using System;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using Microsoft.Win32;

namespace DanzudoEnhancer.Core.Diagnostics;

public enum GpuVendor
{
    Unknown,
    Nvidia,
    Amd,
    Intel
}

public record SystemHardwareInfo(
    string GpuName,
    GpuVendor GpuVendor,
    long DedicatedVramBytes,
    double DedicatedVramGb,
    string CudaComputeCapability,
    bool HasNvidiaCuda,
    bool HasNvml,
    bool HasNvenc,
    bool HasAv1Nvenc,
    bool HasHevc422Nvenc,
    bool HasVulkanSupport,
    bool HasDirectMlSupport,
    string CpuName,
    int LogicalCores,
    long TotalRamBytes,
    double TotalRamGb,
    string TotalMemory,
    int RecommendedTileSize,
    string RecommendedVideoCodec,
    string RecommendedProfile
);

public static class HardwareDetector
{
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    private struct MemoryStatusEx
    {
        public uint DwLength;
        public uint DwMemoryLoad;
        public ulong UllTotalPhys;
        public ulong UllAvailPhys;
        public ulong UllTotalPageFile;
        public ulong UllAvailPageFile;
        public ulong UllTotalVirtual;
        public ulong UllAvailVirtual;
        public ulong UllAvailExtendedVirtual;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx lpBuffer);

    public static SystemHardwareInfo DetectHardware(NvmlMonitor? nvmlMonitor = null)
    {
        bool isWindows = RuntimeInformation.IsOSPlatform(OSPlatform.Windows);

        string cpuName = DetectCpuName(isWindows);
        int logicalCores = Environment.ProcessorCount;
        long totalRamBytes = DetectTotalRamBytes(isWindows);
        double totalRamGb = totalRamBytes / (1024.0 * 1024.0 * 1024.0);

        bool hasVulkan = DetectVulkanSupport(isWindows);
        bool hasDirectMl = isWindows;

        string gpuName = "GPU Genérica / CPU";
        GpuVendor vendor = GpuVendor.Unknown;
        long vramBytes = 0;
        string cudaCap = string.Empty;
        bool hasNvml = false;
        bool hasCuda = false;
        bool hasNvenc = false;
        bool hasAv1Nvenc = false;
        bool hasHevc422Nvenc = false;

        bool createdTempNvml = false;
        NvmlMonitor? nvml = nvmlMonitor;
        if (nvml == null && isWindows)
        {
            nvml = new NvmlMonitor();
            createdTempNvml = true;
        }

        try
        {
            if (nvml != null && nvml.IsAvailable)
            {
                var dev = nvml.GetDeviceInfo(0);
                if (dev != null)
                {
                    hasNvml = true;
                    hasCuda = true;
                    hasNvenc = true;
                    vendor = GpuVendor.Nvidia;
                    gpuName = dev.Name;
                    vramBytes = (long)dev.TotalVramBytes;
                    cudaCap = dev.ComputeCapabilityString;
                    // Ada Lovelace (sm_89) and Blackwell (sm_120+) support AV1 NVENC
                    hasAv1Nvenc = (dev.ComputeMajor == 8 && dev.ComputeMinor >= 9) || dev.ComputeMajor >= 9;
                    // Blackwell (sm_120+) introduces native 4:2:2 HEVC/H.264 NVENC
                    hasHevc422Nvenc = dev.ComputeMajor >= 12;
                }
            }
        }
        finally
        {
            if (createdTempNvml)
                nvml?.Dispose();
        }

        if (vendor == GpuVendor.Unknown && OperatingSystem.IsWindows())
        {
            var regGpu = DetectGpuFromWindowsRegistry();
            if (regGpu.HasValue)
            {
                gpuName = regGpu.Value.Name;
                vramBytes = regGpu.Value.VramBytes;
                vendor = ClassifyVendor(gpuName);
                hasCuda = vendor == GpuVendor.Nvidia;
                hasNvenc = vendor == GpuVendor.Nvidia;
            }
        }

        double vramGb = vramBytes / (1024.0 * 1024.0 * 1024.0);

        int recommendedTileSize = vramGb >= 10.0 ? 1024 : vramGb >= 7.5 ? 768 : 512;
        string recommendedCodec = vendor switch
        {
            GpuVendor.Nvidia when hasNvenc => "hevc_nvenc",
            GpuVendor.Amd => "hevc_amf",
            _ => "libx264"
        };

        var ptBr = CultureInfo.GetCultureInfo("pt-BR");
        string totalMemory = vramGb > 0.1
            ? $"{totalRamGb.ToString("0.0", ptBr)} GB RAM • {vramGb.ToString("0.0", ptBr)} GB VRAM"
            : $"{totalRamGb.ToString("0.0", ptBr)} GB RAM";

        string recommendedProfile = BuildRecommendedProfile(
            gpuName, vendor, vramGb, cudaCap, hasHevc422Nvenc, hasAv1Nvenc, recommendedTileSize, ptBr);

        return new SystemHardwareInfo(
            GpuName: gpuName,
            GpuVendor: vendor,
            DedicatedVramBytes: vramBytes,
            DedicatedVramGb: vramGb,
            CudaComputeCapability: cudaCap,
            HasNvidiaCuda: hasCuda,
            HasNvml: hasNvml,
            HasNvenc: hasNvenc,
            HasAv1Nvenc: hasAv1Nvenc,
            HasHevc422Nvenc: hasHevc422Nvenc,
            HasVulkanSupport: hasVulkan,
            HasDirectMlSupport: hasDirectMl,
            CpuName: cpuName,
            LogicalCores: logicalCores,
            TotalRamBytes: totalRamBytes,
            TotalRamGb: totalRamGb,
            TotalMemory: totalMemory,
            RecommendedTileSize: recommendedTileSize,
            RecommendedVideoCodec: recommendedCodec,
            RecommendedProfile: recommendedProfile
        );
    }

    private static string BuildRecommendedProfile(
        string gpuName,
        GpuVendor vendor,
        double vramGb,
        string cudaCap,
        bool hasHevc422Nvenc,
        bool hasAv1Nvenc,
        int tileSize,
        CultureInfo ptBr)
    {
        if (vendor == GpuVendor.Nvidia)
        {
            string arch = hasHevc422Nvenc ? "Blackwell" : hasAv1Nvenc ? "Ada Lovelace" : "NVIDIA CUDA";
            string sm = !string.IsNullOrEmpty(cudaCap) ? $" • CUDA {cudaCap}" : "";
            string nvenc = hasHevc422Nvenc ? " • NVENC 9ª Gen (AV1/4:2:2)" : hasAv1Nvenc ? " • NVENC AV1" : " • NVENC";
            return $"{arch} ({vramGb.ToString("0.0", ptBr)} GB VRAM{sm}{nvenc} • Bloco {tileSize}px)";
        }

        if (vendor == GpuVendor.Amd)
        {
            return $"AMD Radeon ({vramGb.ToString("0.0", ptBr)} GB VRAM • Vulkan + DirectML • Bloco {tileSize}px)";
        }

        if (vendor == GpuVendor.Intel)
        {
            return $"Intel GPU ({vramGb.ToString("0.0", ptBr)} GB VRAM • DirectML + Vulkan • Bloco {tileSize}px)";
        }

        return $"Modo Compatível ({gpuName} • Bloco {tileSize}px)";
    }

    private static GpuVendor ClassifyVendor(string name)
    {
        if (name.Contains("NVIDIA", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("GeForce", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("RTX", StringComparison.OrdinalIgnoreCase))
            return GpuVendor.Nvidia;

        if (name.Contains("AMD", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("Radeon", StringComparison.OrdinalIgnoreCase))
            return GpuVendor.Amd;

        if (name.Contains("Intel", StringComparison.OrdinalIgnoreCase))
            return GpuVendor.Intel;

        return GpuVendor.Unknown;
    }

    private static bool DetectVulkanSupport(bool isWindows)
    {
        try
        {
            string libName = isWindows ? "vulkan-1.dll" : "libvulkan.so.1";
            if (NativeLibrary.TryLoad(libName, out nint handle))
            {
                NativeLibrary.Free(handle);
                return true;
            }
        }
        catch { }

        return false;
    }

    private static long DetectTotalRamBytes(bool isWindows)
    {
        if (isWindows)
        {
            try
            {
                var status = new MemoryStatusEx
                {
                    DwLength = (uint)Marshal.SizeOf<MemoryStatusEx>()
                };
                if (GlobalMemoryStatusEx(ref status) && status.UllTotalPhys > 0)
                    return (long)status.UllTotalPhys;
            }
            catch { }
        }

        try
        {
            long gcMem = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
            if (gcMem > 0) return gcMem;
        }
        catch { }

        return 0;
    }

    private static string DetectCpuName(bool isWindows)
    {
        if (isWindows && OperatingSystem.IsWindows())
        {
            try
            {
                return ReadWindowsCpuName() ?? $"{Environment.ProcessorCount} núcleos lógicos";
            }
            catch { }
        }

        return Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER") ?? $"{Environment.ProcessorCount} núcleos lógicos";
    }

    [SupportedOSPlatform("windows")]
    private static string? ReadWindowsCpuName()
    {
        using var key = Registry.LocalMachine.OpenSubKey(@"HARDWARE\DESCRIPTION\System\CentralProcessor\0");
        string? name = key?.GetValue("ProcessorNameString")?.ToString()?.Trim();
        return string.IsNullOrWhiteSpace(name) ? null : name;
    }

    [SupportedOSPlatform("windows")]
    private static (string Name, long VramBytes)? DetectGpuFromWindowsRegistry()
    {
        const string baseKey = @"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";
        string? bestName = null;
        long bestVram = -1;

        for (int i = 0; i < 16; i++)
        {
            string subKeyName = $@"{baseKey}\{i:D4}";
            try
            {
                using var key = Registry.LocalMachine.OpenSubKey(subKeyName);
                if (key == null) continue;

                string? desc = key.GetValue("DriverDesc")?.ToString()?.Trim();
                if (string.IsNullOrWhiteSpace(desc)) continue;

                if (desc.Contains("Microsoft Basic", StringComparison.OrdinalIgnoreCase) ||
                    desc.Contains("Virtual", StringComparison.OrdinalIgnoreCase) ||
                    desc.Contains("Parsec", StringComparison.OrdinalIgnoreCase) ||
                    desc.Contains("Indirect", StringComparison.OrdinalIgnoreCase))
                    continue;

                long vram = 0;
                object? qwMem = key.GetValue("HardwareInformation.qwMemorySize");
                if (qwMem is long lVal && lVal > 0) vram = lVal;
                else if (qwMem is ulong ulVal) vram = (long)ulVal;
                else if (qwMem is byte[] bytes && bytes.Length >= 8) vram = BitConverter.ToInt64(bytes, 0);
                else
                {
                    object? mem32 = key.GetValue("HardwareInformation.MemorySize");
                    if (mem32 is int iVal) vram = unchecked((uint)iVal);
                    else if (mem32 is byte[] b32 && b32.Length >= 4) vram = BitConverter.ToUInt32(b32, 0);
                }

                if (vram > bestVram || (bestName == null && vram >= 0))
                {
                    bestVram = vram;
                    bestName = desc;
                }
            }
            catch { }
        }

        return bestName != null ? (bestName, Math.Max(0, bestVram)) : null;
    }
}
