using System;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Threading;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Inference;
using DanzudoEnhancer.Core.Inference.Contracts;
using OpenCvSharp;
using Xunit;

namespace DanzudoEnhancer.Tests;

public class SpandrelAndModelManagerTests
{
    [Fact]
    public void ModelCatalog_V2_AllModelsHaveValidManifestMetadata()
    {
        foreach (var model in ModelCatalog.Models)
        {
            Assert.False(string.IsNullOrWhiteSpace(model.Id));
            Assert.False(string.IsNullOrWhiteSpace(model.DisplayName));
            Assert.False(string.IsNullOrWhiteSpace(model.Description));
            Assert.False(string.IsNullOrWhiteSpace(model.FileName));
            Assert.False(string.IsNullOrWhiteSpace(model.SubFolder));
            Assert.StartsWith("https://", model.DownloadUrl);
            Assert.True(model.VramRequiredMb > 0);
            Assert.True(model.EstimatedSizeMb > 0);
            Assert.NotEmpty(model.SupportedScales);
        }
    }

    [Fact]
    public async Task ModelManagerService_ShouldDownloadResumeVerifySha256AndDelete()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), $"danzudo_mm_test_{Guid.NewGuid():N}");
        try
        {
            var paths = new AssetPaths(tempRoot);
            byte[] payload = new byte[256 * 1024];
            new Random(42).NextBytes(payload);
            string expectedHash = Convert.ToHexString(SHA256.HashData(payload)).ToLowerInvariant();

            using var handler = new RangeAwareMockHandler(payload);
            using var httpClient = new HttpClient(handler);
            using var manager = new ModelManagerService(paths, httpClient);

            var entry = ModelCatalog.FindModel("4x-clearreality-span")!;
            Assert.Equal(ModelInstallStatus.NotInstalled, manager.GetStatus(entry.Id));

            // Pre-create partial file to test HTTP 206 resume!
            string finalPath = manager.GetModelLocalPath(entry);
            Directory.CreateDirectory(Path.GetDirectoryName(finalPath)!);
            await File.WriteAllBytesAsync(finalPath + ".part", payload[..(64 * 1024)]);

            string downloadedPath = await manager.DownloadModelAsync(entry.Id);
            Assert.True(handler.ReceivedRangeRequest, "Downloader deveria enviar cabeçalho HTTP Range para retomar .part.");
            Assert.True(File.Exists(downloadedPath));
            Assert.Equal(ModelInstallStatus.Installed, manager.GetStatus(entry.Id));
            Assert.Equal(payload.Length, new FileInfo(downloadedPath).Length);

            string actualHash = await ModelManagerService.ComputeSha256Async(downloadedPath);
            Assert.Equal(expectedHash, actualHash);
            Assert.True(await manager.VerifyModelIntegrityAsync(entry.Id));

            // Corrupt file and verify integrity check detects it
            await File.WriteAllTextAsync(downloadedPath, "corrompido");
            Assert.False(await manager.VerifyModelIntegrityAsync(entry.Id));

            // Delete model cleanly
            Assert.True(manager.DeleteModel(entry.Id));
            Assert.Equal(ModelInstallStatus.NotInstalled, manager.GetStatus(entry.Id));
        }
        finally
        {
            try { if (Directory.Exists(tempRoot)) Directory.Delete(tempRoot, recursive: true); } catch { }
        }
    }

    [Fact]
    public async Task ModelManagerService_ShouldDownloadAndExtractZipBundleWithSiblingModels()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), $"danzudo_zip_mm_test_{Guid.NewGuid():N}");
        try
        {
            var paths = new AssetPaths(tempRoot);
            byte[] dat2Payload = new byte[48 * 1024];
            byte[] fdatMPayload = new byte[16 * 1024];
            new Random(101).NextBytes(dat2Payload);
            new Random(202).NextBytes(fdatMPayload);

            byte[] zipBytes;
            using (var ms = new MemoryStream())
            {
                using (var archive = new ZipArchive(ms, ZipArchiveMode.Create, leaveOpen: true))
                {
                    var e1 = archive.CreateEntry("IllustrationJaNai_V3denoise/4x_IllustrationJaNai_V3denoise_DAT2_27k_bf16.safetensors");
                    await using (var s = e1.Open()) await s.WriteAsync(dat2Payload);

                    var e2 = archive.CreateEntry("IllustrationJaNai_V3denoise/4x_IllustrationJaNai_V3denoise_FDAT_M_47k_fp16.safetensors");
                    await using (var s = e2.Open()) await s.WriteAsync(fdatMPayload);
                }
                zipBytes = ms.ToArray();
            }

            using var handler = new RangeAwareMockHandler(zipBytes);
            using var httpClient = new HttpClient(handler);
            using var manager = new ModelManagerService(paths, httpClient);

            string installedDat2 = await manager.DownloadModelAsync("4x-illustrationjanai-v3-dat2");
            Assert.True(File.Exists(installedDat2));
            Assert.Equal(dat2Payload, await File.ReadAllBytesAsync(installedDat2));
            Assert.Equal(ModelInstallStatus.Installed, manager.GetStatus("4x-illustrationjanai-v3-dat2"));
            Assert.True(await manager.VerifyModelIntegrityAsync("4x-illustrationjanai-v3-dat2"));

            // Sibling model from the same ZIP bundle must also be extracted and verified automatically
            Assert.Equal(ModelInstallStatus.Installed, manager.GetStatus("4x-illustrationjanai-v3-fdat-m"));
            string? installedFdatM = manager.ResolveInstalledModelPath("4x-illustrationjanai-v3-fdat-m");
            Assert.NotNull(installedFdatM);
            Assert.Equal(fdatMPayload, await File.ReadAllBytesAsync(installedFdatM!));
            Assert.True(await manager.VerifyModelIntegrityAsync("4x-illustrationjanai-v3-fdat-m"));

            // Temporary .zip.part must be cleaned up
            Assert.False(File.Exists(installedDat2 + ".zip.part"));
        }
        finally
        {
            try { if (Directory.Exists(tempRoot)) Directory.Delete(tempRoot, recursive: true); } catch { }
        }
    }

    [Fact]
    public async Task SpandrelCudaEngine_ShouldPingRtx5070AndRoundTripSharedMemory()
    {
        using var engine = new SpandrelCudaEngine(AssetPaths.Default);
        Assert.True(engine.IsAvailable, "SpandrelCudaEngine deve detectar Python com PyTorch+Spandrel e spandrel_worker.py.");

        var status = await engine.GetStatusAsync();
        Assert.True(status.IsRunning, "Worker persistente Python deve estar em execução.");
        Assert.True(status.CudaAvailable, "CUDA deve estar disponível na RTX 5070.");
        Assert.False(string.IsNullOrWhiteSpace(status.SpandrelVersion));
        Assert.True(status.Bf16Supported, "RTX 5070 Blackwell deve suportar BF16.");
        Assert.True(status.VramTotalMb > 8000, $"VRAM reportada inesperada: {status.VramTotalMb} MB");

        // Verify zero-disk Named Shared Memory IPC (C# MemoryMappedFile <-> Python mmap)
        using Mat src = new Mat(96, 128, MatType.CV_8UC3);
        int h = src.Height;
        int w = src.Width;
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                src.Set(y, x, new Vec3b((byte)(x % 256), (byte)(y % 256), (byte)((x + y) % 256)));
            }
        }

        using Mat echoed = await engine.EchoSharedMemoryAsync(src);
        Assert.Equal(128, echoed.Width);
        Assert.Equal(96, echoed.Height);

        foreach (var (py, px) in new[] { (0, 0), (17, 43), (50, 99), (95, 127) })
        {
            Vec3b orig = src.At<Vec3b>(py, px);
            Vec3b res = echoed.At<Vec3b>(py, px);
            Assert.Equal((byte)(255 - orig.Item0), res.Item0);
            Assert.Equal((byte)(255 - orig.Item1), res.Item1);
            Assert.Equal((byte)(255 - orig.Item2), res.Item2);
        }

        await engine.UnloadModelsAsync();
    }

    [Fact]
    public async Task OnnxEngine_ShouldHandleMissingSubjectModelGracefully()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), $"danzudo_onnx_test_{Guid.NewGuid():N}");
        try
        {
            using var engine = new OnnxDirectMlEngine(0, new AssetPaths(tempRoot));
            Assert.False(engine.IsSubjectModelLoaded);

            using Mat img = new Mat(64, 64, MatType.CV_8UC3, new Scalar(120, 120, 120));
            using Mat mask = await engine.EstimateSubjectMaskAsync(img);
            Assert.Equal(64, mask.Width);
            Assert.Equal(64, mask.Height);
            Assert.Equal(MatType.CV_32FC1, mask.Type());
        }
        finally
        {
            try { if (Directory.Exists(tempRoot)) Directory.Delete(tempRoot, recursive: true); } catch { }
        }
    }

    private sealed class RangeAwareMockHandler : HttpMessageHandler
    {
        private readonly byte[] _data;
        public bool ReceivedRangeRequest { get; private set; }

        public RangeAwareMockHandler(byte[] data) => _data = data;

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            if (request.Headers.Range?.Ranges != null)
            {
                foreach (var r in request.Headers.Range.Ranges)
                {
                    if (r.From.HasValue && r.From.Value < _data.Length)
                    {
                        ReceivedRangeRequest = true;
                        long from = r.From.Value;
                        byte[] slice = _data[(int)from..];
                        var resp = new HttpResponseMessage(HttpStatusCode.PartialContent)
                        {
                            Content = new ByteArrayContent(slice)
                        };
                        resp.Content.Headers.ContentLength = slice.Length;
                        resp.Content.Headers.ContentRange = new ContentRangeHeaderValue(from, _data.Length - 1, _data.Length);
                        return Task.FromResult(resp);
                    }
                }
            }

            var fullResp = new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new ByteArrayContent(_data)
            };
            fullResp.Content.Headers.ContentLength = _data.Length;
            return Task.FromResult(fullResp);
        }
    }
}
