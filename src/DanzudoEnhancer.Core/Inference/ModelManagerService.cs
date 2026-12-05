using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Threading;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Inference.Contracts;

namespace DanzudoEnhancer.Core.Inference;

public sealed class ModelManagerService : IDisposable
{
    private readonly AssetPaths _paths;
    private readonly HttpClient _httpClient;
    private readonly bool _ownsHttpClient;
    private readonly ConcurrentDictionary<string, bool> _activeDownloads = new(StringComparer.OrdinalIgnoreCase);

    public ModelManagerService(AssetPaths? paths = null, HttpClient? httpClient = null)
    {
        _paths = paths ?? AssetPaths.Default;
        if (httpClient != null)
        {
            _httpClient = httpClient;
            _ownsHttpClient = false;
        }
        else
        {
            _httpClient = new HttpClient
            {
                Timeout = Timeout.InfiniteTimeSpan
            };
            _httpClient.DefaultRequestHeaders.UserAgent.ParseAdd("DanzudoEnhancer/1.0");
            _ownsHttpClient = true;
        }
    }

    public string GetModelLocalPath(ModelEntry entry) =>
        Path.Combine(_paths.ModelsDir, entry.SubFolder, entry.FileName);

    public string? ResolveInstalledModelPath(string modelId)
    {
        var entry = ModelCatalog.FindModel(modelId);
        if (entry == null) return null;

        string managedPath = GetModelLocalPath(entry);
        if (File.Exists(managedPath) && new FileInfo(managedPath).Length > 0)
            return managedPath;

        return _paths.FindModelFile(entry.SubFolder, entry.FileName);
    }

    public ModelInstallStatus GetStatus(string modelId)
    {
        if (_activeDownloads.ContainsKey(modelId))
            return ModelInstallStatus.Downloading;

        var entry = ModelCatalog.FindModel(modelId);
        if (entry == null)
            return ModelInstallStatus.NotInstalled;

        string? resolved = ResolveInstalledModelPath(modelId);
        if (string.IsNullOrEmpty(resolved) || !File.Exists(resolved))
            return ModelInstallStatus.NotInstalled;

        if (new FileInfo(resolved).Length == 0)
            return ModelInstallStatus.Corrupted;

        return ModelInstallStatus.Installed;
    }

    public async Task<string> DownloadModelAsync(
        string modelId,
        IProgress<ModelDownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        var entry = ModelCatalog.FindModel(modelId)
            ?? throw new ArgumentException($"Modelo '{modelId}' não encontrado no catálogo.", nameof(modelId));

        if (!_activeDownloads.TryAdd(entry.Id, true))
            throw new InvalidOperationException($"O modelo '{entry.DisplayName}' já está sendo baixado.");

        try
        {
            _paths.EnsureDirectories();
            string finalPath = GetModelLocalPath(entry);
            string? dir = Path.GetDirectoryName(finalPath);
            if (!string.IsNullOrWhiteSpace(dir))
                Directory.CreateDirectory(dir);

            bool isZipBundle =
                entry.DownloadUrl.EndsWith(".zip", StringComparison.OrdinalIgnoreCase) &&
                !entry.FileName.EndsWith(".zip", StringComparison.OrdinalIgnoreCase);

            string partPath = isZipBundle ? finalPath + ".zip.part" : finalPath + ".part";
            long existingBytes = File.Exists(partPath) ? new FileInfo(partPath).Length : 0;

            using var request = new HttpRequestMessage(HttpMethod.Get, entry.DownloadUrl);
            if (existingBytes > 0)
            {
                request.Headers.Range = new RangeHeaderValue(existingBytes, null);
            }

            LoggerService.Instance.LogInfo($"Baixando modelo '{entry.DisplayName}' ({entry.FileName})...");
            progress?.Report(new ModelDownloadProgress(entry.Id, existingBytes, 0, 0, 0, "Conectando ao servidor..."));

            using var response = await _httpClient.SendAsync(
                request,
                HttpCompletionOption.ResponseHeadersRead,
                cancellationToken).ConfigureAwait(false);

            bool isResumed = response.StatusCode == HttpStatusCode.PartialContent && existingBytes > 0;
            if (!response.IsSuccessStatusCode && !(response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable && existingBytes > 0))
            {
                response.EnsureSuccessStatusCode();
            }

            long totalBytes;
            long downloadedBytes;
            FileMode fileMode;

            if (isResumed)
            {
                long contentLen = response.Content.Headers.ContentLength ?? 0;
                totalBytes = response.Content.Headers.ContentRange?.Length ?? (existingBytes + contentLen);
                downloadedBytes = existingBytes;
                fileMode = FileMode.Append;
            }
            else if (response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable && existingBytes > 0)
            {
                totalBytes = existingBytes;
                downloadedBytes = existingBytes;
                fileMode = FileMode.Append;
            }
            else
            {
                totalBytes = response.Content.Headers.ContentLength ?? (long)(entry.EstimatedSizeMb * 1024 * 1024);
                downloadedBytes = 0;
                fileMode = FileMode.Create;
            }

            if (response.StatusCode != HttpStatusCode.RequestedRangeNotSatisfiable)
            {
                await using var netStream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
                await using var fileStream = new FileStream(partPath, fileMode, FileAccess.Write, FileShare.None, 81920, useAsync: true);

                byte[] buffer = new byte[81920];
                var sw = Stopwatch.StartNew();
                long sessionBytes = 0;
                long lastReportMs = 0;

                int read;
                while ((read = await netStream.ReadAsync(buffer.AsMemory(0, buffer.Length), cancellationToken).ConfigureAwait(false)) > 0)
                {
                    await fileStream.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
                    downloadedBytes += read;
                    sessionBytes += read;

                    long nowMs = sw.ElapsedMilliseconds;
                    if (nowMs - lastReportMs >= 100 || (totalBytes > 0 && downloadedBytes >= totalBytes))
                    {
                        lastReportMs = nowMs;
                        double speedMb = sw.Elapsed.TotalSeconds > 0.05
                            ? (sessionBytes / (1024.0 * 1024.0)) / sw.Elapsed.TotalSeconds
                            : 0.0;
                        double ratio = totalBytes > 0 ? Math.Clamp((double)downloadedBytes / totalBytes, 0.0, 1.0) : 0.0;
                        string status = $"Baixando... {downloadedBytes / (1024.0 * 1024.0):0.1} MB" +
                                        (totalBytes > 0 ? $" / {totalBytes / (1024.0 * 1024.0):0.1} MB" : "");
                        progress?.Report(new ModelDownloadProgress(entry.Id, downloadedBytes, totalBytes, ratio, speedMb, status));
                    }
                }
            }

            if (isZipBundle)
            {
                progress?.Report(new ModelDownloadProgress(entry.Id, downloadedBytes, totalBytes, 1.0, 0, "Extraindo pacote ZIP..."));
                await ExtractZipBundleAsync(partPath, entry, finalPath, cancellationToken).ConfigureAwait(false);
                try { if (File.Exists(partPath)) File.Delete(partPath); } catch { }
            }
            else
            {
                progress?.Report(new ModelDownloadProgress(entry.Id, downloadedBytes, totalBytes, 1.0, 0, "Verificando integridade SHA-256..."));

                string computedSha256 = await ComputeSha256Async(partPath, cancellationToken).ConfigureAwait(false);
                if (!string.IsNullOrWhiteSpace(entry.ExpectedSha256) &&
                    !string.Equals(computedSha256, entry.ExpectedSha256.Trim(), StringComparison.OrdinalIgnoreCase))
                {
                    try { File.Delete(partPath); } catch { }
                    throw new InvalidDataException($"Falha na verificação SHA-256 de '{entry.FileName}'. Esperado: {entry.ExpectedSha256}, Obtido: {computedSha256}.");
                }

                File.Move(partPath, finalPath, overwrite: true);
                await File.WriteAllTextAsync(finalPath + ".sha256", computedSha256, cancellationToken).ConfigureAwait(false);
            }

            progress?.Report(new ModelDownloadProgress(entry.Id, downloadedBytes, totalBytes, 1.0, 0, "Instalado"));
            LoggerService.Instance.LogInfo($"Modelo '{entry.DisplayName}' instalado com sucesso em: {finalPath}");
            return finalPath;
        }
        finally
        {
            _activeDownloads.TryRemove(entry.Id, out _);
        }
    }

    public async Task<bool> VerifyModelIntegrityAsync(string modelId, CancellationToken cancellationToken = default)
    {
        var entry = ModelCatalog.FindModel(modelId);
        if (entry == null) return false;

        string? localPath = ResolveInstalledModelPath(modelId);
        if (string.IsNullOrEmpty(localPath) || !File.Exists(localPath))
            return false;

        string? expected = entry.ExpectedSha256;
        string sidecarPath = localPath + ".sha256";
        if (string.IsNullOrWhiteSpace(expected) && File.Exists(sidecarPath))
        {
            expected = (await File.ReadAllTextAsync(sidecarPath, cancellationToken).ConfigureAwait(false)).Trim();
        }

        if (string.IsNullOrWhiteSpace(expected))
            return new FileInfo(localPath).Length > 0;

        string actual = await ComputeSha256Async(localPath, cancellationToken).ConfigureAwait(false);
        return string.Equals(actual, expected, StringComparison.OrdinalIgnoreCase);
    }

    public bool DeleteModel(string modelId)
    {
        var entry = ModelCatalog.FindModel(modelId);
        if (entry == null || _activeDownloads.ContainsKey(modelId))
            return false;

        bool deleted = false;
        string managed = GetModelLocalPath(entry);
        foreach (string path in new[] { managed, managed + ".sha256", managed + ".part", managed + ".zip.part" })
        {
            if (File.Exists(path))
            {
                File.Delete(path);
                deleted = true;
            }
        }

        if (deleted)
            LoggerService.Instance.LogInfo($"Modelo '{entry.DisplayName}' removido do disco.");

        return deleted;
    }

    private async Task ExtractZipBundleAsync(
        string zipPath,
        ModelEntry primaryEntry,
        string primaryFinalPath,
        CancellationToken cancellationToken)
    {
        using ZipArchive archive = ZipFile.OpenRead(zipPath);

        ZipArchiveEntry? targetZipEntry = archive.Entries.FirstOrDefault(z =>
            !string.IsNullOrEmpty(z.Name) &&
            string.Equals(Path.GetFileName(z.FullName), primaryEntry.FileName, StringComparison.OrdinalIgnoreCase));

        if (targetZipEntry == null)
        {
            throw new InvalidDataException($"Arquivo '{primaryEntry.FileName}' não encontrado dentro do pacote ZIP baixado.");
        }

        await ExtractSingleZipEntryAsync(targetZipEntry, primaryEntry, primaryFinalPath, cancellationToken).ConfigureAwait(false);

        // Extract sibling models from the same release ZIP bundle so 1 download installs the whole family
        var siblings = ModelCatalog.Models.Where(other =>
            !string.Equals(other.Id, primaryEntry.Id, StringComparison.OrdinalIgnoreCase) &&
            string.Equals(other.DownloadUrl, primaryEntry.DownloadUrl, StringComparison.OrdinalIgnoreCase) &&
            GetStatus(other.Id) != ModelInstallStatus.Installed);

        foreach (var sibling in siblings)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ZipArchiveEntry? sibEntry = archive.Entries.FirstOrDefault(z =>
                !string.IsNullOrEmpty(z.Name) &&
                string.Equals(Path.GetFileName(z.FullName), sibling.FileName, StringComparison.OrdinalIgnoreCase));

            if (sibEntry == null) continue;

            string sibFinalPath = GetModelLocalPath(sibling);
            string? sibDir = Path.GetDirectoryName(sibFinalPath);
            if (!string.IsNullOrWhiteSpace(sibDir))
                Directory.CreateDirectory(sibDir);

            await ExtractSingleZipEntryAsync(sibEntry, sibling, sibFinalPath, cancellationToken).ConfigureAwait(false);
            LoggerService.Instance.LogInfo($"Modelo irmão '{sibling.DisplayName}' extraído do pacote ZIP em: {sibFinalPath}");
        }
    }

    private static async Task ExtractSingleZipEntryAsync(
        ZipArchiveEntry zipEntry,
        ModelEntry modelEntry,
        string finalPath,
        CancellationToken cancellationToken)
    {
        string extractTemp = finalPath + ".extracting";
        try
        {
            await using (var src = zipEntry.Open())
            await using (var dst = new FileStream(extractTemp, FileMode.Create, FileAccess.Write, FileShare.None, 81920, useAsync: true))
            {
                await src.CopyToAsync(dst, 81920, cancellationToken).ConfigureAwait(false);
            }

            string computedSha256 = await ComputeSha256Async(extractTemp, cancellationToken).ConfigureAwait(false);
            if (!string.IsNullOrWhiteSpace(modelEntry.ExpectedSha256) &&
                !string.Equals(computedSha256, modelEntry.ExpectedSha256.Trim(), StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException($"Falha na verificação SHA-256 de '{modelEntry.FileName}'. Esperado: {modelEntry.ExpectedSha256}, Obtido: {computedSha256}.");
            }

            File.Move(extractTemp, finalPath, overwrite: true);
            await File.WriteAllTextAsync(finalPath + ".sha256", computedSha256, cancellationToken).ConfigureAwait(false);
        }
        catch
        {
            try { if (File.Exists(extractTemp)) File.Delete(extractTemp); } catch { }
            throw;
        }
    }

    public static async Task<string> ComputeSha256Async(string filePath, CancellationToken cancellationToken = default)
    {
        await using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 81920, useAsync: true);
        byte[] hash = await SHA256.HashDataAsync(fs, cancellationToken).ConfigureAwait(false);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    public void Dispose()
    {
        if (_ownsHttpClient)
            _httpClient.Dispose();
    }
}
