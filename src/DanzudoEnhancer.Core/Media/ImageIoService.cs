using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Filters;
using DanzudoEnhancer.Core.Models;
using ImageMagick;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Media;

public sealed class ImageMetadataBundle
{
    public byte[]? ExifBytes { get; set; }
    public byte[]? IccBytes { get; set; }
    public byte[]? XmpBytes { get; set; }
    public int SourceBitDepth { get; set; } = 8;
    public bool HadAlpha { get; set; }
    public string OriginalExtension { get; set; } = ".png";
}

public sealed class LoadedImagePackage : IDisposable
{
    public Mat BgrMat { get; }
    public Mat? AlphaMat { get; }
    public ImageMetadataBundle Metadata { get; }

    public LoadedImagePackage(Mat bgrMat, Mat? alphaMat, ImageMetadataBundle metadata)
    {
        BgrMat = bgrMat;
        AlphaMat = alphaMat;
        Metadata = metadata;
    }

    public void Dispose()
    {
        BgrMat.Dispose();
        AlphaMat?.Dispose();
    }
}

/// <summary>
/// High-fidelity image I/O powered by Magick.NET-Q16 (Apache 2.0), preserving Alpha channels,
/// 16-bit export, and EXIF/ICC/XMP metadata across PNG, PNG 16-bit, JPEG, WebP, TIFF 16-bit, and AVIF.
/// </summary>
public class ImageIoService
{
    public LoadedImagePackage LoadImageWithMetadata(string path)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"Arquivo de imagem não encontrado: {path}");

        string ext = Path.GetExtension(path).ToLowerInvariant();
        try
        {
            using var magick = new MagickImage(path);
            magick.AutoOrient();

            var meta = new ImageMetadataBundle
            {
                ExifBytes = magick.GetExifProfile()?.ToByteArray(),
                IccBytes = magick.GetColorProfile()?.ToByteArray(),
                XmpBytes = magick.GetXmpProfile()?.ToByteArray(),
                SourceBitDepth = (int)magick.Depth,
                OriginalExtension = ext
            };

            int w = (int)magick.Width;
            int h = (int)magick.Height;
            bool hasAlpha = magick.HasAlpha;

            byte[]? raw = magick.GetPixelsUnsafe().ToByteArray(0, 0, magick.Width, magick.Height, hasAlpha ? PixelMapping.BGRA : PixelMapping.BGR);
            if (raw == null || raw.Length == 0)
                throw new InvalidOperationException("Falha ao ler pixels via Magick.NET.");

            Mat bgr = new Mat(h, w, MatType.CV_8UC3);
            Mat? alpha = hasAlpha ? new Mat(h, w, MatType.CV_8UC1) : null;
            bool hasNonOpaqueAlpha = false;

            long bgrStep = bgr.Step();
            IntPtr bgrPtr = bgr.Data;
            long alphaStep = alpha?.Step() ?? 0;
            IntPtr alphaPtr = alpha?.Data ?? IntPtr.Zero;
            int channels = hasAlpha ? 4 : 3;

            unsafe
            {
                fixed (byte* rawPtr = raw)
                {
                    for (int y = 0; y < h; y++)
                    {
                        byte* srcRow = rawPtr + (long)y * w * channels;
                        byte* bRow = (byte*)bgrPtr.ToPointer() + y * bgrStep;
                        byte* aRow = hasAlpha ? (byte*)alphaPtr.ToPointer() + y * alphaStep : null;

                        for (int x = 0; x < w; x++)
                        {
                            int sIdx = x * channels;
                            int dIdx = x * 3;
                            bRow[dIdx] = srcRow[sIdx];
                            bRow[dIdx + 1] = srcRow[sIdx + 1];
                            bRow[dIdx + 2] = srcRow[sIdx + 2];

                            if (aRow != null)
                            {
                                byte a = srcRow[sIdx + 3];
                                aRow[x] = a;
                                if (a < 255) hasNonOpaqueAlpha = true;
                            }
                        }
                    }
                }
            }

            meta.HadAlpha = hasNonOpaqueAlpha;
            if (!hasNonOpaqueAlpha && alpha != null)
            {
                alpha.Dispose();
                alpha = null;
            }

            return new LoadedImagePackage(bgr, alpha, meta);
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogDebug($"Magick.NET fallback para OpenCV em '{Path.GetFileName(path)}': {ex.Message}");
            using Mat raw = Cv2.ImRead(path, ImreadModes.Unchanged);
            if (raw.Empty())
                throw new InvalidOperationException($"Falha ao decodificar a imagem: {path}");

            Mat bgr = FilterMatHelper.EnsureBgr8(raw, out bool disposeTemp);
            Mat ownedBgr = disposeTemp ? bgr : bgr.Clone();

            Mat? alphaMat = null;
            bool hadAlpha = false;
            if (raw.Channels() == 4 && raw.Depth() == MatType.CV_8U)
            {
                Mat[]? ch = null;
                try
                {
                    ch = Cv2.Split(raw);
                    alphaMat = ch[3].Clone();
                    hadAlpha = true;
                }
                finally
                {
                    FilterMatHelper.DisposeAll(ch);
                }
            }

            return new LoadedImagePackage(ownedBgr, alphaMat, new ImageMetadataBundle
            {
                SourceBitDepth = raw.Depth() == MatType.CV_16U ? 16 : 8,
                HadAlpha = hadAlpha,
                OriginalExtension = ext
            });
        }
    }

    public async Task<string> SaveImageWithMetadataAsync(
        Mat bgrMat,
        Mat? alphaMat,
        ImageMetadataBundle? metadata,
        ImageProcessingOptions options,
        FFmpegService? ffmpegService = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        ImageExportFormat format = ResolveExportFormat(options);
        string finalPath = EnsureMatchingExtension(options.OutputPath, format);

        string? outDir = Path.GetDirectoryName(finalPath);
        if (string.IsNullOrWhiteSpace(outDir))
            outDir = AppDomain.CurrentDomain.BaseDirectory;
        Directory.CreateDirectory(outDir);

        Mat bgr8 = FilterMatHelper.EnsureBgr8(bgrMat, out bool disposeBgr8);
        Mat? scaledAlpha = null;

        try
        {
            Mat? activeAlpha = null;
            bool supportsAlpha = format != ImageExportFormat.Jpeg;
            if (supportsAlpha && options.PreserveAlpha && alphaMat != null && !alphaMat.Empty())
            {
                if (alphaMat.Width != bgr8.Width || alphaMat.Height != bgr8.Height)
                {
                    scaledAlpha = new Mat();
                    Cv2.Resize(alphaMat, scaledAlpha, new OpenCvSharp.Size(bgr8.Width, bgr8.Height), 0, 0, InterpolationFlags.Cubic);
                    activeAlpha = scaledAlpha;
                }
                else
                {
                    activeAlpha = alphaMat;
                }
            }

            int w = bgr8.Width;
            int h = bgr8.Height;
            bool hasAlpha = activeAlpha != null;
            int channels = hasAlpha ? 4 : 3;
            byte[] interleaved = new byte[w * h * channels];

            long bgrStep = bgr8.Step();
            IntPtr bgrPtr = bgr8.Data;
            long alphaStep = activeAlpha?.Step() ?? 0;
            IntPtr alphaPtr = activeAlpha?.Data ?? IntPtr.Zero;

            unsafe
            {
                fixed (byte* dstPtr = interleaved)
                {
                    for (int y = 0; y < h; y++)
                    {
                        byte* bRow = (byte*)bgrPtr.ToPointer() + y * bgrStep;
                        byte* aRow = hasAlpha ? (byte*)alphaPtr.ToPointer() + y * alphaStep : null;
                        byte* outRow = dstPtr + (long)y * w * channels;

                        for (int x = 0; x < w; x++)
                        {
                            int sIdx = x * 3;
                            int dIdx = x * channels;
                            outRow[dIdx] = bRow[sIdx];
                            outRow[dIdx + 1] = bRow[sIdx + 1];
                            outRow[dIdx + 2] = bRow[sIdx + 2];
                            if (aRow != null)
                                outRow[dIdx + 3] = aRow[x];
                        }
                    }
                }
            }

            var readSettings = new PixelReadSettings(
                (uint)w,
                (uint)h,
                StorageType.Char,
                hasAlpha ? PixelMapping.BGRA : PixelMapping.BGR);

            using var outImg = new MagickImage();
            outImg.ReadPixels(interleaved, readSettings);

            AttachMetadata(outImg, metadata, options.PreserveMetadata, w, h);

            uint quality = (uint)Math.Clamp(options.ExportQuality, 50, 100);
            switch (format)
            {
                case ImageExportFormat.Png:
                    outImg.Format = hasAlpha ? MagickFormat.Png32 : MagickFormat.Png24;
                    outImg.Depth = 8;
                    break;

                case ImageExportFormat.Png16:
                    outImg.Format = hasAlpha ? MagickFormat.Png64 : MagickFormat.Png48;
                    outImg.Depth = 16;
                    break;

                case ImageExportFormat.Jpeg:
                    outImg.Format = MagickFormat.Jpeg;
                    outImg.Quality = quality;
                    if (quality >= 92)
                        outImg.Settings.SetDefine(MagickFormat.Jpeg, "sampling-factor", "4:4:4");
                    break;

                case ImageExportFormat.WebP:
                    outImg.Format = MagickFormat.WebP;
                    outImg.Quality = quality;
                    if (quality >= 100)
                        outImg.Settings.SetDefine(MagickFormat.WebP, "lossless", true);
                    break;

                case ImageExportFormat.Tiff16:
                    outImg.Format = MagickFormat.Tiff;
                    outImg.Depth = 16;
                    outImg.Settings.Compression = CompressionMethod.Zip;
                    break;

                case ImageExportFormat.Avif:
                    outImg.Format = MagickFormat.Avif;
                    outImg.Quality = quality;
                    try
                    {
                        await outImg.WriteAsync(finalPath, cancellationToken).ConfigureAwait(false);
                        return finalPath;
                    }
                    catch (Exception ex) when (ffmpegService != null && ffmpegService.IsFFmpegAvailable)
                    {
                        LoggerService.Instance.LogDebug($"Magick.NET AVIF fallback para FFmpeg: {ex.Message}");
                        string tempPng = Path.Combine(Path.GetTempPath(), $"danzudo_avif_{Guid.NewGuid():N}.png");
                        try
                        {
                            outImg.Format = hasAlpha ? MagickFormat.Png32 : MagickFormat.Png24;
                            await outImg.WriteAsync(tempPng, cancellationToken).ConfigureAwait(false);
                            await ffmpegService.EncodeStillAvifAsync(tempPng, finalPath, options.ExportQuality, cancellationToken).ConfigureAwait(false);
                            return finalPath;
                        }
                        finally
                        {
                            try { if (File.Exists(tempPng)) File.Delete(tempPng); } catch { }
                        }
                    }
            }

            await outImg.WriteAsync(finalPath, cancellationToken).ConfigureAwait(false);
            return finalPath;
        }
        finally
        {
            scaledAlpha?.Dispose();
            if (disposeBgr8) bgr8.Dispose();
        }
    }

    private static void AttachMetadata(MagickImage img, ImageMetadataBundle? metadata, bool preserve, int width, int height)
    {
        if (!preserve || metadata == null) return;

        if (metadata.ExifBytes != null && metadata.ExifBytes.Length > 0)
        {
            var exif = new ExifProfile(metadata.ExifBytes);
            exif.RemoveValue(ExifTag.Orientation);
            exif.SetValue(ExifTag.PixelXDimension, (Number)(uint)width);
            exif.SetValue(ExifTag.PixelYDimension, (Number)(uint)height);
            img.SetProfile(exif);

            // Also mirror key EXIF tags into native TIFF attributes and XMP XMLPacket so TIFF16 readers see camera Make/Model
            string? make = exif.GetValue(ExifTag.Make)?.Value;
            string? model = exif.GetValue(ExifTag.Model)?.Value;
            if (!string.IsNullOrWhiteSpace(make)) img.SetAttribute("tiff:make", make);
            if (!string.IsNullOrWhiteSpace(model)) img.SetAttribute("tiff:model", model);
            img.SetAttribute("tiff:software", "DanzudoEnhancer");

            if ((metadata.XmpBytes == null || metadata.XmpBytes.Length == 0) &&
                (!string.IsNullOrWhiteSpace(make) || !string.IsNullOrWhiteSpace(model)))
            {
                string escMake = System.Security.SecurityElement.Escape(make ?? string.Empty) ?? string.Empty;
                string escModel = System.Security.SecurityElement.Escape(model ?? string.Empty) ?? string.Empty;
                string xmpXml =
                    "<?xpacket begin=\"\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>" +
                    "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">" +
                    "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">" +
                    "<rdf:Description rdf:about=\"\" xmlns:tiff=\"http://ns.adobe.com/tiff/1.0/\">" +
                    (string.IsNullOrEmpty(escMake) ? "" : $"<tiff:Make>{escMake}</tiff:Make>") +
                    (string.IsNullOrEmpty(escModel) ? "" : $"<tiff:Model>{escModel}</tiff:Model>") +
                    "<tiff:Software>DanzudoEnhancer</tiff:Software>" +
                    "</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>";
                img.SetProfile(new XmpProfile(System.Text.Encoding.UTF8.GetBytes(xmpXml)));
            }
        }

        if (metadata.IccBytes != null && metadata.IccBytes.Length > 0)
            img.SetProfile(new ColorProfile(metadata.IccBytes));

        if (metadata.XmpBytes != null && metadata.XmpBytes.Length > 0)
            img.SetProfile(new XmpProfile(metadata.XmpBytes));
    }

    public static ImageExportFormat ResolveExportFormat(ImageProcessingOptions options)
    {
        if (options.ForceOutputPng)
            return ImageExportFormat.Png;

        if (options.ExportFormat != ImageExportFormat.Auto)
            return options.ExportFormat;

        string ext = Path.GetExtension(options.OutputPath).ToLowerInvariant();
        return ext switch
        {
            ".jpg" or ".jpeg" => ImageExportFormat.Jpeg,
            ".webp" => ImageExportFormat.WebP,
            ".avif" => ImageExportFormat.Avif,
            ".tif" or ".tiff" => ImageExportFormat.Tiff16,
            _ => ImageExportFormat.Png
        };
    }

    public static string EnsureMatchingExtension(string path, ImageExportFormat format)
    {
        string targetExt = format switch
        {
            ImageExportFormat.Jpeg => ".jpg",
            ImageExportFormat.WebP => ".webp",
            ImageExportFormat.Avif => ".avif",
            ImageExportFormat.Tiff16 => ".tiff",
            _ => ".png"
        };

        if (format == ImageExportFormat.Jpeg &&
            (path.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) || path.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase)))
            return path;

        if (path.EndsWith(targetExt, StringComparison.OrdinalIgnoreCase))
            return path;

        return Path.ChangeExtension(path, targetExt);
    }
}
