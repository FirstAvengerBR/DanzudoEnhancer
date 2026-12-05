using System;
using System.IO;
using System.Linq;
using DanzudoEnhancer.Core.Media;
using DanzudoEnhancer.Core.Models;

namespace DanzudoEnhancer.Core.Configuration;

/// <summary>
/// Resolves output file paths using configurable naming templates ({name}, {scale}, {model}, {codec}, {date}, {preset})
/// and custom or relative output directories.
/// </summary>
public static class OutputPathResolver
{
    public static string ResolveOutputPath(
        string inputPath,
        AppSettings settings,
        bool isVideo,
        ProcessingCategory category,
        string modelId,
        string videoCodec,
        ImageExportFormat exportFormat = ImageExportFormat.Auto,
        string presetName = "")
    {
        if (string.IsNullOrWhiteSpace(inputPath))
            return string.Empty;

        string inputDir = Path.GetDirectoryName(inputPath) ?? AppDomain.CurrentDomain.BaseDirectory;
        string outputDir = !string.IsNullOrWhiteSpace(settings.CustomOutputDirectory)
            ? settings.CustomOutputDirectory
            : Path.Combine(inputDir, string.IsNullOrWhiteSpace(settings.DefaultOutputSubfolder) ? "output" : settings.DefaultOutputSubfolder);

        string baseName = Path.GetFileNameWithoutExtension(inputPath);
        string scaleTag = category == ProcessingCategory.Original
            ? "orig"
            : $"{category.GetScale()}x";
        string cleanModel = SanitizeToken(string.IsNullOrWhiteSpace(modelId) ? "ia" : modelId);
        string cleanCodec = SanitizeToken(string.IsNullOrWhiteSpace(videoCodec) ? "mp4" : videoCodec);
        string cleanPreset = SanitizeToken(presetName);
        string dateTag = DateTime.Now.ToString("yyyyMMdd");

        string template = string.IsNullOrWhiteSpace(settings.OutputNamingTemplate)
            ? "{name}_enhanced_{scale}"
            : settings.OutputNamingTemplate;

        string renderedName = template
            .Replace("{name}", baseName, StringComparison.OrdinalIgnoreCase)
            .Replace("{scale}", scaleTag, StringComparison.OrdinalIgnoreCase)
            .Replace("{model}", cleanModel, StringComparison.OrdinalIgnoreCase)
            .Replace("{codec}", cleanCodec, StringComparison.OrdinalIgnoreCase)
            .Replace("{date}", dateTag, StringComparison.OrdinalIgnoreCase)
            .Replace("{preset}", cleanPreset, StringComparison.OrdinalIgnoreCase);

        renderedName = SanitizeFileName(renderedName);
        if (string.IsNullOrWhiteSpace(renderedName))
            renderedName = $"{baseName}_enhanced";

        if (isVideo)
        {
            string rawVideoPath = Path.Combine(outputDir, renderedName + ".mp4");
            return FFmpegService.ResolveOutputVideoPath(rawVideoPath, videoCodec);
        }

        string origExt = Path.GetExtension(inputPath);
        if (string.IsNullOrWhiteSpace(origExt)) origExt = ".png";
        string rawPhotoPath = Path.Combine(outputDir, renderedName + origExt);

        if (exportFormat == ImageExportFormat.Auto)
            return rawPhotoPath;

        return ImageIoService.EnsureMatchingExtension(rawPhotoPath, exportFormat);
    }

    private static string SanitizeToken(string value)
    {
        if (string.IsNullOrWhiteSpace(value)) return "";
        char[] invalid = Path.GetInvalidFileNameChars();
        return new string(value.Trim().Select(c => invalid.Contains(c) || c == ' ' ? '_' : c).ToArray());
    }

    private static string SanitizeFileName(string value)
    {
        char[] invalid = Path.GetInvalidFileNameChars();
        string cleaned = new string(value.Select(c => invalid.Contains(c) ? '_' : c).ToArray()).Trim();
        while (cleaned.Contains("__", StringComparison.Ordinal))
            cleaned = cleaned.Replace("__", "_", StringComparison.Ordinal);
        return cleaned.Trim('_');
    }
}
