using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Configuration;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Media;

public record VideoInfo(
    int Width,
    int Height,
    double Fps,
    int TotalFrames,
    TimeSpan Duration,
    string VideoCodec,
    bool HasAudio,
    string AudioCodec = ""
);

public record FFmpegCapabilities(
    IReadOnlySet<string> VideoEncoders,
    IReadOnlySet<string> HwAccels
)
{
    public bool SupportsH264Nvenc => VideoEncoders.Contains("h264_nvenc");
    public bool SupportsHevcNvenc => VideoEncoders.Contains("hevc_nvenc");
    public bool SupportsAv1Nvenc => VideoEncoders.Contains("av1_nvenc");
    public bool SupportsH264Amf => VideoEncoders.Contains("h264_amf");
    public bool SupportsHevcAmf => VideoEncoders.Contains("hevc_amf");
    public bool SupportsSvtAv1 => VideoEncoders.Contains("libsvtav1");
    public bool SupportsProRes => VideoEncoders.Contains("prores_ks");
    public bool SupportsCudaHwAccel => HwAccels.Contains("cuda");

    public static FFmpegCapabilities Empty { get; } = new(
        new HashSet<string>(StringComparer.OrdinalIgnoreCase),
        new HashSet<string>(StringComparer.OrdinalIgnoreCase));
}

public class FFmpegService
{
    private static readonly Regex EncoderLineRegex = new(@"^\s*V[\.\w]{5}\s+([a-zA-Z0-9_\-]+)", RegexOptions.Compiled);

    private readonly AssetPaths _paths;
    private readonly SemaphoreSlim _capLock = new(1, 1);
    private FFmpegCapabilities? _capabilities;

    public string? FFmpegExePath { get; private set; }
    public string? FFprobeExePath { get; private set; }
    public FFmpegCapabilities Capabilities => _capabilities ?? FFmpegCapabilities.Empty;

    public FFmpegService(AssetPaths? paths = null)
    {
        _paths = paths ?? AssetPaths.Default;
        ResolvePaths();
    }

    public void ResolvePaths()
    {
        FFmpegExePath = null;
        FFprobeExePath = null;

        foreach (string root in _paths.GetToolSearchRoots())
        {
            if (!Directory.Exists(root)) continue;

            if (FFmpegExePath == null)
            {
                string p1 = Path.Combine(root, "ffmpeg", "bin", "ffmpeg.exe");
                string p2 = Path.Combine(root, "ffmpeg.exe");
                if (File.Exists(p1)) FFmpegExePath = p1;
                else if (File.Exists(p2)) FFmpegExePath = p2;
            }

            if (FFprobeExePath == null)
            {
                string p1 = Path.Combine(root, "ffmpeg", "bin", "ffprobe.exe");
                string p2 = Path.Combine(root, "ffprobe.exe");
                if (File.Exists(p1)) FFprobeExePath = p1;
                else if (File.Exists(p2)) FFprobeExePath = p2;
            }
        }

        FFmpegExePath ??= AssetPaths.FindExecutableInPath("ffmpeg");
        FFprobeExePath ??= AssetPaths.FindExecutableInPath("ffprobe");
    }

    public bool IsFFmpegAvailable => !string.IsNullOrEmpty(FFmpegExePath) && File.Exists(FFmpegExePath);
    public bool IsFFprobeAvailable => !string.IsNullOrEmpty(FFprobeExePath) && File.Exists(FFprobeExePath);

    public async Task<FFmpegCapabilities> ProbeCapabilitiesAsync(CancellationToken cancellationToken = default)
    {
        if (_capabilities != null)
            return _capabilities;

        await _capLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (_capabilities != null)
                return _capabilities;

            if (!IsFFmpegAvailable)
            {
                _capabilities = FFmpegCapabilities.Empty;
                return _capabilities;
            }

            var encoders = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var hwAccels = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            var encRes = await RunProcessCaptureAsync(FFmpegExePath!, "-hide_banner -encoders", cancellationToken).ConfigureAwait(false);
            if (encRes.ExitCode == 0)
            {
                using var sr = new StringReader(encRes.StdOut);
                string? line;
                while ((line = sr.ReadLine()) != null)
                {
                    var match = EncoderLineRegex.Match(line);
                    if (match.Success)
                        encoders.Add(match.Groups[1].Value);
                }
            }

            var hwRes = await RunProcessCaptureAsync(FFmpegExePath!, "-hide_banner -hwaccels", cancellationToken).ConfigureAwait(false);
            if (hwRes.ExitCode == 0)
            {
                using var sr = new StringReader(hwRes.StdOut);
                string? line;
                bool headerPassed = false;
                while ((line = sr.ReadLine()) != null)
                {
                    string trimmed = line.Trim();
                    if (string.IsNullOrEmpty(trimmed)) continue;
                    if (!headerPassed)
                    {
                        if (trimmed.Contains("Hardware acceleration", StringComparison.OrdinalIgnoreCase))
                            headerPassed = true;
                        continue;
                    }
                    hwAccels.Add(trimmed);
                }
            }

            _capabilities = new FFmpegCapabilities(encoders, hwAccels);
            return _capabilities;
        }
        finally
        {
            _capLock.Release();
        }
    }

    public IReadOnlyList<string> GetRecommendedCodecs(bool supportsHevc422 = false)
    {
        var caps = Capabilities;
        var list = new List<string>();

        if (caps.SupportsHevcNvenc) list.Add("hevc_nvenc");
        if (caps.SupportsAv1Nvenc) list.Add("av1_nvenc");
        if (caps.SupportsHevcNvenc && supportsHevc422) list.Add("hevc_nvenc_422");
        if (caps.SupportsH264Nvenc) list.Add("h264_nvenc");

        if (caps.SupportsHevcAmf) list.Add("hevc_amf");
        if (caps.SupportsH264Amf) list.Add("h264_amf");

        list.Add("libx264");
        list.Add("libx265");
        if (caps.SupportsSvtAv1 || caps.VideoEncoders.Count == 0)
            list.Add("libsvtav1");
        if (caps.SupportsProRes)
            list.Add("prores_ks");

        return list.Distinct(StringComparer.OrdinalIgnoreCase).ToList();
    }

    public async Task<VideoInfo> ProbeVideoAsync(string videoPath, CancellationToken cancellationToken = default)
    {
        if (!IsFFprobeAvailable)
            throw new FileNotFoundException("Executável 'ffprobe.exe' não foi encontrado no sistema ou na pasta tools.");

        string args = $"-v error -print_format json -show_format -show_streams \"{videoPath}\"";
        var res = await RunProcessCaptureAsync(FFprobeExePath!, args, cancellationToken).ConfigureAwait(false);

        if (res.ExitCode != 0 || string.IsNullOrWhiteSpace(res.StdOut))
        {
            throw new InvalidOperationException($"Falha ao analisar vídeo com ffprobe (código {res.ExitCode}): {res.StdErr.Trim()}");
        }

        return ParseProbeJson(res.StdOut);
    }

    public static VideoInfo ParseProbeJson(string jsonOutput)
    {
        using var doc = JsonDocument.Parse(jsonOutput);
        var root = doc.RootElement;

        int width = 0;
        int height = 0;
        double fps = 0.0;
        int totalFrames = 0;
        double durationSeconds = 0.0;
        string videoCodec = "desconhecido";
        string audioCodec = "";
        bool hasAudio = false;
        bool foundVideoStream = false;

        if (root.TryGetProperty("streams", out var streams))
        {
            foreach (var stream in streams.EnumerateArray())
            {
                string codecType = stream.TryGetProperty("codec_type", out var ct) ? ct.GetString() ?? "" : "";
                if (codecType == "video" && !foundVideoStream)
                {
                    if (stream.TryGetProperty("disposition", out var disp) &&
                        disp.TryGetProperty("attached_pic", out var attachedPic) &&
                        attachedPic.ValueKind == JsonValueKind.Number &&
                        attachedPic.GetInt32() == 1)
                    {
                        continue;
                    }

                    foundVideoStream = true;
                    if (stream.TryGetProperty("width", out var w) && w.TryGetInt32(out int wVal)) width = wVal;
                    if (stream.TryGetProperty("height", out var h) && h.TryGetInt32(out int hVal)) height = hVal;
                    if (stream.TryGetProperty("codec_name", out var cn)) videoCodec = cn.GetString() ?? "h264";

                    fps = ParseFraction(stream, "avg_frame_rate");
                    if (fps <= 0.0 || fps > 1000.0)
                    {
                        double rFps = ParseFraction(stream, "r_frame_rate");
                        if (rFps > 0.0 && rFps <= 1000.0) fps = rFps;
                    }

                    if (stream.TryGetProperty("nb_frames", out var nbf) &&
                        int.TryParse(nbf.GetString(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int nbfVal))
                    {
                        totalFrames = nbfVal;
                    }
                }
                else if (codecType == "audio")
                {
                    if (!hasAudio && stream.TryGetProperty("codec_name", out var acn))
                        audioCodec = acn.GetString() ?? "";
                    hasAudio = true;
                }
            }
        }

        if (root.TryGetProperty("format", out var format))
        {
            if (format.TryGetProperty("duration", out var dur) &&
                double.TryParse(dur.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out double dVal) &&
                dVal > 0)
            {
                durationSeconds = dVal;
            }
        }

        if (fps <= 0.0) fps = 30.0;
        if (totalFrames <= 0 && durationSeconds > 0)
        {
            totalFrames = (int)Math.Round(durationSeconds * fps);
        }

        return new VideoInfo(
            width > 0 ? width : 1920,
            height > 0 ? height : 1080,
            fps,
            Math.Max(1, totalFrames),
            TimeSpan.FromSeconds(Math.Max(0, durationSeconds)),
            videoCodec,
            hasAudio,
            audioCodec
        );
    }

    private static double ParseFraction(JsonElement stream, string propertyName)
    {
        if (!stream.TryGetProperty(propertyName, out var prop))
            return 0.0;

        string? raw = prop.GetString();
        if (string.IsNullOrWhiteSpace(raw))
            return 0.0;

        var parts = raw.Split('/');
        if (parts.Length == 2 &&
            double.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out double num) &&
            double.TryParse(parts[1], NumberStyles.Float, CultureInfo.InvariantCulture, out double den) &&
            den > 0)
        {
            return num / den;
        }

        return double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out double val) ? val : 0.0;
    }

    /// <summary>
    /// Extracts a single video frame into memory as a BGR Mat without writing temporary files.
    /// </summary>
    public async Task<Mat?> ExtractSingleFrameAsync(
        string videoPath,
        double timestampSeconds = 0.0,
        CancellationToken cancellationToken = default)
    {
        if (!IsFFmpegAvailable || !File.Exists(videoPath))
            return null;

        string ts = Math.Max(0.0, timestampSeconds).ToString("0.###", CultureInfo.InvariantCulture);
        string args = $"-hide_banner -loglevel error -ss {ts} -i \"{videoPath}\" -frames:v 1 -f image2pipe -vcodec png pipe:1";

        var startInfo = new ProcessStartInfo
        {
            FileName = FFmpegExePath!,
            Arguments = args,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        using var proc = new Process { StartInfo = startInfo };
        if (!proc.Start())
            return null;

        using var reg = cancellationToken.Register(() => TryKillProcessTree(proc));

        using var ms = new MemoryStream();
        Task copyTask = proc.StandardOutput.BaseStream.CopyToAsync(ms, cancellationToken);
        Task<string> errTask = proc.StandardError.ReadToEndAsync(cancellationToken);

        await Task.WhenAll(copyTask, errTask).ConfigureAwait(false);
        await proc.WaitForExitAsync(cancellationToken).ConfigureAwait(false);

        if (proc.ExitCode != 0 || ms.Length == 0)
            return null;

        Mat decoded = Cv2.ImDecode(ms.ToArray(), ImreadModes.Color);
        if (decoded.Empty())
        {
            decoded.Dispose();
            return null;
        }

        return decoded;
    }

    public async Task ExtractAudioAsync(string videoPath, string outputAudioPath, CancellationToken cancellationToken = default)
    {
        if (!IsFFmpegAvailable)
            throw new FileNotFoundException("Executável 'ffmpeg.exe' não foi encontrado.");

        string args = $"-hide_banner -y -i \"{videoPath}\" -vn -c:a copy \"{outputAudioPath}\"";
        var res = await RunProcessCaptureAsync(FFmpegExePath!, args, cancellationToken).ConfigureAwait(false);
        if (res.ExitCode != 0)
        {
            // Fallback to AAC inside container if stream copy fails
            string fallbackArgs = $"-hide_banner -y -i \"{videoPath}\" -vn -c:a aac -b:a 192k \"{outputAudioPath}\"";
            var fb = await RunProcessCaptureAsync(FFmpegExePath!, fallbackArgs, cancellationToken).ConfigureAwait(false);
            if (fb.ExitCode != 0)
                throw new InvalidOperationException($"Falha ao extrair áudio (código {fb.ExitCode}): {fb.StdErr.Trim()}");
        }
    }

    public async Task MuxAudioVideoAsync(
        string videoStreamPath,
        string? audioPath,
        string finalOutputPath,
        CancellationToken cancellationToken = default)
    {
        if (!IsFFmpegAvailable)
            throw new FileNotFoundException("Executável 'ffmpeg.exe' não foi encontrado.");

        string args;
        if (!string.IsNullOrEmpty(audioPath) && File.Exists(audioPath))
        {
            args = $"-hide_banner -y -i \"{videoStreamPath}\" -i \"{audioPath}\" -c:v copy -c:a copy -map 0:v:0 -map 1:a:0? -shortest \"{finalOutputPath}\"";
            var res = await RunProcessCaptureAsync(FFmpegExePath!, args, cancellationToken).ConfigureAwait(false);
            if (res.ExitCode == 0) return;

            // Retry transcoding audio to AAC if container doesn't accept raw audio codec copy
            string fallbackArgs = $"-hide_banner -y -i \"{videoStreamPath}\" -i \"{audioPath}\" -c:v copy -c:a aac -b:a 192k -map 0:v:0 -map 1:a:0? -shortest \"{finalOutputPath}\"";
            var fb = await RunProcessCaptureAsync(FFmpegExePath!, fallbackArgs, cancellationToken).ConfigureAwait(false);
            if (fb.ExitCode == 0) return;
        }
        else
        {
            args = $"-hide_banner -y -i \"{videoStreamPath}\" -c:v copy \"{finalOutputPath}\"";
            var res = await RunProcessCaptureAsync(FFmpegExePath!, args, cancellationToken).ConfigureAwait(false);
            if (res.ExitCode == 0) return;
        }

        File.Copy(videoStreamPath, finalOutputPath, overwrite: true);
    }

    public async Task ExtractFramesAsync(
        string videoPath,
        string outputFolder,
        int totalFrames = 0,
        IProgress<double>? progress = null,
        Action<double>? fpsCallback = null,
        Action<string>? logCallback = null,
        CancellationToken cancellationToken = default)
    {
        if (!IsFFmpegAvailable)
            throw new FileNotFoundException("Executável 'ffmpeg.exe' não foi encontrado.");

        await ProbeCapabilitiesAsync(cancellationToken).ConfigureAwait(false);

        Directory.CreateDirectory(outputFolder);
        string pattern = Path.Combine(outputFolder, "frame_%08d.png");
        string hwAccelPrefix = Capabilities.SupportsCudaHwAccel ? "-hwaccel cuda " : "";
        string args = $"-hide_banner -y {hwAccelPrefix}-i \"{videoPath}\" -fps_mode passthrough -progress pipe:1 -nostats \"{pattern}\"";

        await RunFFmpegWithProgressAsync(args, totalFrames, progress, fpsCallback, logCallback, cancellationToken).ConfigureAwait(false);
    }

    public static string BuildEncoderArguments(string codec, int crf, string preset = "medium")
    {
        int clampedCrf = Math.Clamp(crf, 0, 51);
        string safePreset = string.IsNullOrWhiteSpace(preset) ? "medium" : preset;

        return (codec ?? "libx264").Trim().ToLowerInvariant() switch
        {
            "av1_nvenc" => $"-c:v av1_nvenc -preset p7 -tune uhq -rc vbr -cq {clampedCrf} -b:v 0 -spatial-aq 1 -temporal-aq 1 -pix_fmt p010le",
            "hevc_nvenc" => $"-c:v hevc_nvenc -preset p7 -tune hq -rc vbr -cq {clampedCrf} -b:v 0 -spatial-aq 1 -temporal-aq 1 -pix_fmt p010le -profile:v main10",
            "hevc_nvenc_422" => $"-c:v hevc_nvenc -preset p7 -tune hq -rc vbr -cq {clampedCrf} -b:v 0 -spatial-aq 1 -temporal-aq 1 -pix_fmt p210le -profile:v rext",
            "h264_nvenc" => $"-c:v h264_nvenc -preset p7 -tune hq -rc vbr -cq {clampedCrf} -b:v 0 -spatial-aq 1 -temporal-aq 1 -pix_fmt yuv420p",
            "libx265" => $"-c:v libx265 -crf {clampedCrf} -preset {safePreset} -pix_fmt yuv420p10le",
            "libsvtav1" => $"-c:v libsvtav1 -crf {clampedCrf} -preset 6 -pix_fmt yuv420p10le",
            "prores_ks" => "-c:v prores_ks -profile:v 3 -vendor apl0 -pix_fmt yuv422p10le",
            "h264_amf" => $"-c:v h264_amf -rc cqp -qp_i {clampedCrf} -qp_p {clampedCrf} -pix_fmt yuv420p",
            "hevc_amf" => $"-c:v hevc_amf -rc cqp -qp_i {clampedCrf} -qp_p {clampedCrf} -pix_fmt yuv420p",
            _ => $"-c:v libx264 -crf {clampedCrf} -preset {safePreset} -pix_fmt yuv420p"
        };
    }

    public static bool IsNvdecFriendlyCodec(string? videoCodec)
    {
        if (string.IsNullOrWhiteSpace(videoCodec)) return false;
        return videoCodec.Trim().ToLowerInvariant() switch
        {
            "h264" or "hevc" or "h265" or "av1" or "vp9" or "vp8" or "mpeg2video" or "vc1" or "mjpeg" => true,
            _ => false
        };
    }

    public static string ResolveOutputVideoPath(string outputPath, string codec)
    {
        if (string.IsNullOrWhiteSpace(outputPath))
            return outputPath;

        if (string.Equals(codec?.Trim(), "prores_ks", StringComparison.OrdinalIgnoreCase))
        {
            string ext = Path.GetExtension(outputPath).ToLowerInvariant();
            if (ext != ".mov" && ext != ".mkv")
                return Path.ChangeExtension(outputPath, ".mov");
        }

        return outputPath;
    }

    public static (string SsArg, string DurationArg) BuildTrimInputArguments(double? startSeconds, double? endSeconds)
    {
        double start = Math.Max(0.0, startSeconds ?? 0.0);
        string ssArg = start > 0.001
            ? $"-ss {start.ToString("0.###", CultureInfo.InvariantCulture)} "
            : "";

        string tArg = "";
        if (endSeconds.HasValue)
        {
            double dur = endSeconds.Value - start;
            if (dur > 0.01)
                tArg = $"-t {dur.ToString("0.###", CultureInfo.InvariantCulture)} ";
        }

        return (ssArg, tArg);
    }

    public static string ResolveAudioStreamArgs(string outputPath, string? sourceAudioCodec, bool isTrimmed, string? videoCodec = null)
    {
        string ext = Path.GetExtension(outputPath).ToLowerInvariant();
        string src = (sourceAudioCodec ?? "").Trim().ToLowerInvariant();
        bool isProRes = string.Equals(videoCodec?.Trim(), "prores_ks", StringComparison.OrdinalIgnoreCase);

        if (isTrimmed)
        {
            if (ext == ".webm") return "-c:a libopus -b:a 160k";
            if (isProRes && ext == ".mov") return "-c:a pcm_s16le";
            return "-c:a aac -b:a 192k";
        }

        if (ext == ".mkv")
            return "-c:a copy";

        if (ext == ".webm")
            return (src is "opus" or "vorbis") ? "-c:a copy" : "-c:a libopus -b:a 160k";

        if (ext == ".mov")
        {
            if (src is "aac" or "alac" || src.StartsWith("pcm_", StringComparison.Ordinal))
                return "-c:a copy";
            return isProRes ? "-c:a pcm_s16le" : "-c:a aac -b:a 256k";
        }

        // Default MP4 / M4V
        if (src is "aac" or "mp3" or "ac3" or "eac3" or "alac" or "opus")
            return "-c:a copy";

        return "-c:a aac -b:a 192k";
    }

    /// <summary>
    /// Starts an FFmpeg zero-disk decoder streaming raw bgr24 video frames to stdout (with NVDEC when supported).
    /// </summary>
    public Process StartRawVideoDecoderProcess(
        string inputPath,
        VideoInfo info,
        double? startSeconds = null,
        double? endSeconds = null)
    {
        if (!IsFFmpegAvailable)
            throw new FileNotFoundException("Executável 'ffmpeg.exe' não foi encontrado.");

        string hwPrefix = Capabilities.SupportsCudaHwAccel && IsNvdecFriendlyCodec(info.VideoCodec)
            ? "-hwaccel cuda "
            : "";

        var (ssArg, tArg) = BuildTrimInputArguments(startSeconds, endSeconds);
        string args = $"-hide_banner -loglevel error {hwPrefix}{ssArg}-i \"{inputPath}\" {tArg}-an -sn -dn -fps_mode passthrough -f rawvideo -pix_fmt bgr24 pipe:1";

        var psi = new ProcessStartInfo
        {
            FileName = FFmpegExePath!,
            Arguments = args,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        var proc = new Process { StartInfo = psi };
        if (!proc.Start())
        {
            proc.Dispose();
            throw new InvalidOperationException("Falha ao iniciar o decodificador FFmpeg em modo streaming.");
        }

        return proc;
    }

    /// <summary>
    /// Starts an FFmpeg zero-disk encoder reading raw bgr24 frames from stdin and muxing source audio directly.
    /// </summary>
    public Process StartRawVideoEncoderProcess(
        int width,
        int height,
        double fps,
        string outputPath,
        string codec,
        int crf,
        string preset = "medium",
        string? audioSourcePath = null,
        string? sourceAudioCodec = null,
        double? startSeconds = null,
        double? endSeconds = null)
    {
        if (!IsFFmpegAvailable)
            throw new FileNotFoundException("Executável 'ffmpeg.exe' não foi encontrado.");

        string fpsStr = Math.Max(1.0, fps).ToString("0.###", CultureInfo.InvariantCulture);
        string encoderOptions = BuildEncoderArguments(codec, crf, preset);
        string padFilter = (width % 2 != 0 || height % 2 != 0)
            ? "-vf \"pad=ceil(iw/2)*2:ceil(ih/2)*2\" "
            : "";

        bool hasAudioInput = !string.IsNullOrEmpty(audioSourcePath) && File.Exists(audioSourcePath);
        bool isTrimmed = (startSeconds.HasValue && startSeconds.Value > 0.001) || endSeconds.HasValue;

        string audioInputPart = "";
        string mapAndAudioPart;
        if (hasAudioInput)
        {
            var (ssArg, tArg) = BuildTrimInputArguments(startSeconds, endSeconds);
            audioInputPart = $" {ssArg}{tArg}-i \"{audioSourcePath}\"";
            string audioCodecArgs = ResolveAudioStreamArgs(outputPath, sourceAudioCodec, isTrimmed, codec);
            mapAndAudioPart = $"-map 0:v:0 -map 1:a:0? {padFilter}{encoderOptions} {audioCodecArgs} -shortest";
        }
        else
        {
            mapAndAudioPart = $"-map 0:v:0 {padFilter}{encoderOptions} -an";
        }

        string ext = Path.GetExtension(outputPath).ToLowerInvariant();
        string fastStart = (ext is ".mp4" or ".m4v" or ".mov") ? " -movflags +faststart" : "";

        string args = $"-hide_banner -y -f rawvideo -pix_fmt bgr24 -s {width}x{height} -r {fpsStr} -i pipe:0{audioInputPart} {mapAndAudioPart}{fastStart} -progress pipe:1 -nostats \"{outputPath}\"";

        var psi = new ProcessStartInfo
        {
            FileName = FFmpegExePath!,
            Arguments = args,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        var proc = new Process { StartInfo = psi };
        if (!proc.Start())
        {
            proc.Dispose();
            throw new InvalidOperationException("Falha ao iniciar o codificador FFmpeg em modo streaming.");
        }

        return proc;
    }

    public async Task EncodeFramesAsync(
        string inputFolder,
        string outputVideoPath,
        double fps,
        string codec = "hevc_nvenc",
        int crf = 17,
        string preset = "medium",
        int totalFrames = 0,
        IProgress<double>? progress = null,
        Action<double>? fpsCallback = null,
        Action<string>? logCallback = null,
        CancellationToken cancellationToken = default)
    {
        if (!IsFFmpegAvailable)
            throw new FileNotFoundException("Executável 'ffmpeg.exe' não foi encontrado.");

        string inputPattern = ResolveFrameInputPattern(inputFolder);
        string fpsStr = Math.Max(1.0, fps).ToString("0.###", CultureInfo.InvariantCulture);
        string encoderOptions = BuildEncoderArguments(codec, crf, preset);

        string args = $"-hide_banner -y -framerate {fpsStr} -i \"{inputPattern}\" {encoderOptions} -progress pipe:1 -nostats \"{outputVideoPath}\"";

        await RunFFmpegWithProgressAsync(args, totalFrames, progress, fpsCallback, logCallback, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Encodes a still PNG image into AVIF using SVT-AV1 or libaom-av1 via FFmpeg.
    /// </summary>
    public async Task EncodeStillAvifAsync(
        string inputPngPath,
        string outputAvifPath,
        int quality = 90,
        CancellationToken cancellationToken = default)
    {
        if (!IsFFmpegAvailable)
            throw new FileNotFoundException("Executável 'ffmpeg.exe' não foi encontrado.");

        await ProbeCapabilitiesAsync(cancellationToken).ConfigureAwait(false);

        int crf = Math.Clamp((int)Math.Round((100 - Math.Clamp(quality, 50, 100)) * 0.75), 4, 40);
        string encoder = Capabilities.SupportsSvtAv1
            ? $"-c:v libsvtav1 -crf {crf} -preset 6 -still-picture 1 -pix_fmt yuv420p10le"
            : $"-c:v libaom-av1 -crf {crf} -still-picture 1 -pix_fmt yuv420p10le";

        string args = $"-hide_banner -y -i \"{inputPngPath}\" {encoder} \"{outputAvifPath}\"";
        var res = await RunProcessCaptureAsync(FFmpegExePath!, args, cancellationToken).ConfigureAwait(false);
        if (res.ExitCode != 0)
            throw new InvalidOperationException($"Falha ao exportar AVIF (código {res.ExitCode}): {res.StdErr.Trim()}");
    }

    private static string ResolveFrameInputPattern(string inputFolder)
    {
        if (File.Exists(Path.Combine(inputFolder, "frame_00000001.png")))
            return Path.Combine(inputFolder, "frame_%08d.png");

        if (File.Exists(Path.Combine(inputFolder, "00000001.png")))
            return Path.Combine(inputFolder, "%08d.png");

        string? first = Directory.EnumerateFiles(inputFolder, "*.png").OrderBy(f => f).FirstOrDefault();
        if (first != null)
        {
            string name = Path.GetFileName(first);
            if (name.StartsWith("frame_", StringComparison.OrdinalIgnoreCase))
                return Path.Combine(inputFolder, "frame_%08d.png");
            if (char.IsDigit(name[0]))
                return Path.Combine(inputFolder, "%08d.png");
        }

        return Path.Combine(inputFolder, "frame_%08d.png");
    }

    private static async Task<(int ExitCode, string StdOut, string StdErr)> RunProcessCaptureAsync(
        string exePath,
        string arguments,
        CancellationToken cancellationToken)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = exePath,
            Arguments = arguments,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        using var proc = new Process { StartInfo = startInfo };
        if (!proc.Start())
            throw new InvalidOperationException($"Falha ao iniciar processo: {exePath}");

        using var reg = cancellationToken.Register(() => TryKillProcessTree(proc));

        Task<string> outTask = proc.StandardOutput.ReadToEndAsync(cancellationToken);
        Task<string> errTask = proc.StandardError.ReadToEndAsync(cancellationToken);

        await Task.WhenAll(outTask, errTask).ConfigureAwait(false);
        await proc.WaitForExitAsync(cancellationToken).ConfigureAwait(false);

        return (proc.ExitCode, outTask.Result, errTask.Result);
    }

    private async Task RunFFmpegWithProgressAsync(
        string arguments,
        int totalFrames,
        IProgress<double>? progress,
        Action<double>? fpsCallback,
        Action<string>? logCallback,
        CancellationToken cancellationToken)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = FFmpegExePath!,
            Arguments = arguments,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        using var proc = new Process { StartInfo = startInfo };
        if (!proc.Start())
            throw new InvalidOperationException($"Falha ao iniciar FFmpeg: {FFmpegExePath}");

        using var reg = cancellationToken.Register(() => TryKillProcessTree(proc));

        var stderrTail = new Queue<string>(16);

        Task stdoutTask = Task.Run(async () =>
        {
            string? line;
            while ((line = await proc.StandardOutput.ReadLineAsync(cancellationToken).ConfigureAwait(false)) != null)
            {
                if (line.StartsWith("frame=", StringComparison.Ordinal))
                {
                    if (totalFrames > 0 &&
                        int.TryParse(line.AsSpan(6).Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int currentFrame))
                    {
                        progress?.Report(Math.Clamp((double)currentFrame / totalFrames, 0.0, 1.0));
                    }
                }
                else if (line.StartsWith("fps=", StringComparison.Ordinal))
                {
                    if (double.TryParse(line.AsSpan(4).Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double currentFps) &&
                        currentFps > 0)
                    {
                        fpsCallback?.Invoke(currentFps);
                    }
                }
            }
        }, cancellationToken);

        Task stderrTask = Task.Run(async () =>
        {
            string? line;
            while ((line = await proc.StandardError.ReadLineAsync(cancellationToken).ConfigureAwait(false)) != null)
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                logCallback?.Invoke(line);
                if (stderrTail.Count >= 12) stderrTail.Dequeue();
                stderrTail.Enqueue(line);
            }
        }, cancellationToken);

        await Task.WhenAll(stdoutTask, stderrTask).ConfigureAwait(false);
        await proc.WaitForExitAsync(cancellationToken).ConfigureAwait(false);

        if (proc.ExitCode != 0 && !cancellationToken.IsCancellationRequested)
        {
            string detail = stderrTail.Count > 0 ? $" Detalhes: {string.Join(" | ", stderrTail)}" : "";
            throw new InvalidOperationException($"FFmpeg encerrou com erro {proc.ExitCode}.{detail}");
        }
    }

    private static void TryKillProcessTree(Process proc)
    {
        try
        {
            if (!proc.HasExited)
                proc.Kill(entireProcessTree: true);
        }
        catch { }
    }
}
