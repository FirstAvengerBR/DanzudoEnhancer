using System.Threading.Tasks;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Media;
using Xunit;

namespace DanzudoEnhancer.Tests;

public class HardwareAndFFmpegTests
{
    [Fact]
    public void HardwareDetector_ShouldReturnRealRamAndGpuInfo()
    {
        var info = HardwareDetector.DetectHardware();

        Assert.False(string.IsNullOrWhiteSpace(info.GpuName));
        Assert.False(string.IsNullOrWhiteSpace(info.CpuName));
        Assert.True(info.TotalRamGb > 1.0, $"RAM detectada inválida: {info.TotalRamGb}");
        Assert.DoesNotContain("KB Page", info.TotalMemory);
        Assert.True(info.LogicalCores >= 1);
        Assert.True(info.RecommendedTileSize >= 512);
    }

    [Fact]
    public async Task FFmpegService_ShouldFindSystemFFmpegAndDetectCapabilities()
    {
        var ffmpeg = new FFmpegService(AssetPaths.Default);

        Assert.True(ffmpeg.IsFFmpegAvailable, "FFmpeg deve ser localizado no PATH do sistema.");
        Assert.True(ffmpeg.IsFFprobeAvailable, "FFprobe deve ser localizado no PATH do sistema.");

        var caps = await ffmpeg.ProbeCapabilitiesAsync();
        Assert.NotEmpty(caps.VideoEncoders);
        Assert.Contains("libx264", caps.VideoEncoders);
    }

    [Fact]
    public void FFmpegService_ParseProbeJson_ShouldIgnoreAttachedPicAndParseFps()
    {
        const string sampleJson = """
        {
          "streams": [
            {
              "index": 0,
              "codec_type": "video",
              "codec_name": "hevc",
              "width": 1920,
              "height": 1080,
              "avg_frame_rate": "24000/1001",
              "r_frame_rate": "24000/1001",
              "nb_frames": "240",
              "disposition": { "attached_pic": 0 }
            },
            {
              "index": 1,
              "codec_type": "video",
              "codec_name": "mjpeg",
              "width": 640,
              "height": 360,
              "avg_frame_rate": "0/0",
              "r_frame_rate": "90000/1",
              "disposition": { "attached_pic": 1 }
            },
            {
              "index": 2,
              "codec_type": "audio",
              "codec_name": "opus"
            }
          ],
          "format": {
            "duration": "10.010"
          }
        }
        """;

        var info = FFmpegService.ParseProbeJson(sampleJson);

        Assert.Equal(1920, info.Width);
        Assert.Equal(1080, info.Height);
        Assert.Equal("hevc", info.VideoCodec);
        Assert.InRange(info.Fps, 23.95, 24.00);
        Assert.Equal(240, info.TotalFrames);
        Assert.True(info.HasAudio);
    }

    [Fact]
    public void FFmpegService_BuildEncoderArguments_ShouldSupportNvencBlackwellAndCpuEncoders()
    {
        string av1 = FFmpegService.BuildEncoderArguments("av1_nvenc", 18);
        Assert.Contains("-c:v av1_nvenc", av1);
        Assert.Contains("-tune uhq", av1);
        Assert.Contains("p010le", av1);

        string hevc10 = FFmpegService.BuildEncoderArguments("hevc_nvenc", 17);
        Assert.Contains("-c:v hevc_nvenc", hevc10);
        Assert.Contains("-profile:v main10", hevc10);

        string hevc422 = FFmpegService.BuildEncoderArguments("hevc_nvenc_422", 16);
        Assert.Contains("-c:v hevc_nvenc", hevc422);
        Assert.Contains("p210le", hevc422);
        Assert.Contains("-profile:v rext", hevc422);

        string h264 = FFmpegService.BuildEncoderArguments("h264_nvenc", 19);
        Assert.Contains("-c:v h264_nvenc", h264);

        string cpu = FFmpegService.BuildEncoderArguments("libx264", 17, "slow");
        Assert.Contains("-c:v libx264", cpu);
        Assert.Contains("-preset slow", cpu);
    }
}
