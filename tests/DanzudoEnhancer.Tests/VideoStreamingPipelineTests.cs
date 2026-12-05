using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using DanzudoEnhancer.Core.Filters;
using DanzudoEnhancer.Core.Inference;
using DanzudoEnhancer.Core.Media;
using DanzudoEnhancer.Core.Models;
using DanzudoEnhancer.Core.Pipelines;
using OpenCvSharp;
using Xunit;

namespace DanzudoEnhancer.Tests;

public class VideoStreamingPipelineTests
{
    [Fact]
    public void SceneCutDetector_ShouldDetectHardCutAndNearDuplicates()
    {
        using Mat sceneA1 = new Mat(180, 320, MatType.CV_8UC3, new Scalar(210, 60, 25)); // Deep blue scene
        Cv2.Rectangle(sceneA1, new Rect(40, 40, 80, 80), new Scalar(230, 120, 40), -1);

        using Mat sceneA2 = new Mat(180, 320, MatType.CV_8UC3, new Scalar(210, 60, 25)); // Slight smooth motion
        Cv2.Rectangle(sceneA2, new Rect(44, 42, 80, 80), new Scalar(230, 120, 40), -1);

        using Mat sceneB = new Mat(180, 320, MatType.CV_8UC3, new Scalar(20, 110, 240)); // Orange-red scene (hard cut)
        Cv2.Circle(sceneB, new Point(220, 90), 55, new Scalar(40, 240, 220), -1);

        using FrameSignature sigA1 = SceneCutDetector.ComputeSignature(sceneA1);
        using FrameSignature sigA2 = SceneCutDetector.ComputeSignature(sceneA2);
        using FrameSignature sigA1Dup = SceneCutDetector.ComputeSignature(sceneA1);
        using FrameSignature sigB = SceneCutDetector.ComputeSignature(sceneB);

        var smooth = SceneCutDetector.EvaluateTransition(sigA1, sigA2, sceneCutThreshold: 0.32);
        Assert.False(smooth.IsSceneCut, $"Movimento suave não deve disparar corte de cena (score={smooth.CutScore:0.000}).");
        Assert.False(smooth.IsNearDuplicate);

        var dup = SceneCutDetector.EvaluateTransition(sigA1, sigA1Dup, sceneCutThreshold: 0.32);
        Assert.False(dup.IsSceneCut);
        Assert.True(dup.IsNearDuplicate, $"Quadros idênticos devem ser detectados como duplicados (mad={dup.MeanAbsDiff:0.0000}).");

        var cut = SceneCutDetector.EvaluateTransition(sigA1, sigB, sceneCutThreshold: 0.32);
        Assert.True(cut.IsSceneCut, $"Corte brusco deve ser detectado (score={cut.CutScore:0.000}).");
    }

    [Fact]
    public void DeHazeFilter_TemporalSmoothing_ShouldDampenSpikeAndResetOnSceneCut()
    {
        var state = new TemporalFilterState(alpha: 0.2f);
        var (b0, g0, r0) = state.SmoothAtmosphericLight(120f, 120f, 120f);
        Assert.Equal(120f, b0, 2);
        Assert.True(state.HasAtmosphericLight);

        // Sudden bright spike (e.g. headlight flash)
        var (b1, g1, r1) = state.SmoothAtmosphericLight(240f, 240f, 240f);
        Assert.InRange(b1, 140f, 148f); // 120 * 0.8 + 240 * 0.2 = 144
        Assert.InRange(g1, 140f, 148f);
        Assert.InRange(r1, 140f, 148f);

        // Reset on scene cut -> next frame adapts instantaneously
        state.Reset();
        Assert.False(state.HasAtmosphericLight);
        var (b2, _, _) = state.SmoothAtmosphericLight(240f, 240f, 240f);
        Assert.Equal(240f, b2, 2);

        // Also validate DeHazeFilter accepts TemporalFilterState without crashing or leaking
        using Mat hazy = new Mat(120, 160, MatType.CV_8UC3, new Scalar(175, 180, 185));
        Cv2.Rectangle(hazy, new Rect(20, 20, 60, 60), new Scalar(120, 125, 130), -1);
        using Mat out1 = DeHazeFilter.ApplyDeHaze(hazy, 0.5, temporalState: state);
        Assert.Equal(hazy.Width, out1.Width);
        Assert.Equal(hazy.Height, out1.Height);
    }

    [Fact]
    public void FFmpegService_StreamingHelpers_ShouldBuildProResTrimAudioAndNvdecRules()
    {
        string proresArgs = FFmpegService.BuildEncoderArguments("prores_ks", 17);
        Assert.Contains("prores_ks", proresArgs);
        Assert.Contains("yuv422p10le", proresArgs);

        Assert.Equal("clip.mov", Path.GetFileName(FFmpegService.ResolveOutputVideoPath(@"C:\out\clip.mp4", "prores_ks")));
        Assert.Equal("clip.mp4", Path.GetFileName(FFmpegService.ResolveOutputVideoPath(@"C:\out\clip.mp4", "hevc_nvenc")));

        var (ss, dur) = FFmpegService.BuildTrimInputArguments(1.5, 4.0);
        Assert.Contains("-ss 1.5", ss);
        Assert.Contains("-t 2.5", dur);

        Assert.Equal("-c:a copy", FFmpegService.ResolveAudioStreamArgs("out.mp4", "aac", isTrimmed: false));
        Assert.Contains("aac", FFmpegService.ResolveAudioStreamArgs("out.mp4", "aac", isTrimmed: true));
        Assert.Contains("pcm_s16le", FFmpegService.ResolveAudioStreamArgs("out.mov", "aac", isTrimmed: true, videoCodec: "prores_ks"));

        Assert.True(FFmpegService.IsNvdecFriendlyCodec("h264"));
        Assert.True(FFmpegService.IsNvdecFriendlyCodec("hevc"));
        Assert.True(FFmpegService.IsNvdecFriendlyCodec("av1"));
        Assert.False(FFmpegService.IsNvdecFriendlyCodec("prores"));
    }

    [Fact]
    public async Task VideoPipeline_ZeroDiskStreaming_ShouldProcessTrimPreserveAudioAndLeaveZeroTempDirs()
    {
        var ffmpeg = new FFmpegService();
        if (!ffmpeg.IsFFmpegAvailable || !ffmpeg.IsFFprobeAvailable)
            return;

        await ffmpeg.ProbeCapabilitiesAsync();

        string tempDir = Path.Combine(Path.GetTempPath(), $"danzudo_v3_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        string[] tempDirsBefore = Directory.GetDirectories(Path.GetTempPath(), "danzudo_video_*");

        try
        {
            string srcVideo = Path.Combine(tempDir, "input.mp4");
            string outVideo = Path.Combine(tempDir, "output_streamed.mp4");

            await GenerateSyntheticVideoAsync(ffmpeg.FFmpegExePath!, srcVideo, durationSec: 2.0);
            Assert.True(File.Exists(srcVideo), "Falha ao gerar vídeo sintético de teste.");

            string chosenCodec = ffmpeg.Capabilities.SupportsHevcNvenc ? "hevc_nvenc" : "libx264";
            var pipeline = new VideoPipeline(ffmpeg);

            var opts = new VideoProcessingOptions
            {
                InputPath = srcVideo,
                OutputPath = outVideo,
                Category = ProcessingCategory.Original,
                EnableUpscale = false,
                EnableDeHaze = true,
                DeHazeStrength = 0.35,
                EnableTemporalSmoothing = true,
                EnableColor = true,
                ColorStrength = 0.20,
                EnableDenoise = false,
                EnableSharpen = true,
                SharpenStrength = 0.25,
                EnableFilmGrain = true,
                FilmGrainStrength = 0.06,
                StartTimeSeconds = 0.25,
                EndTimeSeconds = 1.25,
                VideoCodec = chosenCodec,
                Crf = 20,
                PreserveAudio = true
            };

            await pipeline.ProcessVideoAsync(opts);

            Assert.True(File.Exists(opts.OutputPath), "Vídeo de saída não foi criado.");
            Assert.True(new FileInfo(opts.OutputPath).Length > 4096, "Vídeo de saída está vazio ou corrompido.");

            VideoInfo outInfo = await ffmpeg.ProbeVideoAsync(opts.OutputPath);
            Assert.Equal(320, outInfo.Width);
            Assert.Equal(180, outInfo.Height);
            Assert.True(outInfo.HasAudio, "Faixa de áudio original não foi preservada no streaming zero-disk.");
            Assert.InRange(outInfo.Duration.TotalSeconds, 0.70, 1.40);

            string[] tempDirsAfter = Directory.GetDirectories(Path.GetTempPath(), "danzudo_video_*");
            Assert.Equal(tempDirsBefore.Length, tempDirsAfter.Length);
        }
        finally
        {
            try { if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public async Task VideoPipeline_RenderPreviewClip_ShouldCreateShortClip()
    {
        var ffmpeg = new FFmpegService();
        if (!ffmpeg.IsFFmpegAvailable || !ffmpeg.IsFFprobeAvailable)
            return;

        await ffmpeg.ProbeCapabilitiesAsync();

        string tempDir = Path.Combine(Path.GetTempPath(), $"danzudo_prev_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        try
        {
            string srcVideo = Path.Combine(tempDir, "input.mp4");
            string baseOut = Path.Combine(tempDir, "movie_enhanced.mp4");

            await GenerateSyntheticVideoAsync(ffmpeg.FFmpegExePath!, srcVideo, durationSec: 2.0);

            var pipeline = new VideoPipeline(ffmpeg);
            var opts = new VideoProcessingOptions
            {
                InputPath = srcVideo,
                OutputPath = baseOut,
                Category = ProcessingCategory.Original,
                EnableUpscale = false,
                EnableDenoise = false,
                EnableColor = true,
                ColorStrength = 0.15,
                VideoCodec = ffmpeg.Capabilities.SupportsHevcNvenc ? "hevc_nvenc" : "libx264",
                PreserveAudio = true
            };

            string previewPath = await pipeline.RenderPreviewClipAsync(opts, startSeconds: 0.2, durationSeconds: 0.8);
            Assert.True(File.Exists(previewPath), "Clipe de prévia não foi salvo.");
            Assert.Contains("_previa_", Path.GetFileName(previewPath));

            VideoInfo prevInfo = await ffmpeg.ProbeVideoAsync(previewPath);
            Assert.InRange(prevInfo.Duration.TotalSeconds, 0.50, 1.25);
        }
        finally
        {
            try { if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public async Task RifeModule_PyTorchCudaArchitecture_ShouldRunForwardPassOnRtx5070()
    {
        using var engine = new SpandrelCudaEngine();
        string? pythonExe = engine.ResolveBestPythonPath();
        string? workerScript = engine.ResolveWorkerScriptPath();

        if (string.IsNullOrEmpty(pythonExe) || string.IsNullOrEmpty(workerScript))
            return;

        string workerDir = Path.GetDirectoryName(workerScript)!;
        string rifePy = Path.Combine(workerDir, "rife_module.py");
        Assert.True(File.Exists(rifePy), $"Arquivo rife_module.py não encontrado em {workerDir}.");

        string inlineCode =
            "import sys, numpy as np, torch; " +
            $"sys.path.insert(0, r'{workerDir}'); " +
            "import rife_module; " +
            "dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'); " +
            "bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()); " +
            "runner = rife_module.RifeV4Runner(None, dev, 'auto', bf16); " +
            "f0 = np.full((128, 128, 3), 40, dtype=np.uint8); " +
            "f1 = np.full((128, 128, 3), 200, dtype=np.uint8); " +
            "outs = runner.interpolate_pair(f0, f1, [0.25, 0.5, 0.75]); " +
            "assert len(outs) == 3 and all(o.shape == (128, 128, 3) and o.dtype == np.uint8 for o in outs); " +
            "print(f'RIFE_OK:{dev}:{runner.dtype_name}:{len(outs)}')";

        var psi = new ProcessStartInfo
        {
            FileName = pythonExe,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };
        psi.ArgumentList.Add("-c");
        psi.ArgumentList.Add(inlineCode);

        using var proc = Process.Start(psi);
        Assert.NotNull(proc);

        Task<string> outTask = proc!.StandardOutput.ReadToEndAsync();
        Task<string> errTask = proc.StandardError.ReadToEndAsync();
        await Task.WhenAll(outTask, errTask);
        await proc.WaitForExitAsync();

        string stdout = await outTask;
        string stderr = await errTask;

        Assert.True(proc.ExitCode == 0, $"Falha no forward pass do RIFE v4.26 CUDA (exit={proc.ExitCode}): {stderr}");
        Assert.Contains("RIFE_OK:cuda:0:", stdout);
    }

    private static async Task GenerateSyntheticVideoAsync(string ffmpegExe, string outputPath, double durationSec)
    {
        string dur = durationSec.ToString("0.###", System.Globalization.CultureInfo.InvariantCulture);
        string args = $"-hide_banner -loglevel error -y -f lavfi -i testsrc2=s=320x180:r=24:d={dur} -f lavfi -i sine=frequency=440:duration={dur} -c:v libx264 -preset ultrafast -pix_fmt yuv420p -c:a aac -b:a 128k -shortest \"{outputPath}\"";

        var psi = new ProcessStartInfo
        {
            FileName = ffmpegExe,
            Arguments = args,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        using var proc = Process.Start(psi)!;
        string err = await proc.StandardError.ReadToEndAsync();
        await proc.WaitForExitAsync();

        if (proc.ExitCode != 0)
            throw new InvalidOperationException($"Falha ao gerar vídeo de teste sintético: {err}");
    }
}
