using System;
using System.Collections.Generic;
using System.Linq;
using DanzudoEnhancer.Core.Inference.Contracts;
using DanzudoEnhancer.Core.Models;

namespace DanzudoEnhancer.Core.Inference;

public record ModelEntry(
    string Id,
    string DisplayName,
    string Description,
    ModelCategory Category,
    string Architecture,
    string Format,
    string SubFolder,
    string FileName,
    int NativeScale,
    int[] SupportedScales,
    ProcessingCategory PrimaryCategory,
    ProcessingCategory[] CompatibleCategories,
    int VramRequiredMb,
    double EstimatedSizeMb,
    string DownloadUrl,
    string? ExpectedSha256 = null,
    InferenceBackendKind PreferredBackend = InferenceBackendKind.PyTorchCudaSpandrel
);

public static class ModelCatalog
{
    public static readonly IReadOnlyList<ModelEntry> Models = new List<ModelEntry>
    {
        new(
            Id: "4x-ultrasharp-v2",
            DisplayName: "UltraSharp V2 (Fotos e Detalhes • PLKSR)",
            Description: "Arquitetura moderna RealPLKSR para fotos realistas, pele e tecidos sem aspecto plástico. Suporta 2X e 4X.",
            Category: ModelCategory.UpscalePhoto,
            Architecture: "PLKSR",
            Format: "safetensors",
            SubFolder: "upscale",
            FileName: "4x-UltraSharpV2.safetensors",
            NativeScale: 4,
            SupportedScales: new[] { 2, 4 },
            PrimaryCategory: ProcessingCategory.Upscale4xNatural,
            CompatibleCategories: new[] { ProcessingCategory.Upscale2xNatural, ProcessingCategory.Upscale4xNatural },
            VramRequiredMb: 2400,
            EstimatedSizeMb: 133.3,
            DownloadUrl: "https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2.safetensors"
        ),
        new(
            Id: "4x-nomos8k-hat-l",
            DisplayName: "Nomos8k HAT-L (Transformer Máxima Fidelidade)",
            Description: "Hybrid Attention Transformer (HAT-L) de alta capacidade para máxima reconstrução fotográfica na RTX 5070. Suporta 2X e 4X.",
            Category: ModelCategory.UpscalePhoto,
            Architecture: "HAT-L",
            Format: "safetensors",
            SubFolder: "upscale",
            FileName: "4xNomos8kHAT-L_otf.safetensors",
            NativeScale: 4,
            SupportedScales: new[] { 2, 4 },
            PrimaryCategory: ProcessingCategory.Upscale4xNatural,
            CompatibleCategories: new[] { ProcessingCategory.Upscale2xNatural, ProcessingCategory.Upscale4xNatural },
            VramRequiredMb: 4200,
            EstimatedSizeMb: 157.6,
            DownloadUrl: "https://huggingface.co/Phips/4xNomos8kHAT-L_otf/resolve/main/4xNomos8kHAT-L_otf.safetensors"
        ),
        new(
            Id: "4x-nomos8k-dat",
            DisplayName: "Nomos8k DAT (Dual Aggregation Transformer)",
            Description: "Transformer DAT equilibrado entre nitidez natural e preservação de microtexturas sem artefatos. Suporta 2X e 4X.",
            Category: ModelCategory.UpscalePhoto,
            Architecture: "DAT",
            Format: "safetensors",
            SubFolder: "upscale",
            FileName: "4xNomos8kDAT.safetensors",
            NativeScale: 4,
            SupportedScales: new[] { 2, 4 },
            PrimaryCategory: ProcessingCategory.Upscale4xNatural,
            CompatibleCategories: new[] { ProcessingCategory.Upscale2xNatural, ProcessingCategory.Upscale4xNatural },
            VramRequiredMb: 3800,
            EstimatedSizeMb: 147.0,
            DownloadUrl: "https://huggingface.co/Phips/4xNomos8kDAT/resolve/main/4xNomos8kDAT.safetensors"
        ),
        new(
            Id: "4x-nomos-webphoto",
            DisplayName: "Nomos WebPhoto RealPLKSR (Realismo Natural)",
            Description: "Excelente recuperação fotográfica para fotos reais, redes sociais e compressão pesada. Suporta 2X e 4X.",
            Category: ModelCategory.UpscalePhoto,
            Architecture: "PLKSR",
            Format: "safetensors",
            SubFolder: "upscale",
            FileName: "4xNomosWebPhoto_RealPLKSR.safetensors",
            NativeScale: 4,
            SupportedScales: new[] { 2, 4 },
            PrimaryCategory: ProcessingCategory.Upscale4xNatural,
            CompatibleCategories: new[] { ProcessingCategory.Upscale2xNatural, ProcessingCategory.Upscale4xNatural },
            VramRequiredMb: 2400,
            EstimatedSizeMb: 64.0,
            DownloadUrl: "https://huggingface.co/Phips/4xNomosWebPhoto_RealPLKSR/resolve/main/4xNomosWebPhoto_RealPLKSR.safetensors"
        ),
        new(
            Id: "4x-clearreality-span",
            DisplayName: "ClearReality SPAN (Ultra-Rápido / Vídeos)",
            Description: "Rede SPAN ultraveloz e leve para ampliação de vídeos longos e lotes na RTX 5070. Suporta 2X e 4X.",
            Category: ModelCategory.UpscalePhoto,
            Architecture: "SPAN",
            Format: "pth",
            SubFolder: "upscale",
            FileName: "4x-ClearRealityV1.pth",
            NativeScale: 4,
            SupportedScales: new[] { 2, 4 },
            PrimaryCategory: ProcessingCategory.Upscale2xNatural,
            CompatibleCategories: new[] { ProcessingCategory.Upscale2xNatural, ProcessingCategory.Upscale4xNatural },
            VramRequiredMb: 1200,
            EstimatedSizeMb: 2.0,
            DownloadUrl: "https://huggingface.co/Kim2091/ClearRealityV1/resolve/main/4x-ClearRealityV1.pth"
        ),
        new(
            Id: "4x-ultrasharp",
            DisplayName: "4x-UltraSharp Clássico (Nitidez Máxima)",
            Description: "Clássico ESRGAN da comunidade com nitidez acentuada para fotos e arte digital.",
            Category: ModelCategory.UpscalePhoto,
            Architecture: "ESRGAN",
            Format: "safetensors",
            SubFolder: "upscale",
            FileName: "4x-UltraSharp.safetensors",
            NativeScale: 4,
            SupportedScales: new[] { 2, 4 },
            PrimaryCategory: ProcessingCategory.Upscale4xNatural,
            CompatibleCategories: new[] { ProcessingCategory.Upscale2xNatural, ProcessingCategory.Upscale4xNatural },
            VramRequiredMb: 2200,
            EstimatedSizeMb: 67.0,
            DownloadUrl: "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.safetensors"
        ),
        new(
            Id: "realesrgan-x4plus",
            DisplayName: "Real-ESRGAN x4+ (Clássico Geral)",
            Description: "Modelo oficial Real-ESRGAN para fotos e vídeos gerais (compatível com CUDA Spandrel e fallback NCNN).",
            Category: ModelCategory.UpscalePhoto,
            Architecture: "ESRGAN",
            Format: "pth",
            SubFolder: "upscale",
            FileName: "RealESRGAN_x4plus.pth",
            NativeScale: 4,
            SupportedScales: new[] { 2, 4 },
            PrimaryCategory: ProcessingCategory.Upscale4xNatural,
            CompatibleCategories: new[] { ProcessingCategory.Upscale2xNatural, ProcessingCategory.Upscale4xNatural },
            VramRequiredMb: 2200,
            EstimatedSizeMb: 67.0,
            DownloadUrl: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
        ),
        new(
            Id: "4x-illustrationjanai-v3-dat2",
            DisplayName: "IllustrationJaNai V3 DAT2 (Anime / Ilustração 2D — Máx. Qualidade)",
            Description: "Transformer DAT2 de referência para ilustrações 2D, sprites e animes (the-database/MangaJaNai v3.0.0, CC-BY-NC-SA-4.0). Suporta 2X (supersampling Lanczos) e 4X.",
            Category: ModelCategory.UpscaleAnime,
            Architecture: "DAT2",
            Format: "safetensors",
            SubFolder: "upscale",
            FileName: "4x_IllustrationJaNai_V3denoise_DAT2_27k_bf16.safetensors",
            NativeScale: 4,
            SupportedScales: new[] { 2, 4 },
            PrimaryCategory: ProcessingCategory.Upscale2xAnime,
            CompatibleCategories: new[] { ProcessingCategory.Upscale2xAnime, ProcessingCategory.Upscale4xAnime },
            VramRequiredMb: 3500,
            EstimatedSizeMb: 133.3,
            DownloadUrl: "https://github.com/the-database/MangaJaNai/releases/download/3.0.0/IllustrationJaNai_V3denoise.zip"
        ),
        new(
            Id: "4x-illustrationjanai-v3-fdat-m",
            DisplayName: "IllustrationJaNai V3 FDAT-M (Alfa Neural / Rápido 4X)",
            Description: "Modelo FDAT-M leve e nítido (15,4 MB) ideal para upscale neural de canal alfa/silhueta em PNGs transparentes ou ampliação rápida 2X/4X (the-database/MangaJaNai v3.0.0, CC-BY-NC-SA-4.0).",
            Category: ModelCategory.UpscaleAnime,
            Architecture: "FDAT",
            Format: "safetensors",
            SubFolder: "upscale",
            FileName: "4x_IllustrationJaNai_V3denoise_FDAT_M_47k_fp16.safetensors",
            NativeScale: 4,
            SupportedScales: new[] { 2, 4 },
            PrimaryCategory: ProcessingCategory.Upscale2xAnime,
            CompatibleCategories: new[] { ProcessingCategory.Upscale2xAnime, ProcessingCategory.Upscale4xAnime },
            VramRequiredMb: 1200,
            EstimatedSizeMb: 15.4,
            DownloadUrl: "https://github.com/the-database/MangaJaNai/releases/download/3.0.0/IllustrationJaNai_V3denoise.zip"
        ),
        new(
            Id: "4x-illustrationjanai-v3-fdat-xl",
            DisplayName: "IllustrationJaNai V3 FDAT-XL (Anime / Ilustração 2D — Rápido HD)",
            Description: "Variante FDAT-XL rápida e de alta fidelidade para ilustrações 2D e mangás na RTX 5070 (the-database/MangaJaNai v3.0.0, CC-BY-NC-SA-4.0). Suporta 2X e 4X.",
            Category: ModelCategory.UpscaleAnime,
            Architecture: "FDAT",
            Format: "safetensors",
            SubFolder: "upscale",
            FileName: "4x_IllustrationJaNai_V3denoise_FDAT_XL_32k_bf16.safetensors",
            NativeScale: 4,
            SupportedScales: new[] { 2, 4 },
            PrimaryCategory: ProcessingCategory.Upscale2xAnime,
            CompatibleCategories: new[] { ProcessingCategory.Upscale2xAnime, ProcessingCategory.Upscale4xAnime },
            VramRequiredMb: 2600,
            EstimatedSizeMb: 88.3,
            DownloadUrl: "https://github.com/the-database/MangaJaNai/releases/download/3.0.0/IllustrationJaNai_V3denoise.zip"
        ),
        new(
            Id: "2x-illustrationjanai-v3-fdat-m",
            DisplayName: "IllustrationJaNai V3 FDAT-M 2X (Unshuffle Ultrarrápido)",
            Description: "Variante nativa 2X FDAT-M Unshuffle ultrarrápida para ilustrações e sprites em lotes grandes (the-database/MangaJaNai v3.0.0, CC-BY-NC-SA-4.0).",
            Category: ModelCategory.UpscaleAnime,
            Architecture: "FDAT",
            Format: "safetensors",
            SubFolder: "upscale",
            FileName: "2x_IllustrationJaNai_V3denoise_FDAT_M_unshuffle_30k_fp16.safetensors",
            NativeScale: 2,
            SupportedScales: new[] { 2 },
            PrimaryCategory: ProcessingCategory.Upscale2xAnime,
            CompatibleCategories: new[] { ProcessingCategory.Upscale2xAnime },
            VramRequiredMb: 1100,
            EstimatedSizeMb: 15.5,
            DownloadUrl: "https://github.com/the-database/MangaJaNai/releases/download/3.0.0/IllustrationJaNai_V3denoise.zip"
        ),
        new(
            Id: "realesrgan-x4plus-anime",
            DisplayName: "Real-ESRGAN x4+ Anime (Ilustrações e Animes)",
            Description: "Especializado em traços limpos e preenchimento plano para desenhos, mangás e animações.",
            Category: ModelCategory.UpscaleAnime,
            Architecture: "ESRGAN",
            Format: "pth",
            SubFolder: "upscale",
            FileName: "RealESRGAN_x4plus_anime_6B.pth",
            NativeScale: 4,
            SupportedScales: new[] { 2, 4 },
            PrimaryCategory: ProcessingCategory.Upscale4xAnime,
            CompatibleCategories: new[] { ProcessingCategory.Upscale2xAnime, ProcessingCategory.Upscale4xAnime },
            VramRequiredMb: 1500,
            EstimatedSizeMb: 18.0,
            DownloadUrl: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
        ),
        new(
            Id: "scunet-color-real",
            DisplayName: "SCUNet Real Denoise (Restauração 1X)",
            Description: "Remove ruído ISO alto e artefatos de compressão sem redimensionar a imagem (1X verdadeiro).",
            Category: ModelCategory.Restore1x,
            Architecture: "SCUNet",
            Format: "pth",
            SubFolder: "restore_1x",
            FileName: "scunet_color_real_gan.pth",
            NativeScale: 1,
            SupportedScales: new[] { 1 },
            PrimaryCategory: ProcessingCategory.Enhance1xNatural,
            CompatibleCategories: new[] { ProcessingCategory.Enhance1xNatural, ProcessingCategory.Enhance1xAnime },
            VramRequiredMb: 2600,
            EstimatedSizeMb: 72.0,
            DownloadUrl: "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_gan.pth"
        ),
        new(
            Id: "gfpgan-v1.4",
            DisplayName: "GFPGAN v1.4 (Restauração Facial IA)",
            Description: "Reconstrói olhos, pele e contornos faciais em retratos antigos ou desfocados via CUDA.",
            Category: ModelCategory.FaceRestore,
            Architecture: "GFPGAN",
            Format: "pth",
            SubFolder: "face",
            FileName: "GFPGANv1.4.pth",
            NativeScale: 1,
            SupportedScales: new[] { 1 },
            PrimaryCategory: ProcessingCategory.Enhance1xNatural,
            CompatibleCategories: Array.Empty<ProcessingCategory>(),
            VramRequiredMb: 2000,
            EstimatedSizeMb: 348.0,
            DownloadUrl: "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"
        ),
        new(
            Id: "yunet-face-detector",
            DisplayName: "YuNet 5-Pontos (Detector Facial)",
            Description: "Detector facial ultrarrápido com 5 marcos anatômicos (olhos, nariz e boca) para alinhamento preciso do GFPGAN.",
            Category: ModelCategory.FaceRestore,
            Architecture: "YuNet",
            Format: "onnx",
            SubFolder: "face",
            FileName: "face_detection_yunet_2023mar.onnx",
            NativeScale: 1,
            SupportedScales: new[] { 1 },
            PrimaryCategory: ProcessingCategory.Original,
            CompatibleCategories: Array.Empty<ProcessingCategory>(),
            VramRequiredMb: 128,
            EstimatedSizeMb: 0.3,
            DownloadUrl: "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        new(
            Id: "depth-anything-v2-small",
            DisplayName: "Depth Anything V2 Small (Profundidade / Bokeh)",
            Description: "Estimação monocular de profundidade de alta precisão em 518x518 para desfoque óptico realista.",
            Category: ModelCategory.DepthEstimation,
            Architecture: "DepthAnythingV2",
            Format: "onnx",
            SubFolder: "depth",
            FileName: "depth_anything_v2_vits.onnx",
            NativeScale: 1,
            SupportedScales: new[] { 1 },
            PrimaryCategory: ProcessingCategory.Original,
            CompatibleCategories: Array.Empty<ProcessingCategory>(),
            VramRequiredMb: 900,
            EstimatedSizeMb: 99.0,
            DownloadUrl: "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx",
            PreferredBackend: InferenceBackendKind.OnnxDirectMl
        ),
        new(
            Id: "rmbg-1.4",
            DisplayName: "RMBG 1.4 (Recorte e Foco no Sujeito)",
            Description: "Segmentação precisa de primeiro plano (1024x1024) para foco seletivo no sujeito e desfoque de fundo.",
            Category: ModelCategory.SubjectSegmentation,
            Architecture: "RMBG-1.4",
            Format: "onnx",
            SubFolder: "subject",
            FileName: "rmbg_1_4.onnx",
            NativeScale: 1,
            SupportedScales: new[] { 1 },
            PrimaryCategory: ProcessingCategory.Original,
            CompatibleCategories: Array.Empty<ProcessingCategory>(),
            VramRequiredMb: 1200,
            EstimatedSizeMb: 176.0,
            DownloadUrl: "https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model.onnx",
            PreferredBackend: InferenceBackendKind.OnnxDirectMl
        ),
        new(
            Id: "rife-v4.26",
            DisplayName: "RIFE v4.26 (Interpolação de Quadros 60/120 FPS)",
            Description: "Interpolação neural de fluxo óptico em CUDA para 60/120 FPS com suporte nativo a timesteps fracionários (24→60 FPS) e modo UHD 4K.",
            Category: ModelCategory.FrameInterpolation,
            Architecture: "RIFE-v4.26",
            Format: "pkl",
            SubFolder: "rife",
            FileName: "flownet_v4.26.pkl",
            NativeScale: 1,
            SupportedScales: new[] { 1 },
            PrimaryCategory: ProcessingCategory.Original,
            CompatibleCategories: Array.Empty<ProcessingCategory>(),
            VramRequiredMb: 1200,
            EstimatedSizeMb: 23.5,
            DownloadUrl: "https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.26.pkl",
            PreferredBackend: InferenceBackendKind.PyTorchCudaSpandrel
        ),
        new(
            Id: "seedvr2-3b-fp8",
            DisplayName: "SeedVR2 3B FP8 (Diffusion VSR — 12 GB VRAM)",
            Description: "Super-resolução generativa de 1 passo em FP8 (e4m3fn) com Tiling + BlockSwap otimizada para RTX 5070 12 GB VRAM.",
            Category: ModelCategory.DiffusionVsr,
            Architecture: "SeedVR2-3B-FP8",
            Format: "safetensors",
            SubFolder: "diffusion_vsr",
            FileName: "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
            NativeScale: 4,
            SupportedScales: new[] { 2, 4 },
            PrimaryCategory: ProcessingCategory.Upscale4xNatural,
            CompatibleCategories: Array.Empty<ProcessingCategory>(),
            VramRequiredMb: 9200,
            EstimatedSizeMb: 3234.4,
            DownloadUrl: "https://huggingface.co/AEmotionStudio/SeedVR2-models/resolve/main/seedvr2_ema_3b_fp8_e4m3fn.safetensors",
            PreferredBackend: InferenceBackendKind.PyTorchCudaSpandrel
        )
    };

    public static IEnumerable<ModelEntry> GetModelsForCategory(ProcessingCategory category)
    {
        if (category == ProcessingCategory.Original)
            return Enumerable.Empty<ModelEntry>();

        var matched = Models.Where(m => m.CompatibleCategories.Contains(category)).ToList();
        return matched.Count > 0 ? matched : Models.Where(m => m.CompatibleCategories.Length > 0);
    }

    public static ModelEntry? FindModel(string id)
    {
        if (string.IsNullOrWhiteSpace(id)) return null;
        return Models.FirstOrDefault(m => string.Equals(m.Id, id, StringComparison.OrdinalIgnoreCase));
    }

    public static string GetDefaultModelForCategory(ProcessingCategory category) => category switch
    {
        ProcessingCategory.Upscale2xNatural => "4x-ultrasharp-v2",
        ProcessingCategory.Upscale4xNatural => "4x-ultrasharp-v2",
        ProcessingCategory.Enhance1xNatural => "scunet-color-real",
        ProcessingCategory.Upscale2xAnime => "realesrgan-x4plus-anime",
        ProcessingCategory.Upscale4xAnime => "realesrgan-x4plus-anime",
        ProcessingCategory.Enhance1xAnime => "scunet-color-real",
        _ => "4x-ultrasharp-v2"
    };

    public static string GetCategoryDisplayName(ModelCategory category) => category switch
    {
        ModelCategory.UpscalePhoto => "Ampliação (Fotos/Vídeos)",
        ModelCategory.UpscaleAnime => "Ampliação (Anime/Arte)",
        ModelCategory.Restore1x => "Restauração 1X (Sem Redimensionar)",
        ModelCategory.FaceRestore => "Restauração Facial",
        ModelCategory.DepthEstimation => "Mapa de Profundidade (Bokeh)",
        ModelCategory.SubjectSegmentation => "Segmentação de Sujeito",
        ModelCategory.FrameInterpolation => "Interpolação de Quadros (FPS)",
        ModelCategory.DeHazeAi => "Desembaçamento IA",
        ModelCategory.DiffusionVsr => "Diffusion VSR Generativo (12 GB VRAM)",
        _ => "Geral"
    };
}
