namespace DanzudoEnhancer.Core.Models;

public enum ProcessingCategory
{
    Original,
    Enhance1xNatural,
    Enhance1xAnime,
    Upscale2xNatural,
    Upscale2xAnime,
    Upscale4xNatural,
    Upscale4xAnime
}

public static class ProcessingCategoryExtensions
{
    public static string ToDisplayLabel(this ProcessingCategory category) => category switch
    {
        ProcessingCategory.Original => "Original (sem IA)",
        ProcessingCategory.Enhance1xNatural => "1X Natural — Aprimorar",
        ProcessingCategory.Enhance1xAnime => "1X Anime — Aprimorar",
        ProcessingCategory.Upscale2xNatural => "2X Natural / Fotos",
        ProcessingCategory.Upscale2xAnime => "2X Anime / Ilustração",
        ProcessingCategory.Upscale4xNatural => "4X Natural / Fotos",
        ProcessingCategory.Upscale4xAnime => "4X Anime / Ilustração",
        _ => "Original (sem IA)"
    };

    public static int GetScale(this ProcessingCategory category) => category switch
    {
        ProcessingCategory.Original => 1,
        ProcessingCategory.Enhance1xNatural => 1,
        ProcessingCategory.Enhance1xAnime => 1,
        ProcessingCategory.Upscale2xNatural => 2,
        ProcessingCategory.Upscale2xAnime => 2,
        ProcessingCategory.Upscale4xNatural => 4,
        ProcessingCategory.Upscale4xAnime => 4,
        _ => 1
    };

    public static bool IsAiUpscale(this ProcessingCategory category) => category switch
    {
        ProcessingCategory.Upscale2xNatural or
        ProcessingCategory.Upscale2xAnime or
        ProcessingCategory.Upscale4xNatural or
        ProcessingCategory.Upscale4xAnime => true,
        _ => false
    };

    public static bool IsAnime(this ProcessingCategory category) => category switch
    {
        ProcessingCategory.Enhance1xAnime or
        ProcessingCategory.Upscale2xAnime or
        ProcessingCategory.Upscale4xAnime => true,
        _ => false
    };
}
