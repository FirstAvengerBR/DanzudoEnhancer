using System.Linq;
using DanzudoEnhancer.Core.Inference;
using DanzudoEnhancer.Core.Models;
using DanzudoEnhancer.Core.Presets;
using Xunit;

namespace DanzudoEnhancer.Tests;

public class CatalogTests
{
    [Fact]
    public void ModelCatalog_ShouldContainCuratedModernModels()
    {
        Assert.True(ModelCatalog.Models.Count >= 10);
        Assert.NotNull(ModelCatalog.FindModel("4x-ultrasharp-v2"));
        Assert.NotNull(ModelCatalog.FindModel("4x-nomos-webphoto"));
        Assert.NotNull(ModelCatalog.FindModel("4x-clearreality-span"));
        Assert.NotNull(ModelCatalog.FindModel("realesrgan-x4plus"));
        Assert.NotNull(ModelCatalog.FindModel("realesrgan-x4plus-anime"));
        Assert.NotNull(ModelCatalog.FindModel("scunet-color-real"));
        Assert.NotNull(ModelCatalog.FindModel("gfpgan-v1.4"));
        Assert.NotNull(ModelCatalog.FindModel("depth-anything-v2-small"));
        Assert.NotNull(ModelCatalog.FindModel("rmbg-1.4"));
    }

    [Fact]
    public void ModelCatalog_CategoryFiltering_ShouldMatch()
    {
        var natural2x = ModelCatalog.GetModelsForCategory(ProcessingCategory.Upscale2xNatural).ToList();
        Assert.Contains(natural2x, m => m.Id == "4x-ultrasharp-v2");
        Assert.Contains(natural2x, m => m.Id == "4x-clearreality-span");

        var enhance1x = ModelCatalog.GetModelsForCategory(ProcessingCategory.Enhance1xNatural).ToList();
        Assert.Contains(enhance1x, m => m.Id == "scunet-color-real");

        var anime4x = ModelCatalog.GetModelsForCategory(ProcessingCategory.Upscale4xAnime).ToList();
        Assert.Contains(anime4x, m => m.Id == "realesrgan-x4plus-anime");
    }

    [Fact]
    public void PresetCatalog_AndDefaultOptions_ShouldOnlyReferenceValidModels()
    {
        Assert.NotEmpty(PresetCatalog.ImagePresets);
        Assert.NotEmpty(PresetCatalog.VideoPresets);

        foreach (var preset in PresetCatalog.ImagePresets)
        {
            Assert.False(string.IsNullOrWhiteSpace(preset.Name));
            Assert.NotNull(ModelCatalog.FindModel(preset.UpscaleModelName));
        }

        foreach (var preset in PresetCatalog.VideoPresets)
        {
            Assert.False(string.IsNullOrWhiteSpace(preset.Name));
            Assert.NotNull(ModelCatalog.FindModel(preset.UpscaleModelName));
        }

        var defaultImageOpts = new ImageProcessingOptions();
        var defaultVideoOpts = new VideoProcessingOptions();
        Assert.NotNull(ModelCatalog.FindModel(defaultImageOpts.UpscaleModelName));
        Assert.NotNull(ModelCatalog.FindModel(defaultVideoOpts.UpscaleModelName));
    }

    [Fact]
    public void ProcessingCategory_DisplayLabels_ShouldBeLocalizedPtBr()
    {
        Assert.Equal("Original (sem IA)", ProcessingCategory.Original.ToDisplayLabel());
        Assert.Equal("2X Natural / Fotos", ProcessingCategory.Upscale2xNatural.ToDisplayLabel());
        Assert.Equal("4X Anime / Ilustração", ProcessingCategory.Upscale4xAnime.ToDisplayLabel());
    }
}
