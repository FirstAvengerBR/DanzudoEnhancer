using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Linq;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DanzudoEnhancer.Core.Diagnostics;
using DanzudoEnhancer.Core.Models;
using DanzudoEnhancer.Core.Presets;

namespace DanzudoEnhancer.UI.ViewModels;

public partial class PresetChipItem : ObservableObject
{
    public string Name { get; }
    public string DisplayLabel { get; }
    public string Description { get; }
    public bool IsVideo { get; }
    public bool IsCustom { get; }
    public IRelayCommand ApplyCommand { get; }
    public IRelayCommand? DeleteCommand { get; }

    [ObservableProperty] private bool _isSelected;

    public PresetChipItem(
        string name,
        string displayLabel,
        string description,
        bool isVideo,
        bool isCustom,
        IRelayCommand applyCommand,
        IRelayCommand? deleteCommand = null)
    {
        Name = name;
        DisplayLabel = displayLabel;
        Description = description;
        IsVideo = isVideo;
        IsCustom = isCustom;
        ApplyCommand = applyCommand;
        DeleteCommand = deleteCommand;
    }
}

/// <summary>
/// Manages built-in PT-BR photo/video presets alongside persistent JSON custom user presets,
/// with live active-preset visual selection tracking.
/// </summary>
public partial class PresetViewModel : ViewModelBase
{
    private readonly UserPresetStore _store;
    private readonly List<PresetChipItem> _allPresets = new();
    private List<UserPresetEntry> _userPresets = new();

    public ObservableCollection<PresetChipItem> VisiblePresets { get; } = new();

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsFilterAll))]
    [NotifyPropertyChangedFor(nameof(IsFilterPhoto))]
    [NotifyPropertyChangedFor(nameof(IsFilterVideo))]
    [NotifyPropertyChangedFor(nameof(IsFilterCustom))]
    private string _activeFilter = "Todos";

    [ObservableProperty] private string _activePresetName = string.Empty;
    [ObservableProperty] private string _newPresetName = string.Empty;
    [ObservableProperty] private bool _isSaveBoxVisible;

    public bool IsFilterAll => ActiveFilter == "Todos";
    public bool IsFilterPhoto => ActiveFilter == "Fotos";
    public bool IsFilterVideo => ActiveFilter == "Vídeos";
    public bool IsFilterCustom => ActiveFilter == "Meus";

    public event Action<ImagePreset>? ImagePresetApplied;
    public event Action<VideoPreset>? VideoPresetApplied;
    public event Action<UserPresetEntry>? UserPresetApplied;
    public event Func<string, UserPresetEntry?>? CreateCurrentPresetRequested;

    public PresetViewModel(UserPresetStore store)
    {
        _store = store;
        ReloadAll();
    }

    public void MarkActivePreset(string? name)
    {
        string target = (name ?? string.Empty).Trim();
        ActivePresetName = target;
        foreach (var item in _allPresets)
        {
            item.IsSelected = !string.IsNullOrEmpty(target) &&
                              string.Equals(item.Name, target, StringComparison.OrdinalIgnoreCase);
        }
    }

    public void ClearActivePreset()
    {
        if (string.IsNullOrEmpty(ActivePresetName)) return;
        MarkActivePreset(null);
    }

    public void ReloadAll()
    {
        _allPresets.Clear();
        _userPresets = _store.LoadAll();

        foreach (var p in PresetCatalog.ImagePresets)
        {
            var preset = p;
            _allPresets.Add(new PresetChipItem(
                name: p.Name,
                displayLabel: p.Name,
                description: p.Description,
                isVideo: false,
                isCustom: false,
                applyCommand: new RelayCommand(() =>
                {
                    MarkActivePreset(preset.Name);
                    ImagePresetApplied?.Invoke(preset);
                })));
        }

        foreach (var p in PresetCatalog.VideoPresets)
        {
            var preset = p;
            _allPresets.Add(new PresetChipItem(
                name: p.Name,
                displayLabel: $"{p.Name} (Vídeo)",
                description: p.Description,
                isVideo: true,
                isCustom: false,
                applyCommand: new RelayCommand(() =>
                {
                    MarkActivePreset(preset.Name);
                    VideoPresetApplied?.Invoke(preset);
                })));
        }

        foreach (var u in _userPresets)
        {
            var custom = u;
            _allPresets.Add(new PresetChipItem(
                name: custom.Name,
                displayLabel: custom.IsVideo ? $"{custom.Name} (Meu Vídeo)" : $"{custom.Name} (Meu)",
                description: string.IsNullOrWhiteSpace(custom.Description) ? "Predefinição personalizada do usuário" : custom.Description,
                isVideo: custom.IsVideo,
                isCustom: true,
                applyCommand: new RelayCommand(() =>
                {
                    MarkActivePreset(custom.Name);
                    UserPresetApplied?.Invoke(custom);
                }),
                deleteCommand: new RelayCommand(() => DeleteCustomPreset(custom.Name))));
        }

        if (!string.IsNullOrEmpty(ActivePresetName))
            MarkActivePreset(ActivePresetName);

        ApplyFilter();
    }

    partial void OnActiveFilterChanged(string value) => ApplyFilter();

    private void ApplyFilter()
    {
        VisiblePresets.Clear();
        IEnumerable<PresetChipItem> filtered = ActiveFilter switch
        {
            "Fotos" => _allPresets.Where(p => !p.IsVideo),
            "Vídeos" => _allPresets.Where(p => p.IsVideo),
            "Meus" => _allPresets.Where(p => p.IsCustom),
            _ => _allPresets
        };

        foreach (var item in filtered)
            VisiblePresets.Add(item);
    }

    [RelayCommand] public void SetFilterAll() => ActiveFilter = "Todos";
    [RelayCommand] public void SetFilterPhoto() => ActiveFilter = "Fotos";
    [RelayCommand] public void SetFilterVideo() => ActiveFilter = "Vídeos";
    [RelayCommand] public void SetFilterCustom() => ActiveFilter = "Meus";

    [RelayCommand]
    public void ToggleSaveBox() => IsSaveBoxVisible = !IsSaveBoxVisible;

    [RelayCommand]
    public void SaveCustomPreset()
    {
        string trimmed = (NewPresetName ?? string.Empty).Trim();
        if (string.IsNullOrWhiteSpace(trimmed))
            return;

        UserPresetEntry? entry = CreateCurrentPresetRequested?.Invoke(trimmed);
        if (entry == null) return;

        _store.SaveOrUpdate(entry);
        NewPresetName = string.Empty;
        IsSaveBoxVisible = false;
        ActivePresetName = trimmed;
        ReloadAll();
        LoggerService.Instance.LogInfo($"Predefinição personalizada salva: '{trimmed}'.");
    }

    [RelayCommand]
    public void DeleteCustomPreset(string name)
    {
        if (_store.Delete(name))
        {
            if (string.Equals(ActivePresetName, name, StringComparison.OrdinalIgnoreCase))
                ActivePresetName = string.Empty;
            ReloadAll();
            LoggerService.Instance.LogInfo($"Predefinição personalizada removida: '{name}'.");
        }
    }
}
