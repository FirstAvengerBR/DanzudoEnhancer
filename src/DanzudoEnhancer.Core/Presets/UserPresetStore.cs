using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using DanzudoEnhancer.Core.Configuration;
using DanzudoEnhancer.Core.Models;

namespace DanzudoEnhancer.Core.Presets;

public sealed class UserPresetEntry
{
    public string Name { get; set; } = string.Empty;
    public string Description { get; set; } = string.Empty;
    public bool IsVideo { get; set; }
    public DateTime SavedAtUtc { get; set; } = DateTime.UtcNow;
    public ImageProcessingOptions? ImageSettings { get; set; }
    public VideoProcessingOptions? VideoSettings { get; set; }
}

/// <summary>
/// Persists user-created photo and video presets in JSON inside the managed assets folder.
/// </summary>
public class UserPresetStore
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true
    };

    private readonly AssetPaths _paths;
    private readonly object _lock = new();

    public UserPresetStore(AssetPaths? paths = null)
    {
        _paths = paths ?? AssetPaths.Default;
    }

    public List<UserPresetEntry> LoadAll()
    {
        lock (_lock)
        {
            try
            {
                string file = _paths.UserPresetsFilePath;
                if (!File.Exists(file))
                    return new List<UserPresetEntry>();

                string json = File.ReadAllText(file);
                return JsonSerializer.Deserialize<List<UserPresetEntry>>(json, JsonOptions) ?? new List<UserPresetEntry>();
            }
            catch
            {
                return new List<UserPresetEntry>();
            }
        }
    }

    public void SaveOrUpdate(UserPresetEntry entry)
    {
        if (string.IsNullOrWhiteSpace(entry.Name))
            throw new ArgumentException("Nome do preset não pode ser vazio.", nameof(entry));

        lock (_lock)
        {
            var list = LoadAll();
            int existingIdx = list.FindIndex(p => string.Equals(p.Name, entry.Name, StringComparison.OrdinalIgnoreCase));
            entry.SavedAtUtc = DateTime.UtcNow;

            if (existingIdx >= 0)
                list[existingIdx] = entry;
            else
                list.Add(entry);

            WriteAllLocked(list);
        }
    }

    public bool Delete(string name)
    {
        if (string.IsNullOrWhiteSpace(name))
            return false;

        lock (_lock)
        {
            var list = LoadAll();
            int removed = list.RemoveAll(p => string.Equals(p.Name, name, StringComparison.OrdinalIgnoreCase));
            if (removed > 0)
            {
                WriteAllLocked(list);
                return true;
            }
            return false;
        }
    }

    private void WriteAllLocked(List<UserPresetEntry> list)
    {
        string file = _paths.UserPresetsFilePath;
        string? dir = Path.GetDirectoryName(file);
        if (!string.IsNullOrWhiteSpace(dir))
            Directory.CreateDirectory(dir);

        string json = JsonSerializer.Serialize(list.OrderBy(p => p.Name, StringComparer.OrdinalIgnoreCase).ToList(), JsonOptions);
        File.WriteAllText(file, json);
    }
}
