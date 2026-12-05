using System;
using System.IO;
using System.Text.Json;

namespace DanzudoEnhancer.Core.Configuration;

public class SettingsService
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true
    };

    private readonly AssetPaths _paths;
    private readonly object _ioLock = new();

    public AppSettings Current { get; private set; }

    public SettingsService(AssetPaths paths)
    {
        _paths = paths ?? throw new ArgumentNullException(nameof(paths));
        Current = Load();
    }

    public AppSettings Load()
    {
        lock (_ioLock)
        {
            try
            {
                string filePath = _paths.SettingsFilePath;
                if (!File.Exists(filePath))
                    return new AppSettings();

                string json = File.ReadAllText(filePath);
                var loaded = JsonSerializer.Deserialize<AppSettings>(json, JsonOptions);
                Current = loaded ?? new AppSettings();
                return Current;
            }
            catch
            {
                Current = new AppSettings();
                return Current;
            }
        }
    }

    public void Save(AppSettings? settings = null)
    {
        lock (_ioLock)
        {
            if (settings != null)
                Current = settings;

            try
            {
                string filePath = _paths.SettingsFilePath;
                string? dir = Path.GetDirectoryName(filePath);
                if (!string.IsNullOrWhiteSpace(dir))
                    Directory.CreateDirectory(dir);

                string json = JsonSerializer.Serialize(Current, JsonOptions);
                File.WriteAllText(filePath, json);
            }
            catch
            {
                // Ignore persistence errors to keep app usable
            }
        }
    }
}
