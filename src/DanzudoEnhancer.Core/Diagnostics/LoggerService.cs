using System;
using System.Collections.Concurrent;
using System.Collections.Generic;

namespace DanzudoEnhancer.Core.Diagnostics;

public enum LogLevel
{
    Info,
    Warning,
    Error,
    Debug
}

public record LogMessage(
    DateTime Timestamp,
    LogLevel Level,
    string Message
)
{
    public string Formatted => $"[{Timestamp:HH:mm:ss}] [{Level.ToString().ToUpper()}] {Message}";
}

public class LoggerService
{
    private static readonly Lazy<LoggerService> _instance = new(() => new LoggerService());
    public static LoggerService Instance => _instance.Value;

    private readonly ConcurrentQueue<LogMessage> _logs = new();
    private const int MaxLogEntries = 1000;

    public event Action<LogMessage>? OnMessageLogged;

    public void Log(string message, LogLevel level = LogLevel.Info)
    {
        var log = new LogMessage(DateTime.Now, level, message);
        _logs.Enqueue(log);

        while (_logs.Count > MaxLogEntries)
        {
            _logs.TryDequeue(out _);
        }

        OnMessageLogged?.Invoke(log);
    }

    public void LogInfo(string message) => Log(message, LogLevel.Info);
    public void LogWarning(string message) => Log(message, LogLevel.Warning);
    public void LogError(string message) => Log(message, LogLevel.Error);
    public void LogDebug(string message) => Log(message, LogLevel.Debug);

    public IReadOnlyList<LogMessage> GetRecentLogs() => _logs.ToArray();
}
