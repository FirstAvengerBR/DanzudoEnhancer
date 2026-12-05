using System;
using Avalonia;
using Avalonia.Threading;

namespace DanzudoEnhancer.UI.Helpers;

/// <summary>
/// Safely marshals updates to Avalonia's UI thread when running inside a live UI session,
/// and invokes synchronously when running inside headless xUnit tests without an Application lifetime.
/// </summary>
public static class UiThreadHelper
{
    public static void Post(Action action)
    {
        if (action == null) return;

        if (Application.Current == null)
        {
            action();
            return;
        }

        if (Dispatcher.UIThread.CheckAccess())
        {
            action();
        }
        else
        {
            Dispatcher.UIThread.Post(action);
        }
    }
}
