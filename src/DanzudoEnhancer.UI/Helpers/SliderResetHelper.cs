using System;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;

namespace DanzudoEnhancer.UI.Helpers;

/// <summary>
/// Attached behavior enabling Lightroom/DaVinci-style double-click reset on any Avalonia Slider.
/// Usage: helpers:SliderResetHelper.DefaultValue="1.0"
/// </summary>
public static class SliderResetHelper
{
    public static readonly AttachedProperty<double> DefaultValueProperty =
        AvaloniaProperty.RegisterAttached<Slider, double>(
            "DefaultValue",
            typeof(SliderResetHelper),
            defaultValue: double.NaN);

    static SliderResetHelper()
    {
        DefaultValueProperty.Changed.AddClassHandler<Slider>(OnDefaultValueChanged);
    }

    public static double GetDefaultValue(Slider element) => element.GetValue(DefaultValueProperty);
    public static void SetDefaultValue(Slider element, double value) => element.SetValue(DefaultValueProperty, value);

    private static void OnDefaultValueChanged(Slider slider, AvaloniaPropertyChangedEventArgs e)
    {
        slider.DoubleTapped -= OnSliderDoubleTapped;
        if (e.NewValue is double val && !double.IsNaN(val))
        {
            slider.DoubleTapped += OnSliderDoubleTapped;
        }
    }

    private static void OnSliderDoubleTapped(object? sender, TappedEventArgs e)
    {
        if (sender is Slider slider)
        {
            double def = GetDefaultValue(slider);
            if (!double.IsNaN(def))
            {
                slider.Value = Math.Clamp(def, slider.Minimum, slider.Maximum);
                e.Handled = true;
            }
        }
    }
}
