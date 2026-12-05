using System;
using Avalonia.Controls;
using Avalonia.Interactivity;
using DanzudoEnhancer.UI.ViewModels;

namespace DanzudoEnhancer.UI.Views;

public partial class ModelManagerWindow : Window
{
    public ModelManagerWindow()
    {
        InitializeComponent();
        Opened += OnWindowOpened;
    }

    private async void OnWindowOpened(object? sender, EventArgs e)
    {
        if (DataContext is ModelManagerViewModel vm)
        {
            await vm.RefreshStatusAsync();
        }
    }

    private void OnCloseClick(object? sender, RoutedEventArgs e)
    {
        Close();
    }
}
