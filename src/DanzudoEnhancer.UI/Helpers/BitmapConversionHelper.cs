using System;
using System.IO;
using Avalonia;
using Avalonia.Media.Imaging;
using Avalonia.Platform;
using DanzudoEnhancer.Core.Diagnostics;
using OpenCvSharp;

namespace DanzudoEnhancer.UI.Helpers;

public static class BitmapConversionHelper
{
    /// <summary>
    /// Converts an OpenCV Mat (BGR, BGRA, or Gray) directly into an Avalonia WriteableBitmap.
    /// Fast memory copy with zero disk overhead.
    /// </summary>
    public static WriteableBitmap? ToAvaloniaBitmap(Mat? mat)
    {
        if (mat == null || mat.Empty())
            return null;

        int width = mat.Width;
        int height = mat.Height;
        bool hasAlpha = mat.Channels() == 4;

        using Mat bgraMat = new Mat();
        if (mat.Channels() == 3)
        {
            Cv2.CvtColor(mat, bgraMat, ColorConversionCodes.BGR2BGRA);
        }
        else if (mat.Channels() == 1)
        {
            Cv2.CvtColor(mat, bgraMat, ColorConversionCodes.GRAY2BGRA);
        }
        else
        {
            mat.CopyTo(bgraMat);
        }

        var writeableBitmap = new WriteableBitmap(
            new PixelSize(width, height),
            new Vector(96, 96),
            PixelFormat.Bgra8888,
            hasAlpha ? AlphaFormat.Unpremul : AlphaFormat.Opaque);

        using (var lockedBitmap = writeableBitmap.Lock())
        {
            int rowBytes = width * 4;
            long srcStep = bgraMat.Step();
            int dstStride = lockedBitmap.RowBytes;

            unsafe
            {
                byte* srcPtr = (byte*)bgraMat.Data.ToPointer();
                byte* dstPtr = (byte*)lockedBitmap.Address.ToPointer();

                for (int y = 0; y < height; y++)
                {
                    Buffer.MemoryCopy(
                        srcPtr + (y * srcStep),
                        dstPtr + (y * (long)dstStride),
                        dstStride,
                        rowBytes);
                }
            }
        }

        return writeableBitmap;
    }

    /// <summary>
    /// Loads an image from disk directly to an OpenCV Mat and converts to WriteableBitmap.
    /// </summary>
    public static (Mat? Mat, WriteableBitmap? Bitmap) LoadFromFile(string path)
    {
        if (!File.Exists(path))
            return (null, null);

        try
        {
            Mat mat = Cv2.ImRead(path, ImreadModes.Color);
            if (mat.Empty())
            {
                mat.Dispose();
                LoggerService.Instance.LogWarning($"Não foi possível decodificar a imagem: {Path.GetFileName(path)}");
                return (null, null);
            }

            var bmp = ToAvaloniaBitmap(mat);
            return (mat, bmp);
        }
        catch (Exception ex)
        {
            LoggerService.Instance.LogError($"Erro ao carregar imagem '{Path.GetFileName(path)}': {ex.Message}");
            return (null, null);
        }
    }
}
