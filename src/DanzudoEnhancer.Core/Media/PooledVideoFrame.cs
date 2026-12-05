using System;
using System.Buffers;
using System.Runtime.InteropServices;
using System.Threading;
using DanzudoEnhancer.Core.Filters;
using OpenCvSharp;

namespace DanzudoEnhancer.Core.Media;

/// <summary>
/// ArrayPool-backed raw BGR24 video frame buffer for bounded-memory zero-disk streaming.
/// Uses Marshal.Copy for GC-safe transfers across async boundaries.
/// </summary>
public sealed class PooledVideoFrame : IDisposable
{
    private byte[]? _buffer;

    public byte[] Buffer => _buffer ?? throw new ObjectDisposedException(nameof(PooledVideoFrame));
    public int ByteLength { get; }
    public int Width { get; }
    public int Height { get; }
    public int FrameIndex { get; }

    public PooledVideoFrame(int width, int height, int frameIndex)
    {
        Width = width;
        Height = height;
        FrameIndex = frameIndex;
        ByteLength = checked(width * height * 3);
        _buffer = ArrayPool<byte>.Shared.Rent(ByteLength);
    }

    public Mat ToMat()
    {
        byte[] buf = Buffer;
        Mat mat = new Mat(Height, Width, MatType.CV_8UC3);
        try
        {
            CopyToMat(mat, buf);
            return mat;
        }
        catch
        {
            mat.Dispose();
            throw;
        }
    }

    public void CopyToMat(Mat dst) => CopyToMat(dst, Buffer);

    private void CopyToMat(Mat dst, byte[] buf)
    {
        if (dst.Width != Width || dst.Height != Height || dst.Type() != MatType.CV_8UC3)
            throw new ArgumentException("Dimensões ou tipo do Mat de destino incompatíveis com o quadro.");

        if (dst.IsContinuous())
        {
            Marshal.Copy(buf, 0, dst.Data, ByteLength);
            return;
        }

        int rowBytes = Width * 3;
        long dstStep = dst.Step();
        for (int y = 0; y < Height; y++)
        {
            Marshal.Copy(buf, y * rowBytes, IntPtr.Add(dst.Data, checked((int)(y * dstStep))), rowBytes);
        }
    }

    public static PooledVideoFrame FromMat(Mat src, int frameIndex)
    {
        Mat bgr = FilterMatHelper.EnsureBgr8(src, out bool disposeBgr);
        try
        {
            var frame = new PooledVideoFrame(bgr.Width, bgr.Height, frameIndex);
            try
            {
                byte[] buf = frame.Buffer;
                if (bgr.IsContinuous())
                {
                    Marshal.Copy(bgr.Data, buf, 0, frame.ByteLength);
                }
                else
                {
                    int h = bgr.Height;
                    int rowBytes = bgr.Width * 3;
                    long srcStep = bgr.Step();
                    for (int y = 0; y < h; y++)
                    {
                        Marshal.Copy(IntPtr.Add(bgr.Data, checked((int)(y * srcStep))), buf, y * rowBytes, rowBytes);
                    }
                }
                return frame;
            }
            catch
            {
                frame.Dispose();
                throw;
            }
        }
        finally
        {
            if (disposeBgr) bgr.Dispose();
        }
    }

    public void Dispose()
    {
        byte[]? buf = Interlocked.Exchange(ref _buffer, null);
        if (buf != null)
        {
            ArrayPool<byte>.Shared.Return(buf);
        }
    }
}
