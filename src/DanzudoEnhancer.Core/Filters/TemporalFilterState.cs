using System;

namespace DanzudoEnhancer.Core.Filters;

/// <summary>
/// Maintains exponentially smoothed (EMA) frame-global photometric statistics across sequential video frames
/// to eliminate brightness/exposure flicker in filters like De-Haze without introducing motion ghosting.
/// Call <see cref="Reset"/> immediately on detected scene cuts.
/// </summary>
public sealed class TemporalFilterState
{
    private bool _hasAtmosphericLight;
    private float _aB;
    private float _aG;
    private float _aR;

    /// <summary>
    /// EMA blend factor for incoming frame statistics (0.02 = very smooth, 1.0 = no smoothing).
    /// </summary>
    public float Alpha { get; }

    public bool HasAtmosphericLight => _hasAtmosphericLight;

    public TemporalFilterState(float alpha = 0.18f)
    {
        Alpha = Math.Clamp(alpha, 0.02f, 1.0f);
    }

    public (float aB, float aG, float aR) SmoothAtmosphericLight(float rawB, float rawG, float rawR)
    {
        if (!_hasAtmosphericLight)
        {
            _aB = rawB;
            _aG = rawG;
            _aR = rawR;
            _hasAtmosphericLight = true;
            return (_aB, _aG, _aR);
        }

        float inv = 1.0f - Alpha;
        _aB = _aB * inv + rawB * Alpha;
        _aG = _aG * inv + rawG * Alpha;
        _aR = _aR * inv + rawR * Alpha;
        return (_aB, _aG, _aR);
    }

    public void Reset()
    {
        _hasAtmosphericLight = false;
        _aB = 0f;
        _aG = 0f;
        _aR = 0f;
    }
}
