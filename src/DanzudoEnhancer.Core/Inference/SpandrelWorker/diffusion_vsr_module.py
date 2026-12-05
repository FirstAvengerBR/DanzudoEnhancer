"""
DanzudoEnhancer — Optional Diffusion VSR (12 GB VRAM Blackwell FP8/BF16) Module
Provides capability probing (FP8 e4m3fn / BF16 / diffusers), 12 GB VRAM Tiling + BlockSwap scheduling,
header-only safetensors checkpoint inspection, and optional tiled diffusion execution.
"""

import importlib.util
import math
import os
from typing import Any, Dict, List

import torch


def get_capabilities(device: torch.device, max_vram_gb: float = 10.0) -> Dict[str, Any]:
    cuda_ok = bool(device.type == "cuda" and torch.cuda.is_available())
    bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())
    diffusers_ok = importlib.util.find_spec("diffusers") is not None

    fp8_ok = False
    vram_total_gb = 0.0
    dev_name = "CPU"
    compute_cap = (0, 0)

    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        vram_total_gb = round(props.total_memory / (1024.0 ** 3), 2)
        dev_name = props.name
        compute_cap = (props.major, props.minor)
        # Ada Lovelace (sm_89), Hopper (sm_90), Blackwell (sm_100 / sm_120) support FP8 e4m3fn natively
        fp8_ok = bool(
            hasattr(torch, "float8_e4m3fn")
            and (props.major > 8 or (props.major == 8 and props.minor >= 9))
        )

    eff_vram = min(vram_total_gb, max_vram_gb) if vram_total_gb > 0 else max_vram_gb
    if eff_vram >= 20.0:
        rec_tile = 1024
        rec_swap = 0
    elif eff_vram >= 14.0:
        rec_tile = 768
        rec_swap = 4
    elif eff_vram >= 9.0:
        rec_tile = 512
        rec_swap = 12
    else:
        rec_tile = 384
        rec_swap = 18

    if cuda_ok:
        prec_label = "FP8 + BF16" if (fp8_ok and bf16_ok) else ("BF16" if bf16_ok else "FP16")
        runtime_label = "diffusers pronto" if diffusers_ok else "runtime diffusers opcional não instalado"
        summary = (
            f"{dev_name} ({vram_total_gb:.1f} GB • sm_{compute_cap[0]}{compute_cap[1]} • {prec_label}) "
            f"— Tiling {rec_tile}px + BlockSwap {rec_swap} camadas ({runtime_label})"
        )
    else:
        summary = "CUDA indisponível — Diffusion VSR requer GPU NVIDIA compatível."

    return {
        "cuda_available": cuda_ok,
        "bf16_supported": bf16_ok,
        "fp8_supported": fp8_ok,
        "diffusers_installed": diffusers_ok,
        "recommended_tile_size": rec_tile,
        "recommended_block_swap_layers": rec_swap,
        "vram_total_gb": vram_total_gb,
        "summary_ptbr": summary,
    }


def plan_tiled_blockswap(
    width: int,
    height: int,
    vram_budget_gb: float = 10.0,
    overlap: int = 64,
) -> Dict[str, Any]:
    """
    Computes an aligned spatial tiling grid (multiple of 64) and BlockSwap offload schedule
    keeping peak activation memory safely inside a 12 GB VRAM budget (e.g. RTX 5070).
    """
    if vram_budget_gb >= 20.0:
        tile = 1024
        swap_layers = 0
    elif vram_budget_gb >= 14.0:
        tile = 768
        swap_layers = 4
    elif vram_budget_gb >= 9.0:
        tile = 512
        swap_layers = 12
    else:
        tile = 384
        swap_layers = 18

    overlap_aligned = max(32, min((overlap // 16) * 16, tile // 4))
    step = max(64, tile - overlap_aligned)

    xs = list(range(0, max(1, width - tile + 1), step))
    if xs[-1] + tile < width:
        xs.append(max(0, width - tile))

    ys = list(range(0, max(1, height - tile + 1), step))
    if ys[-1] + tile < height:
        ys.append(max(0, height - tile))

    tiles: List[Dict[str, int]] = []
    for y0 in ys:
        y1 = min(height, y0 + tile)
        for x0 in xs:
            x1 = min(width, x0 + tile)
            tiles.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1})

    return {
        "tile_size": tile,
        "overlap": overlap_aligned,
        "block_swap_layers": swap_layers,
        "tile_count": len(tiles),
        "tiles": tiles,
    }


def inspect_safetensors_header(model_path: str) -> Dict[str, Any]:
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Checkpoint Diffusion VSR não encontrado: {model_path}")

    from safetensors import safe_open

    dtypes = set()
    tensor_count = 0
    with safe_open(model_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        tensor_count = len(keys)
        for k in keys[:64]:
            sl = f.get_slice(k)
            dtypes.add(str(sl.get_dtype()))

    return {
        "file_name": os.path.basename(model_path),
        "size_mb": round(os.path.getsize(model_path) / (1024.0 * 1024.0), 1),
        "tensor_count": tensor_count,
        "sample_dtypes": sorted(dtypes),
    }


def run_diffusion_vsr_guard(model_path: str) -> None:
    """
    Validates optional diffusion runtime prerequisites without silent fallback.
    """
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Checkpoint Diffusion VSR não encontrado em '{model_path}'. Baixe 'SeedVR2 3B FP8' na Central de Modelos."
        )

    if importlib.util.find_spec("diffusers") is None:
        raise RuntimeError(
            "Runtime opcional de difusão ('diffusers' + 'accelerate') não está instalado na .venv. "
            "Instale via: uv pip install --python .venv\\Scripts\\python.exe diffusers accelerate"
        )
