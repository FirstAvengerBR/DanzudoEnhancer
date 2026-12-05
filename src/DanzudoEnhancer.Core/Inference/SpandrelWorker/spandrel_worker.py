"""
DanzudoEnhancer — Persistent PyTorch CUDA + Spandrel Worker Daemon
Zero-disk IPC via Windows Named Shared Memory (mmap tagname) + JSON-Lines over stdin/stdout.
Optimized for NVIDIA RTX 5070 (Blackwell sm_120, BF16/FP16, 12GB GDDR7).
"""

import sys
import os

# Reserve original stdout strictly for JSON-RPC responses; redirect all library prints to stderr.
REAL_STDOUT = sys.stdout
sys.stdout = sys.stderr

import gc
import json
import math
import mmap
import time
import traceback
from collections import OrderedDict

import cv2
import numpy as np
import torch
import spandrel

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import rife_module
import diffusion_vsr_module


def send_json(payload: dict) -> None:
    REAL_STDOUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    REAL_STDOUT.flush()


if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
BF16_SUPPORTED = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())


def get_vram_stats_mb() -> tuple[float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0
    try:
        props = torch.cuda.get_device_properties(0)
        total_mb = props.total_memory / (1024.0 * 1024.0)
        alloc_mb = torch.cuda.memory_allocated(0) / (1024.0 * 1024.0)
        return total_mb, alloc_mb
    except Exception:
        return 0.0, 0.0


def select_dtype(descriptor, precision: str) -> torch.dtype:
    if DEVICE.type != "cuda":
        return torch.float32

    prec = (precision or "auto").lower()
    if prec == "fp32":
        return torch.float32
    if prec == "bf16":
        if BF16_SUPPORTED and getattr(descriptor, "supports_bfloat16", False):
            return torch.bfloat16
        return torch.float32
    if prec == "fp16":
        if getattr(descriptor, "supports_half", False):
            return torch.float16
        return torch.float32

    # Auto: prefer BF16 on Blackwell/Ada when supported by architecture, then FP16, else FP32
    if BF16_SUPPORTED and getattr(descriptor, "supports_bfloat16", False):
        return torch.bfloat16
    if getattr(descriptor, "supports_half", False):
        return torch.float16
    return torch.float32


class LruModelCache:
    def __init__(self, max_models: int = 3):
        self.max_models = max_models
        self._cache: OrderedDict[tuple[str, str], tuple[object, torch.dtype]] = OrderedDict()

    def get_or_load(self, model_path: str, precision: str = "auto", max_vram_gb: float = 10.0):
        norm_path = os.path.abspath(model_path)
        key = (norm_path, (precision or "auto").lower())

        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        # Enforce VRAM budget and max count before loading a new model
        self._evict_if_needed(max_vram_gb)

        loader = spandrel.ModelLoader(device=DEVICE)
        desc = loader.load_from_file(norm_path)
        desc.model.eval()
        dtype = select_dtype(desc, precision)
        desc.model.to(device=DEVICE, dtype=dtype)

        self._cache[key] = (desc, dtype)
        return desc, dtype

    def force_fp32(self, model_path: str, precision: str):
        norm_path = os.path.abspath(model_path)
        key = (norm_path, (precision or "auto").lower())
        if key in self._cache:
            desc, _ = self._cache[key]
            desc.model.to(device=DEVICE, dtype=torch.float32)
            self._cache[key] = (desc, torch.float32)
            return desc, torch.float32
        return self.get_or_load(model_path, "fp32")

    def _evict_if_needed(self, max_vram_gb: float):
        while len(self._cache) >= self.max_models:
            _, (old_desc, _) = self._cache.popitem(last=False)
            del old_desc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if torch.cuda.is_available() and len(self._cache) > 0:
            reserved_gb = torch.cuda.memory_reserved(0) / (1024.0 ** 3)
            while reserved_gb > max(2.0, max_vram_gb - 2.0) and len(self._cache) > 0:
                _, (old_desc, _) = self._cache.popitem(last=False)
                del old_desc
                gc.collect()
                torch.cuda.empty_cache()
                reserved_gb = torch.cuda.memory_reserved(0) / (1024.0 ** 3)

    def unload_all(self):
        self._cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


MODEL_CACHE = LruModelCache(max_models=3)
RIFE_CACHE: dict[tuple[str, str], rife_module.RifeV4Runner] = {}


def get_or_load_rife(model_path: str, precision: str = "auto") -> rife_module.RifeV4Runner:
    norm_path = os.path.abspath(model_path)
    key = (norm_path, (precision or "auto").lower())
    runner = RIFE_CACHE.get(key)
    if runner is not None:
        return runner
    if len(RIFE_CACHE) >= 2:
        RIFE_CACHE.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    runner = rife_module.RifeV4Runner(
        norm_path,
        device=DEVICE,
        precision=precision,
        bf16_supported=BF16_SUPPORTED,
    )
    RIFE_CACHE[key] = runner
    return runner


def unload_all_models() -> None:
    RIFE_CACHE.clear()
    MODEL_CACHE.unload_all()

# Standard FFHQ 512x512 5-point facial alignment template (right eye, left eye, nose, right mouth, left mouth)
FFHQ_5PTS_512 = np.array([
    [192.98138, 239.94708],
    [318.90277, 240.19360],
    [256.63416, 314.01935],
    [201.26117, 371.41043],
    [313.08905, 371.15118],
], dtype=np.float32)


def detect_faces_yunet(bgr: np.ndarray, detector_path: str, score_threshold: float = 0.72):
    h, w = bgr.shape[:2]
    detector = cv2.FaceDetectorYN.create(
        detector_path,
        "",
        (w, h),
        score_threshold=score_threshold,
        nms_threshold=0.3,
        top_k=50,
    )
    _, faces = detector.detect(bgr)
    if faces is None or len(faces) == 0:
        return []
    return faces


def make_soft_face_mask_512() -> np.ndarray:
    mask = np.zeros((512, 512), dtype=np.float32)
    cv2.ellipse(mask, (256, 266), (200, 224), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=24.0, sigmaY=24.0)
    return np.clip(mask, 0.0, 1.0)


def restore_single_aligned_face(desc, aligned_bgr_512: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(aligned_bgr_512, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(((rgb - 0.5) / 0.5).transpose(2, 0, 1))).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        out = desc(tensor)
    if isinstance(out, (tuple, list)):
        out = out[0]
    out_rgb = (out.squeeze(0).float().clamp(-1.0, 1.0) * 0.5 + 0.5).cpu().numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.clip(np.round(out_rgb * 255.0), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def make_cosine_blend_mask(h: int, w: int, overlap_top: int, overlap_bottom: int, overlap_left: int, overlap_right: int) -> np.ndarray:
    mask_y = np.ones(h, dtype=np.float32)
    mask_x = np.ones(w, dtype=np.float32)

    if overlap_top > 0:
        n = min(overlap_top, h)
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, n, dtype=np.float32))
        mask_y[:n] = np.minimum(mask_y[:n], np.maximum(ramp, 1e-4))
    if overlap_bottom > 0:
        n = min(overlap_bottom, h)
        ramp = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, n, dtype=np.float32))
        mask_y[h - n:] = np.minimum(mask_y[h - n:], np.maximum(ramp, 1e-4))

    if overlap_left > 0:
        n = min(overlap_left, w)
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, n, dtype=np.float32))
        mask_x[:n] = np.minimum(mask_x[:n], np.maximum(ramp, 1e-4))
    if overlap_right > 0:
        n = min(overlap_right, w)
        ramp = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, n, dtype=np.float32))
        mask_x[w - n:] = np.minimum(mask_x[w - n:], np.maximum(ramp, 1e-4))

    return (mask_y[:, None] * mask_x[None, :])[:, :, None]


def _pad_to_multiple(tensor: torch.Tensor, mult: int) -> tuple[torch.Tensor, int, int]:
    if mult <= 1:
        return tensor, 0, 0
    _, _, h, w = tensor.shape
    pad_h = (mult - (h % mult)) % mult
    pad_w = (mult - (w % mult)) % mult
    if pad_h == 0 and pad_w == 0:
        return tensor, 0, 0
    mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
    padded = torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)
    return padded, pad_h, pad_w


def maybe_empty_cuda_cache(threshold_gb: float) -> None:
    if torch.cuda.is_available() and threshold_gb > 0:
        if torch.cuda.memory_reserved(0) > threshold_gb * (1024.0 ** 3):
            torch.cuda.empty_cache()


def pre_bleed_rgb_into_transparent(bgr_u8: np.ndarray, alpha_u8: np.ndarray) -> np.ndarray:
    """Propagate nearest-opaque BGR color into fully transparent pixels (alpha == 0) to prevent edge halos."""
    if not np.any(alpha_u8 == 0):
        return bgr_u8
    seed = alpha_u8 >= 8
    if not np.any(seed):
        seed = alpha_u8 > 0
    if not np.any(seed):
        return bgr_u8

    dist_input = (~seed).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(dist_input, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)

    sy, sx = np.nonzero(seed)
    max_label = int(labels.max())
    lut = np.zeros((max_label + 1, 3), dtype=np.uint8)
    lut[labels[sy, sx]] = bgr_u8[sy, sx]

    out = bgr_u8.copy()
    trans = alpha_u8 == 0
    out[trans] = lut[labels[trans]]
    return out


def compute_aligned_opaque_bbox(alpha_u8: np.ndarray, align_px: int, pad: int = 32) -> tuple[int, int, int, int]:
    h, w = alpha_u8.shape[:2]
    ys, xs = np.nonzero(alpha_u8 > 0)
    if len(xs) == 0:
        return 0, 0, w, h

    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y1 = min(h, int(ys.max()) + 1 + pad)

    if align_px > 1:
        bw = ((x1 - x0 + align_px - 1) // align_px) * align_px
        bh = ((y1 - y0 + align_px - 1) // align_px) * align_px
        x1 = min(w, x0 + bw)
        x0 = max(0, x1 - bw)
        y1 = min(h, y0 + bh)
        y0 = max(0, y1 - bh)

    return x0, y0, x1, y1


def resize_image(img: np.ndarray, target_w: int, target_h: int, downscale_filter: str) -> np.ndarray:
    if img.shape[1] == target_w and img.shape[0] == target_h:
        return img
    is_downscale = target_w < img.shape[1] or target_h < img.shape[0]
    if is_downscale:
        interp = cv2.INTER_LANCZOS4 if (downscale_filter or "").strip().lower() == "lanczos" else cv2.INTER_AREA
    else:
        interp = cv2.INTER_LANCZOS4
    return cv2.resize(img, (target_w, target_h), interpolation=interp)


def run_single_tensor(
    desc,
    dtype: torch.dtype,
    rgb_float_hwc: np.ndarray,
    fallback_fp32_on_nonfinite: bool = True,
) -> np.ndarray:
    # HWC float32 [0..1] -> NCHW on device with multiple-of-16 (or model req) padding
    h, w, _ = rgb_float_hwc.shape
    req_mult = int(getattr(getattr(desc, "size_requirements", None), "multiple_of", 1) or 1)
    pad_mult = max(16, req_mult)
    model_scale = int(getattr(desc, "scale", 1) or 1)

    tensor = torch.from_numpy(np.ascontiguousarray(rgb_float_hwc.transpose(2, 0, 1))).unsqueeze(0)
    tensor_pad, pad_h, pad_w = _pad_to_multiple(tensor, pad_mult)

    with torch.inference_mode():
        out = desc(tensor_pad.to(device=DEVICE, dtype=dtype, non_blocking=True))

    if isinstance(out, (tuple, list)):
        out = out[0]

    out = out.float()
    if fallback_fp32_on_nonfinite and dtype != torch.float32 and not torch.isfinite(out).all():
        sys.stderr.write("[Spandrel] Saída não-finita detectada; retentando bloco em FP32...\n")
        sys.stderr.flush()
        desc.model.to(device=DEVICE, dtype=torch.float32)
        try:
            with torch.inference_mode():
                out = desc(tensor_pad.to(device=DEVICE, dtype=torch.float32, non_blocking=True))
            if isinstance(out, (tuple, list)):
                out = out[0]
            out = out.float()
        finally:
            desc.model.to(device=DEVICE, dtype=dtype)

    if pad_h > 0 or pad_w > 0:
        out = out[:, :, : h * model_scale, : w * model_scale]

    out_np = out.squeeze(0).clamp(0.0, 1.0).cpu().numpy()
    return np.ascontiguousarray(out_np.transpose(1, 2, 0))


def run_tiled_spandrel(
    req_id: int,
    model_path: str,
    precision: str,
    max_vram_gb: float,
    bgr_u8: np.ndarray,
    tile_size: int,
    tile_overlap: int,
    emit_progress: bool = True,
    fallback_fp32_on_nonfinite: bool = True,
    progress_base: float = 0.0,
    progress_span: float = 1.0,
) -> tuple[np.ndarray, int, str]:
    desc, dtype = MODEL_CACHE.get_or_load(model_path, precision, max_vram_gb)
    model_scale = int(getattr(desc, "scale", 1) or 1)

    rgb_float = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w, _ = rgb_float.shape

    def execute_tile(tile_rgb: np.ndarray) -> np.ndarray:
        nonlocal desc, dtype
        try:
            return run_single_tensor(desc, dtype, tile_rgb, fallback_fp32_on_nonfinite=fallback_fp32_on_nonfinite)
        except torch.cuda.OutOfMemoryError:
            raise
        except RuntimeError:
            if dtype != torch.float32:
                desc, dtype = MODEL_CACHE.force_fp32(model_path, precision)
                return run_single_tensor(desc, dtype, tile_rgb, fallback_fp32_on_nonfinite=fallback_fp32_on_nonfinite)
            raise

    # Adaptive tiling: tile_size <= 0 uses untiled single pass for <= 1024px (0 seams)
    # and automatically engages tile=512 + overlap>=32 for > 1024px to fit comfortably in 12 GB VRAM.
    if tile_size <= 0:
        if max(h, w) > 1024:
            effective_tile = 512
            effective_overlap = max(32, tile_overlap)
        else:
            effective_tile = 0
            effective_overlap = tile_overlap
    else:
        effective_tile = tile_size
        effective_overlap = tile_overlap

    # Fast untiled path when image fits within effective_tile, with automatic OOM fallback to tile=384
    if effective_tile <= 0 or (h <= effective_tile and w <= effective_tile):
        try:
            out_rgb = execute_tile(rgb_float)
            if emit_progress:
                send_json({"id": req_id, "event": "progress", "progress": min(1.0, progress_base + progress_span)})
            out_bgr = cv2.cvtColor(np.clip(np.round(out_rgb * 255.0), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            return out_bgr, model_scale, str(dtype).replace("torch.", "")
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            sys.stderr.write(f"[Spandrel] CUDA OOM em passe único ({w}x{h}) -> retentando com tile=384, overlap=32\n")
            sys.stderr.flush()
            effective_tile = 384
            effective_overlap = 32

    # Seamless tiled path with cosine feathering overlap
    overlap = max(8, min(effective_overlap, effective_tile // 4))
    step = max(64, effective_tile - overlap)

    y_starts = list(range(0, max(1, h - effective_tile + 1), step))
    if y_starts[-1] + effective_tile < h:
        y_starts.append(max(0, h - effective_tile))

    x_starts = list(range(0, max(1, w - effective_tile + 1), step))
    if x_starts[-1] + effective_tile < w:
        x_starts.append(max(0, w - effective_tile))

    out_h = h * model_scale
    out_w = w * model_scale
    out_accum = np.zeros((out_h, out_w, 3), dtype=np.float32)
    weight_accum = np.zeros((out_h, out_w, 1), dtype=np.float32)

    total_tiles = len(y_starts) * len(x_starts)
    done_tiles = 0

    for y0 in y_starts:
        y1 = min(h, y0 + effective_tile)
        for x0 in x_starts:
            x1 = min(w, x0 + effective_tile)

            tile_in = rgb_float[y0:y1, x0:x1, :]
            tile_out = execute_tile(tile_in)

            oy0, oy1 = y0 * model_scale, y1 * model_scale
            ox0, ox1 = x0 * model_scale, x1 * model_scale
            th, tw, _ = tile_out.shape

            ov_s = overlap * model_scale
            mask = make_cosine_blend_mask(
                th, tw,
                overlap_top=ov_s if y0 > 0 else 0,
                overlap_bottom=ov_s if y1 < h else 0,
                overlap_left=ov_s if x0 > 0 else 0,
                overlap_right=ov_s if x1 < w else 0,
            )

            out_accum[oy0:oy1, ox0:ox1, :] += tile_out * mask
            weight_accum[oy0:oy1, ox0:ox1, :] += mask

            done_tiles += 1
            if emit_progress:
                frac = progress_base + progress_span * (done_tiles / total_tiles)
                send_json({"id": req_id, "event": "progress", "progress": min(1.0, frac)})

    out_rgb = out_accum / np.maximum(weight_accum, 1e-6)
    out_bgr = cv2.cvtColor(np.clip(np.round(out_rgb * 255.0), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    return out_bgr, model_scale, str(dtype).replace("torch.", "")


def read_bgr_from_shm(shm_name: str, width: int, height: int) -> np.ndarray:
    byte_len = width * height * 3
    mm = mmap.mmap(-1, byte_len, tagname=shm_name, access=mmap.ACCESS_READ)
    try:
        arr = np.frombuffer(mm, dtype=np.uint8).reshape((height, width, 3)).copy()
        return arr
    finally:
        mm.close()


def read_bgra_from_shm(shm_name: str, width: int, height: int) -> np.ndarray:
    byte_len = width * height * 4
    mm = mmap.mmap(-1, byte_len, tagname=shm_name, access=mmap.ACCESS_READ)
    try:
        arr = np.frombuffer(mm, dtype=np.uint8).reshape((height, width, 4)).copy()
        return arr
    finally:
        mm.close()


def write_bgr_to_shm(shm_name: str, bgr: np.ndarray) -> None:
    contig = np.ascontiguousarray(bgr, dtype=np.uint8)
    byte_len = contig.nbytes
    mm = mmap.mmap(-1, byte_len, tagname=shm_name, access=mmap.ACCESS_WRITE)
    try:
        mm.seek(0)
        mm.write(contig.tobytes())
    finally:
        mm.close()


def write_bgra_to_shm(shm_name: str, bgra: np.ndarray) -> None:
    contig = np.ascontiguousarray(bgra, dtype=np.uint8)
    byte_len = contig.nbytes
    mm = mmap.mmap(-1, byte_len, tagname=shm_name, access=mmap.ACCESS_WRITE)
    try:
        mm.seek(0)
        mm.write(contig.tobytes())
    finally:
        mm.close()


def write_bytes_to_shm(shm_name: str, payload: bytes) -> None:
    mm = mmap.mmap(-1, len(payload), tagname=shm_name, access=mmap.ACCESS_WRITE)
    try:
        mm.seek(0)
        mm.write(payload)
    finally:
        mm.close()


def handle_request(req: dict) -> bool:
    req_id = req.get("id", 0)
    cmd = req.get("cmd", "")

    if cmd == "shutdown":
        unload_all_models()
        send_json({"id": req_id, "ok": True})
        return False

    if cmd == "ping":
        total_mb, alloc_mb = get_vram_stats_mb()
        dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        send_json({
            "id": req_id,
            "ok": True,
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device_name": dev_name,
            "bf16_supported": BF16_SUPPORTED,
            "spandrel_version": spandrel.__version__,
            "vram_total_mb": round(total_mb, 1),
            "vram_allocated_mb": round(alloc_mb, 1),
        })
        return True

    if cmd == "unload_all":
        unload_all_models()
        _, alloc_mb = get_vram_stats_mb()
        send_json({"id": req_id, "ok": True, "vram_allocated_mb": round(alloc_mb, 1)})
        return True

    if cmd == "echo_shm":
        t0 = time.perf_counter()
        w = int(req["width"])
        h = int(req["height"])
        arr = read_bgr_from_shm(req["in_shm"], w, h)
        inverted = 255 - arr
        write_bgr_to_shm(req["out_shm"], inverted)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        send_json({"id": req_id, "ok": True, "width": w, "height": h, "elapsed_ms": round(elapsed_ms, 2)})
        return True

    if cmd == "infer_spandrel":
        t0 = time.perf_counter()
        w = int(req["width"])
        h = int(req["height"])
        target_scale = int(req.get("target_scale", 0))
        tile_size = int(req.get("tile_size", 1024))
        tile_overlap = int(req.get("tile_overlap", 32))
        precision = str(req.get("precision", "auto"))
        max_vram_gb = float(req.get("max_vram_gb", 10.0))
        emit_progress = bool(req.get("emit_progress", True))
        downscale_filter = str(req.get("downscale_filter", "area"))
        cuda_empty_cache_gb = float(req.get("cuda_empty_cache_gb", 4.5))
        fallback_fp32_on_nonfinite = bool(req.get("fallback_fp32_on_nonfinite", True))
        model_path = str(req["model_path"])

        bgr_in = read_bgr_from_shm(req["in_shm"], w, h)
        out_bgr, model_scale, dtype_str = run_tiled_spandrel(
            req_id,
            model_path,
            precision,
            max_vram_gb,
            bgr_in,
            tile_size,
            tile_overlap,
            emit_progress=emit_progress,
            fallback_fp32_on_nonfinite=fallback_fp32_on_nonfinite,
        )

        expected_scale = target_scale if target_scale > 0 else model_scale
        target_w = w * expected_scale
        target_h = h * expected_scale
        out_bgr = resize_image(out_bgr, target_w, target_h, downscale_filter)

        write_bgr_to_shm(req["out_shm"], out_bgr)
        maybe_empty_cuda_cache(cuda_empty_cache_gb)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, alloc_mb = get_vram_stats_mb()
        send_json({
            "id": req_id,
            "ok": True,
            "out_width": int(out_bgr.shape[1]),
            "out_height": int(out_bgr.shape[0]),
            "model_scale": model_scale,
            "dtype": dtype_str,
            "elapsed_ms": round(elapsed_ms, 2),
            "vram_allocated_mb": round(alloc_mb, 1),
        })
        return True

    if cmd == "infer_spandrel_rgba":
        t0 = time.perf_counter()
        w = int(req["width"])
        h = int(req["height"])
        target_scale = int(req.get("target_scale", 0))
        tile_size = int(req.get("tile_size", 0))
        tile_overlap = int(req.get("tile_overlap", 32))
        precision = str(req.get("precision", "auto"))
        max_vram_gb = float(req.get("max_vram_gb", 10.0))
        emit_progress = bool(req.get("emit_progress", True))
        rgba_pre_bleed = bool(req.get("rgba_pre_bleed", True))
        crop_opaque_bbox_align = int(req.get("crop_opaque_bbox_align", 64))
        downscale_filter = str(req.get("downscale_filter", "lanczos"))
        cuda_empty_cache_gb = float(req.get("cuda_empty_cache_gb", 4.5))
        fallback_fp32_on_nonfinite = bool(req.get("fallback_fp32_on_nonfinite", True))
        model_path = str(req["model_path"])
        alpha_model_path = req.get("alpha_model_path") or ""

        bgra_in = read_bgra_from_shm(req["in_shm"], w, h)
        bgr_in = bgra_in[:, :, :3]
        alpha_in = bgra_in[:, :, 3]
        has_trans = int(alpha_in.min()) < 255

        x0, y0, x1, y1 = (
            compute_aligned_opaque_bbox(alpha_in, crop_opaque_bbox_align, pad=32)
            if (has_trans and crop_opaque_bbox_align > 0)
            else (0, 0, w, h)
        )
        cropped_bbox = (x0 != 0 or y0 != 0 or x1 != w or y1 != h)

        sub_bgr = bgr_in[y0:y1, x0:x1]
        sub_alpha = alpha_in[y0:y1, x0:x1]
        if has_trans and rgba_pre_bleed:
            sub_bgr = pre_bleed_rgb_into_transparent(sub_bgr, sub_alpha)

        use_alpha_model = bool(has_trans and alpha_model_path and os.path.isfile(alpha_model_path))
        out_bgr_sub, rgb_scale, dtype_str = run_tiled_spandrel(
            req_id,
            model_path,
            precision,
            max_vram_gb,
            sub_bgr,
            tile_size,
            tile_overlap,
            emit_progress=emit_progress,
            fallback_fp32_on_nonfinite=fallback_fp32_on_nonfinite,
            progress_base=0.0,
            progress_span=0.75 if use_alpha_model else 1.0,
        )

        full_h, full_w = h * rgb_scale, w * rgb_scale
        full_bgr = np.zeros((full_h, full_w, 3), dtype=np.uint8)
        full_alpha = np.zeros((full_h, full_w), dtype=np.uint8)
        full_bgr[y0 * rgb_scale : y1 * rgb_scale, x0 * rgb_scale : x1 * rgb_scale] = out_bgr_sub

        if use_alpha_model:
            a3 = np.repeat(sub_alpha[:, :, None], 3, axis=2)
            out_a_sub_bgr, alpha_scale, _ = run_tiled_spandrel(
                req_id,
                alpha_model_path,
                precision,
                max_vram_gb,
                a3,
                tile_size,
                tile_overlap,
                emit_progress=emit_progress,
                fallback_fp32_on_nonfinite=fallback_fp32_on_nonfinite,
                progress_base=0.75,
                progress_span=0.25,
            )
            out_a_sub = np.clip(np.rint(out_a_sub_bgr.mean(axis=2)), 0, 255).astype(np.uint8)
            if alpha_scale != rgb_scale:
                out_a_sub = cv2.resize(
                    out_a_sub,
                    ((x1 - x0) * rgb_scale, (y1 - y0) * rgb_scale),
                    interpolation=cv2.INTER_LANCZOS4,
                )
            full_alpha[y0 * rgb_scale : y1 * rgb_scale, x0 * rgb_scale : x1 * rgb_scale] = out_a_sub
        elif has_trans:
            full_alpha = cv2.resize(alpha_in, (full_w, full_h), interpolation=cv2.INTER_LANCZOS4)
        else:
            full_alpha.fill(255)

        expected_scale = target_scale if target_scale > 0 else rgb_scale
        target_w = w * expected_scale
        target_h = h * expected_scale
        if full_bgr.shape[1] != target_w or full_bgr.shape[0] != target_h:
            full_bgr = resize_image(full_bgr, target_w, target_h, downscale_filter)
            full_alpha = resize_image(full_alpha, target_w, target_h, downscale_filter)

        out_bgra = np.dstack([full_bgr, full_alpha])
        write_bgra_to_shm(req["out_shm"], out_bgra)
        maybe_empty_cuda_cache(cuda_empty_cache_gb)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, alloc_mb = get_vram_stats_mb()
        send_json({
            "id": req_id,
            "ok": True,
            "out_width": int(out_bgra.shape[1]),
            "out_height": int(out_bgra.shape[0]),
            "model_scale": rgb_scale,
            "dtype": dtype_str,
            "used_alpha_model": use_alpha_model,
            "cropped_bbox": cropped_bbox,
            "elapsed_ms": round(elapsed_ms, 2),
            "vram_allocated_mb": round(alloc_mb, 1),
        })
        return True

    if cmd == "infer_face_crop":
        t0 = time.perf_counter()
        w = int(req["width"])
        h = int(req["height"])
        strength = float(req.get("strength", 0.7))
        model_path = str(req["model_path"])

        bgr_in = read_bgr_from_shm(req["in_shm"], w, h)
        desc, _ = MODEL_CACHE.get_or_load(model_path, "fp32")

        resized = cv2.resize(bgr_in, (512, 512), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # GFPGAN / RestoreFormer expect [-1, 1] normalized tensors
        tensor = torch.from_numpy(np.ascontiguousarray(((rgb - 0.5) / 0.5).transpose(2, 0, 1))).unsqueeze(0).to(DEVICE)

        with torch.inference_mode():
            out = desc(tensor)
        if isinstance(out, (tuple, list)):
            out = out[0]

        out_rgb = ((out.squeeze(0).float().clamp(-1.0, 1.0) * 0.5 + 0.5).cpu().numpy().transpose(1, 2, 0))
        out_bgr = cv2.cvtColor(np.clip(np.round(out_rgb * 255.0), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        if w != 512 or h != 512:
            out_bgr = cv2.resize(out_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)

        alpha = max(0.0, min(1.0, strength))
        blended = cv2.addWeighted(out_bgr, alpha, bgr_in, 1.0 - alpha, 0.0)
        write_bgr_to_shm(req["out_shm"], blended)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        send_json({"id": req_id, "ok": True, "out_width": w, "out_height": h, "elapsed_ms": round(elapsed_ms, 2)})
        return True

    if cmd == "detect_faces":
        t0 = time.perf_counter()
        w = int(req["width"])
        h = int(req["height"])
        detector_path = str(req["detector_path"])
        bgr_in = read_bgr_from_shm(req["in_shm"], w, h)
        faces = detect_faces_yunet(bgr_in, detector_path)
        boxes = []
        for f in faces:
            fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
            score = float(f[14])
            boxes.append({
                "x": max(0.0, fx / max(1, w)),
                "y": max(0.0, fy / max(1, h)),
                "w": min(1.0, fw / max(1, w)),
                "h": min(1.0, fh / max(1, h)),
                "score": round(score, 4),
            })
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        send_json({"id": req_id, "ok": True, "faces": boxes, "elapsed_ms": round(elapsed_ms, 2)})
        return True

    if cmd == "restore_faces_full":
        t0 = time.perf_counter()
        w = int(req["width"])
        h = int(req["height"])
        strength = max(0.0, min(1.0, float(req.get("strength", 0.65))))
        face_model_path = str(req["face_model_path"])
        detector_path = str(req["detector_path"])

        bgr_in = read_bgr_from_shm(req["in_shm"], w, h)
        faces = detect_faces_yunet(bgr_in, detector_path)
        if len(faces) == 0:
            write_bgr_to_shm(req["out_shm"], bgr_in)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            send_json({"id": req_id, "ok": True, "faces_restored": 0, "elapsed_ms": round(elapsed_ms, 2)})
            return True

        desc, _ = MODEL_CACHE.get_or_load(face_model_path, "fp32")
        result_float = bgr_in.astype(np.float32)
        soft_mask = make_soft_face_mask_512() * strength
        restored_count = 0

        for f in faces:
            # YuNet landmarks: [4,5]=right eye, [6,7]=left eye, [8,9]=nose, [10,11]=right mouth, [12,13]=left mouth
            src_pts = np.array([
                [f[4], f[5]],
                [f[6], f[7]],
                [f[8], f[9]],
                [f[10], f[11]],
                [f[12], f[13]],
            ], dtype=np.float32)

            affine_m, _ = cv2.estimateAffinePartial2D(src_pts, FFHQ_5PTS_512, method=cv2.LMEDS)
            if affine_m is None:
                continue

            aligned = cv2.warpAffine(bgr_in, affine_m, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            restored_512 = restore_single_aligned_face(desc, aligned)

            warped_face = cv2.warpAffine(restored_512, affine_m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
            warped_mask = cv2.warpAffine(soft_mask, affine_m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
            alpha_3c = np.clip(warped_mask, 0.0, 1.0)[:, :, None]

            result_float = warped_face.astype(np.float32) * alpha_3c + result_float * (1.0 - alpha_3c)
            restored_count += 1

        out_bgr = np.clip(np.round(result_float), 0, 255).astype(np.uint8)
        write_bgr_to_shm(req["out_shm"], out_bgr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        send_json({"id": req_id, "ok": True, "faces_restored": restored_count, "elapsed_ms": round(elapsed_ms, 2)})
        return True

    if cmd == "interpolate_rife":
        t0 = time.perf_counter()
        w = int(req["width"])
        h = int(req["height"])
        model_path = str(req["model_path"])
        precision = str(req.get("precision", "auto"))
        timesteps = [float(t) for t in req.get("timesteps", [0.5])]

        bgr0 = read_bgr_from_shm(req["in_shm_0"], w, h)
        bgr1 = read_bgr_from_shm(req["in_shm_1"], w, h)
        runner = get_or_load_rife(model_path, precision)
        outputs = runner.interpolate_pair(bgr0, bgr1, timesteps)

        if len(outputs) > 0:
            packed = b"".join(np.ascontiguousarray(frame, dtype=np.uint8).tobytes() for frame in outputs)
            write_bytes_to_shm(req["out_shm"], packed)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, alloc_mb = get_vram_stats_mb()
        send_json({
            "id": req_id,
            "ok": True,
            "count": len(outputs),
            "width": w,
            "height": h,
            "dtype": runner.dtype_name,
            "elapsed_ms": round(elapsed_ms, 2),
            "vram_allocated_mb": round(alloc_mb, 1),
        })
        return True

    if cmd == "diffusion_status":
        max_vram_gb = float(req.get("max_vram_gb", 10.0))
        caps = diffusion_vsr_module.get_capabilities(DEVICE, max_vram_gb=max_vram_gb)
        send_json({"id": req_id, "ok": True, **caps})
        return True

    if cmd == "plan_diffusion_tiles":
        w = int(req["width"])
        h = int(req["height"])
        max_vram_gb = float(req.get("max_vram_gb", 10.0))
        overlap = int(req.get("overlap", 64))
        plan = diffusion_vsr_module.plan_tiled_blockswap(w, h, vram_budget_gb=max_vram_gb, overlap=overlap)
        send_json({"id": req_id, "ok": True, **plan})
        return True

    send_json({"id": req_id, "ok": False, "error": f"Comando desconhecido: {cmd}"})
    return True


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = 0
        try:
            req = json.loads(line)
            req_id = req.get("id", 0)
            keep_running = handle_request(req)
            if not keep_running:
                break
        except Exception as exc:
            sys.stderr.write(traceback.format_exc() + "\n")
            sys.stderr.flush()
            send_json({"id": req_id, "ok": False, "error": str(exc)})


if __name__ == "__main__":
    main()
