"""
DanzudoEnhancer — RIFE v4.25 / v4.26 PyTorch CUDA Frame Interpolation Module
Compatible with Practical-RIFE / HolyWu vs-rife IFNet_HDv3_v4_25 / flownet_v4.26.pkl & safetensors checkpoints.
Supports arbitrary fractional timesteps t in (0, 1) (e.g. 24->60 FPS, 30->120 FPS) and automatic 4K UHD scaling.
"""

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def warp(
    tenInput: torch.Tensor,
    tenFlow: torch.Tensor,
    tenFlow_div: torch.Tensor,
    backwarp_tenGrid: torch.Tensor,
) -> torch.Tensor:
    dtype = tenInput.dtype
    tenInput_f = tenInput.to(torch.float32)
    tenFlow_f = tenFlow.to(torch.float32)

    norm_flow = torch.cat(
        [tenFlow_f[:, 0:1] / tenFlow_div[0], tenFlow_f[:, 1:2] / tenFlow_div[1]],
        dim=1,
    )
    g = (backwarp_tenGrid + norm_flow).permute(0, 2, 3, 1)
    return F.grid_sample(
        input=tenInput_f,
        grid=g,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    ).to(dtype)


def conv(in_planes: int, out_planes: int, kernel_size: int = 3, stride: int = 1, padding: int = 1, dilation: int = 1):
    return nn.Sequential(
        nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        ),
        nn.LeakyReLU(0.2, True),
    )


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor, feat: bool = False):
        x = x.clamp(0.0, 1.0)
        x0 = self.cnn0(x)
        x = self.relu(x0)
        x1 = self.cnn1(x)
        x = self.relu(x1)
        x2 = self.cnn2(x)
        x = self.relu(x2)
        x3 = self.cnn3(x)
        if feat:
            return [x0, x1, x2, x3]
        return x3


class ResConv(nn.Module):
    def __init__(self, c: int, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, in_planes: int, c: int = 64):
        super().__init__()
        self.conv0 = nn.Sequential(
            conv(in_planes, c // 2, 3, 2, 1),
            conv(c // 2, c, 3, 2, 1),
        )
        self.convblock = nn.Sequential(
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
        )
        self.lastconv = nn.Sequential(
            nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor, flow: Optional[torch.Tensor] = None, scale: float = 1.0):
        x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) / scale
            x = torch.cat((x, flow), 1)
        feat = self.conv0(x)
        feat = self.convblock(feat)
        tmp = self.lastconv(feat)
        tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
        flow_out = tmp[:, :4] * scale
        mask = tmp[:, 4:5]
        feat_out = tmp[:, 5:]
        return flow_out, mask, feat_out


class IFNet(nn.Module):
    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.block0 = IFBlock(7 + 8, c=192)
        self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
        self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
        self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
        self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
        self.encode = Head()
        self.scale_list = [16.0 / scale, 8.0 / scale, 4.0 / scale, 2.0 / scale, 1.0 / scale]

    def set_scale(self, scale: float) -> None:
        self.scale_list = [16.0 / scale, 8.0 / scale, 4.0 / scale, 2.0 / scale, 1.0 / scale]

    def forward(
        self,
        img0: torch.Tensor,
        img1: torch.Tensor,
        timestep: torch.Tensor,
        tenFlow_div: torch.Tensor,
        backwarp_tenGrid: torch.Tensor,
        f0: torch.Tensor,
        f1: torch.Tensor,
    ) -> torch.Tensor:
        img0 = img0.clamp(0.0, 1.0)
        img1 = img1.clamp(0.0, 1.0)
        warped_img0 = img0
        warped_img1 = img1
        flow = None
        mask = None
        feat = None
        blocks = (self.block0, self.block1, self.block2, self.block3, self.block4)

        for i in range(5):
            if flow is None:
                flow, mask, feat = blocks[i](
                    torch.cat((img0, img1, f0, f1, timestep), 1),
                    None,
                    scale=self.scale_list[i],
                )
            else:
                wf0 = warp(f0, flow[:, :2], tenFlow_div, backwarp_tenGrid)
                wf1 = warp(f1, flow[:, 2:4], tenFlow_div, backwarp_tenGrid)
                fd, m0, feat = blocks[i](
                    torch.cat((warped_img0, warped_img1, wf0, wf1, timestep, mask, feat), 1),
                    flow,
                    scale=self.scale_list[i],
                )
                mask = m0
                flow = flow + fd

            warped_img0 = warp(img0, flow[:, :2], tenFlow_div, backwarp_tenGrid)
            warped_img1 = warp(img1, flow[:, 2:4], tenFlow_div, backwarp_tenGrid)

        mask_sig = torch.sigmoid(mask)
        return warped_img0 * mask_sig + warped_img1 * (1.0 - mask_sig)


def _load_rife_state_dict(model_path: str) -> dict:
    ext = os.path.splitext(model_path)[1].lower()
    if ext == ".safetensors":
        from safetensors.torch import load_file
        raw = load_file(model_path, device="cpu")
    else:
        try:
            raw = torch.load(model_path, map_location="cpu", weights_only=True)
        except Exception:
            raw = torch.load(model_path, map_location="cpu", weights_only=False)

    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        raw = raw["state_dict"]

    cleaned = {}
    for k, v in raw.items():
        new_k = k[7:] if k.startswith("module.") else k
        cleaned[new_k] = v
    return cleaned


class RifeV4Runner:
    def __init__(
        self,
        model_path: Optional[str],
        device: torch.device,
        precision: str = "auto",
        bf16_supported: bool = False,
    ):
        self.device = device
        self.precision = (precision or "auto").lower()
        self.dtype = self._choose_dtype(device, self.precision, bf16_supported)
        self.model = IFNet(scale=1.0)

        if model_path:
            state = _load_rife_state_dict(model_path)
            self.model.load_state_dict(state, strict=False)

        self.model.eval()
        self.model.to(device=self.device, dtype=self.dtype)
        self._grid_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def dtype_name(self) -> str:
        return str(self.dtype).replace("torch.", "")

    @staticmethod
    def _choose_dtype(device: torch.device, precision: str, bf16_supported: bool) -> torch.dtype:
        if device.type != "cuda" or precision == "fp32":
            return torch.float32
        if precision == "bf16":
            return torch.bfloat16 if bf16_supported else torch.float32
        if precision == "fp16":
            return torch.float16
        # Auto: prefer BF16 on Blackwell/Ada, else FP16
        return torch.bfloat16 if bf16_supported else torch.float16

    def _get_grid(self, ph: int, pw: int) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (ph, pw)
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached

        tenFlow_div = torch.tensor(
            [(pw - 1.0) / 2.0, (ph - 1.0) / 2.0],
            device=self.device,
            dtype=torch.float32,
        )
        tenHorizontal = (
            torch.linspace(-1.0, 1.0, pw, device=self.device, dtype=torch.float32)
            .view(1, 1, 1, pw)
            .expand(1, -1, ph, -1)
        )
        tenVertical = (
            torch.linspace(-1.0, 1.0, ph, device=self.device, dtype=torch.float32)
            .view(1, 1, ph, 1)
            .expand(1, -1, -1, pw)
        )
        backwarp_tenGrid = torch.cat([tenHorizontal, tenVertical], 1)

        if len(self._grid_cache) > 8:
            self._grid_cache.clear()
        self._grid_cache[key] = (tenFlow_div, backwarp_tenGrid)
        return tenFlow_div, backwarp_tenGrid

    def _force_fp32(self) -> None:
        self.dtype = torch.float32
        self.model.to(device=self.device, dtype=torch.float32)

    def _bgr_to_tensor(self, bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0)
        return t.to(device=self.device, dtype=self.dtype, non_blocking=True)

    def interpolate_pair(
        self,
        bgr0: np.ndarray,
        bgr1: np.ndarray,
        timesteps: List[float],
    ) -> List[np.ndarray]:
        if not timesteps:
            return []

        h, w = bgr0.shape[:2]
        scale = 0.5 if max(h, w) >= 2160 else 1.0
        self.model.set_scale(scale)

        pad_unit = 128 if scale == 0.5 else 64
        ph = ((h - 1) // pad_unit + 1) * pad_unit
        pw = ((w - 1) // pad_unit + 1) * pad_unit
        pad_r = pw - w
        pad_b = ph - h

        tenFlow_div, backwarp_tenGrid = self._get_grid(ph, pw)

        def _run_once() -> List[np.ndarray]:
            img0 = self._bgr_to_tensor(bgr0)
            img1 = self._bgr_to_tensor(bgr1)
            if pad_r > 0 or pad_b > 0:
                img0 = F.pad(img0, (0, pad_r, 0, pad_b), mode="replicate")
                img1 = F.pad(img1, (0, pad_r, 0, pad_b), mode="replicate")

            results: List[np.ndarray] = []
            with torch.inference_mode():
                f0 = self.model.encode(img0[:, :3])
                f1 = self.model.encode(img1[:, :3])

                for t_val in timesteps:
                    t_clamped = max(0.0, min(1.0, float(t_val)))
                    ts = torch.full((1, 1, ph, pw), t_clamped, device=self.device, dtype=self.dtype)
                    out = self.model(img0, img1, ts, tenFlow_div, backwarp_tenGrid, f0, f1)
                    out_crop = out[:, :, :h, :w].squeeze(0).float().clamp(0.0, 1.0).cpu().numpy()
                    out_rgb_u8 = np.clip(np.round(out_crop.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
                    results.append(np.ascontiguousarray(cv2.cvtColor(out_rgb_u8, cv2.COLOR_RGB2BGR)))
            return results

        try:
            return _run_once()
        except RuntimeError:
            if self.dtype != torch.float32:
                self._force_fp32()
                return _run_once()
            raise
