"""Trainer two-stage degradation with centered integer-grid interpolation."""

import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn import functional as F

from unituner.data.degradation.config import DegradationConfig, Scale
from unituner.data.degradation.diffjpeg import diffjpeg
from unituner.data.degradation.resize import resize_centered, scaled_shape

type Pixels = NDArray[np.float32]

_RESIZE_MODES = ("area", "bilinear", "bicubic")
_KERNEL_SIZES = tuple(range(11, 42, 2))
_KERNEL_MAX = 41
_KERNEL_MID = 25


@dataclass(frozen=True)
class Stage:
    sigma: tuple[float, float]
    resize_probabilities: tuple[float, float, float]
    resize_range: tuple[float, float]
    gaussian_sigma: tuple[float, float]
    poisson_scale: tuple[float, float]
    jpeg_quality: tuple[float, float]


_FIRST = Stage((0.2, 3.0), (0.2, 0.7, 0.1), (0.3, 1.5), (1, 15), (0.05, 2), (60, 95))
_SECOND = Stage((0.2, 1.5), (0.3, 0.4, 0.3), (0.6, 1.2), (1, 12), (0.05, 1), (60, 100))


def _pad_kernel(kernel: Pixels, support: int = _KERNEL_MAX) -> Pixels:
    padding = (support - kernel.shape[0]) // 2
    return np.pad(kernel, ((padding, padding), (padding, padding))).astype(np.float32)


def sinc_kernel(size: int, cutoff: float) -> Pixels:
    """Return OMGSR's unit-sum circular low-pass kernel."""
    if size < 3 or size % 2 != 1 or not 0 < cutoff <= math.pi:
        raise ValueError("Sinc kernels require an odd size >=3 and cutoff in (0, pi]")
    axis = torch.arange(size, dtype=torch.float64) - size // 2
    radius = (axis[:, None].square() + axis[None, :].square()).sqrt()
    kernel = cutoff * torch.special.bessel_j1(cutoff * radius) / (2 * math.pi * radius.clamp_min(1e-12))
    kernel[size // 2, size // 2] = cutoff**2 / (4 * math.pi)
    return (kernel / kernel.sum()).float().numpy()


def _sinc_kernel(
    rng: np.random.Generator,
    *,
    stage: bool = False,
) -> Pixels:
    sizes, support, threshold = _KERNEL_SIZES, _KERNEL_MAX, _KERNEL_MID
    size = int(rng.choice(sizes))
    minimum = math.pi / (5 if stage and size >= threshold else 3)
    cutoff = float(rng.uniform(minimum, math.pi))
    return _pad_kernel(sinc_kernel(size, cutoff), support)


def _sample(bounds: tuple[float, float], rng: np.random.Generator) -> float:
    return float(rng.uniform(*bounds))


def _sample_scale(scale: Scale, rng: np.random.Generator) -> float:
    return _sample(scale, rng) if isinstance(scale, tuple) else scale


def mixed_blur_kernel(rng: np.random.Generator, settings: Stage) -> Pixels:
    """Sample and pad an OMGSR 1024 mixed blur kernel."""
    size = int(rng.choice(_KERNEL_SIZES))
    kind = int(rng.choice(6, p=(0.45, 0.25, 0.12, 0.03, 0.12, 0.03)))
    sigma_x = _sample(settings.sigma, rng)
    sigma_y = sigma_x if kind % 2 == 0 else _sample(settings.sigma, rng)
    angle = rng.uniform(-math.pi, math.pi)
    axis = np.arange(size, dtype=np.float64) - size // 2
    xx, yy = np.meshgrid(axis, axis)
    u = (xx * np.cos(angle) + yy * np.sin(angle)) / sigma_x
    v = (-xx * np.sin(angle) + yy * np.cos(angle)) / sigma_y
    radius_squared = u**2 + v**2
    if kind < 2:
        kernel = np.exp(-0.5 * radius_squared)
    elif kind < 4:
        beta = rng.uniform(0.5, 1) if rng.random() < 0.5 else rng.uniform(1, 4)
        kernel = np.exp(-0.5 * radius_squared**beta)
    else:
        beta = rng.uniform(1, 1) if rng.random() < 0.5 else rng.uniform(1, 2)
        kernel = 1 / (1 + radius_squared**beta)
    return _pad_kernel((kernel / kernel.sum()).astype(np.float32), _KERNEL_MAX)


def _filter(image: Pixels, kernel: Pixels) -> Pixels:
    """Apply OMGSR reflection-padded depthwise filtering, including tiny grids."""
    radius = kernel.shape[0] // 2
    if radius < min(image.shape[:2]):
        value = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None]
        value = F.pad(value, (radius, radius, radius, radius), mode="reflect")
    else:
        padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
        value = torch.from_numpy(np.ascontiguousarray(padded)).permute(2, 0, 1)[None]
    weight = torch.from_numpy(np.ascontiguousarray(kernel))[None, None].repeat(3, 1, 1, 1)
    return F.conv2d(value, weight, groups=3)[0].permute(1, 2, 0).contiguous().numpy()


def _resize(
    image: Pixels,
    height: int,
    width: int,
    rng: np.random.Generator,
    *,
    mode: str | None = None,
) -> Pixels:
    """Resample every recipe on the same centered integer pixel grid."""
    available = _RESIZE_MODES
    selected = str(rng.choice(available)) if mode is None else mode
    if selected not in available:
        raise ValueError(f"Unsupported resize mode: {selected}")
    return resize_centered(image, (max(1, height), max(1, width)), selected)


def _resize_scale(stage: Stage, rng: np.random.Generator) -> float:
    direction = int(rng.choice(3, p=stage.resize_probabilities))
    if direction == 0:
        return float(rng.uniform(1, stage.resize_range[1]))
    if direction == 1:
        return float(rng.uniform(stage.resize_range[0], 1))
    return 1.0


def add_noise(
    image: Pixels,
    settings: Stage,
    rng: np.random.Generator,
    *,
    trace: list[dict] | None = None,
) -> Pixels:
    """Apply one Gaussian or Poisson noise draw and clip."""
    gaussian = rng.random() < 0.5
    gray = rng.random() < 0.4
    if gaussian:
        parameter = _sample(settings.gaussian_sigma, rng)
        shape = (*image.shape[:2], 1 if gray else 3)
        noise = rng.normal(0, parameter / 255, shape)
        kind = "gaussian"
    else:
        signal = (
            (image[..., 0] * 0.2989 + image[..., 1] * 0.5870 + image[..., 2] * 0.1140)[..., None] if gray else image
        )
        signal = (signal * 255).round().clip(0, 255) / 255
        levels = 2 ** math.ceil(math.log2(max(1, np.unique(signal).size)))
        parameter = _sample(settings.poisson_scale, rng)
        noise = (rng.poisson(signal * levels) / levels - signal) * parameter
        kind = "poisson"
    if trace is not None:
        trace.append(
            {
                "op": "noise",
                "kind": kind,
                "parameter": parameter,
                "gray": gray,
                "noise_rms_255": float(np.sqrt(np.mean(noise**2)) * 255),
                "shape": list(image.shape[:2]),
            }
        )
    return (image + noise).clip(0, 1).astype(np.float32)


def _compress(image: Pixels, stage: Stage, rng: np.random.Generator, trace: list[dict] | None) -> Pixels:
    quality = min(_sample(stage.jpeg_quality, rng), float(np.nextafter(np.float32(100), np.float32(0))))
    if trace is not None:
        trace.append({"op": "compression", "codec": "diffjpeg", "quality": quality, "shape": list(image.shape[:2])})
    return diffjpeg(image.clip(0, 1), quality)


_USM_KERNEL = cv2.getGaussianKernel(51, 0)


def _sharpen_hq(image: Pixels) -> Pixels:
    """HYPIR USM on float RGB before synthesizing the training input."""

    def blur(value: Pixels) -> Pixels:
        return cv2.sepFilter2D(value, -1, _USM_KERNEL, _USM_KERNEL, borderType=cv2.BORDER_REFLECT_101)

    residual = image - blur(image)
    mask = blur((np.abs(residual) * 255 > 10).astype(np.float32))
    sharp = np.clip(image + 0.5 * residual, 0, 1)
    return mask * sharp + (1 - mask) * image


@torch.autocast("cpu", enabled=False)
def degrade_pair(
    high: torch.Tensor,
    settings: DegradationConfig,
    seed: int,
    *,
    trace: list[dict] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sharpen HQ once, use it as supervision and synthesize the aligned LQ from it."""
    if (
        high.device.type != "cpu"
        or high.dtype != torch.float32
        or high.ndim != 3
        or high.shape[0] != 3
        or min(high.shape[-2:]) < 32
        or not torch.isfinite(high).all()
        or high.min() < 0
        or high.max() > 1
    ):
        raise ValueError("Degradation requires CPU float32 CHW RGB [0,1], dimensions >=32")
    streams = [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(13)]
    image = _sharpen_hq(high.detach().permute(1, 2, 0).numpy())
    supervision = torch.from_numpy(image).permute(2, 0, 1).contiguous()
    height, width = image.shape[:2]
    scale = _sample_scale(settings.scale, streams[12])
    target = (max(1, int(height / scale)), max(1, int(width / scale)))

    def record(op: str, value: Pixels, **params) -> None:
        if trace is not None:
            trace.append({"op": op, "shape": list(value.shape[:2]), **params})

    record(
        "source",
        image,
        scale=scale,
        target=list(target),
        recipe="omgsr_1024",
        **({"scale_range": list(settings.scale)} if isinstance(settings.scale, tuple) else {}),
    )
    for index, stage in enumerate((_FIRST, _SECOND), 1):
        offset = (index - 1) * 4
        blur_rng, resize_rng, noise_rng, codec_rng = streams[offset : offset + 4]
        if index == 1 or blur_rng.random() < 0.5:
            is_sinc = blur_rng.random() < 0.1
            kernel = _sinc_kernel(blur_rng, stage=True) if is_sinc else mixed_blur_kernel(blur_rng, stage)
            if trace is not None:
                record("stage_sinc" if is_sinc else "blur", image, stage=index, kernel=kernel.tolist())
            image = _filter(image, kernel)
        factor = _resize_scale(stage, resize_rng)
        requested = scaled_shape((height, width), factor if index == 1 else factor / scale)
        image = _resize(image, *requested, resize_rng)
        record("resize", image, stage=index, factor=factor, requested_shape=list(requested))
        image = add_noise(image, stage, noise_rng, trace=trace)
        if index == 1:
            image = _compress(image, stage, codec_rng, trace)

    jpeg_last = streams[10].random() < 0.5
    if not jpeg_last:
        image = _compress(image, _SECOND, streams[7], trace)
    image = _resize(image, *target, streams[9])
    record("delivery_resize", image)
    if streams[8].random() < 0.8:
        kernel = _sinc_kernel(streams[8])
        if trace is not None:
            record("final_sinc", image, kernel=kernel.tolist())
        image = _filter(image, kernel)
    if jpeg_last:
        image = _compress(image, _SECOND, streams[7], trace)
    record("native_lq", image)
    mode = str(streams[11].choice(_RESIZE_MODES))
    image = _resize(image, height, width, streams[11], mode=mode)
    record("alignment", image, mode=mode)
    value = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
    value = (value * 255).round().clamp(0, 255) / 255
    record("quantize", value.permute(1, 2, 0).numpy())
    return value.clamp(0, 1).contiguous(), supervision


def degrade_image(
    high: torch.Tensor,
    settings: DegradationConfig,
    seed: int,
    *,
    trace: list[dict] | None = None,
) -> torch.Tensor:
    """Return only the aligned degraded input."""
    return degrade_pair(high, settings, seed, trace=trace)[0]
