"""Trainer two-stage degradation with centered integer-grid interpolation."""

import math

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn import functional as F

from unituner.data.degradation import color as image_ops
from unituner.data.degradation.config import (
    BlurConfig,
    CompressionConfig,
    DegradationConfig,
    ExtremeDegradationConfig,
    NoiseConfig,
    Scale,
    SecondBlurConfig,
    SecondCompressionConfig,
    SecondNoiseConfig,
    SecondStageConfig,
    StageConfig,
)
from unituner.data.degradation.diffjpeg import diffjpeg
from unituner.data.degradation.resize import resize_centered, scaled_shape

type Pixels = NDArray[np.float32]
type KernelProfile = tuple[tuple[int, ...], int, int]

_RESIZE_MODES = ("area", "bilinear", "bicubic", "nearest")
_KERNEL_SIZES = tuple(range(11, 42, 2))
_KERNEL_MAX = 41
_KERNEL_MID = 25


_REAL_ESRGAN_RESIZE_MODES = ("area", "bilinear", "bicubic")
_LEGACY_ALIGNMENT_MODES = ("bilinear", "bicubic")
_JPEG_DECODE_RGB = getattr(cv2, "IMREAD_COLOR_RGB", None)
_JPEG_BYTE_TO_FLOAT = np.arange(256, dtype=np.float32) / 255


def _upstream_stages() -> tuple[StageConfig, SecondStageConfig]:
    """Keep the published OMGSR rotation independent of Trainer defaults."""
    probabilities = (0.45, 0.25, 0.12, 0.03, 0.12, 0.03)
    first = StageConfig(
        blur=BlurConfig(sigma=(0.2, 3.0), probabilities=probabilities),
        sinc_probability=0.1,
        resize_probabilities=(0.2, 0.7, 0.1),
        resize_range=(0.3, 1.5),
        random_order_probability=0.0,
        noise=NoiseConfig(
            gaussian_probability=0.5,
            iso_probability=0.0,
            gaussian_sigma=(1.0, 15.0),
            poisson_scale=(0.05, 2.0),
            gray_probability=0.4,
        ),
        compression=CompressionConfig(codec_probabilities=(1.0, 0.0), jpeg_quality=(60.0, 95.0)),
    )
    second = SecondStageConfig(
        blur=SecondBlurConfig(sigma=(0.2, 1.5), probabilities=probabilities),
        blur_probability=0.5,
        sinc_probability=0.1,
        resize_probabilities=(0.3, 0.4, 0.3),
        resize_range=(0.6, 1.2),
        random_order_probability=0.0,
        noise=SecondNoiseConfig(
            gaussian_probability=0.5, iso_probability=0.0, gaussian_sigma=(1.0, 12.0), gray_probability=0.4
        ),
        compression=SecondCompressionConfig(codec_probabilities=(1.0, 0.0), jpeg_quality=(60.0, 100.0)),
    )
    return first, second


def _kernel_profile(resolution: int = 1024) -> KernelProfile:
    """Use Trainer's small kernels for 512px crops and large kernels otherwise."""
    if resolution == 512:
        return tuple(range(7, 22, 2)), 21, 13
    return _KERNEL_SIZES, _KERNEL_MAX, _KERNEL_MID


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
    profile: KernelProfile | None = None,
    grid_ratio: float = 1.0,
) -> Pixels:
    sizes, support, threshold = _kernel_profile() if profile is None else profile
    size = int(rng.choice(sizes))
    minimum = math.pi / (5 if stage and size >= threshold else 3)
    cutoff = float(rng.uniform(minimum, math.pi))
    if grid_ratio != 1.0:
        # Keep the footprint and cutoff in aligned-image units when the LQ grid changes.
        radius = max(1, round((size // 2) / grid_ratio))
        return sinc_kernel(2 * radius + 1, min(cutoff * grid_ratio, math.pi))
    return _pad_kernel(sinc_kernel(size, cutoff), support)


def _sample(bounds: tuple[float, float], rng: np.random.Generator) -> float:
    return float(rng.uniform(*bounds))


def _sample_scale(scale: Scale, rng: np.random.Generator) -> float:
    return _sample(scale, rng) if isinstance(scale, tuple) else scale


def mixed_blur_kernel(
    rng: np.random.Generator, settings: BlurConfig, *, profile: KernelProfile | None = None
) -> Pixels:
    """Sample and pad an OMGSR-F mixed blur kernel."""
    sizes, support, _ = _kernel_profile() if profile is None else profile
    size = int(rng.choice(sizes))
    kind = int(rng.choice(6, p=settings.probabilities))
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
        beta = (
            rng.uniform(settings.generalized_beta[0], 1)
            if rng.random() < 0.5
            else rng.uniform(1, settings.generalized_beta[1])
        )
        kernel = np.exp(-0.5 * radius_squared**beta)
    else:
        beta = (
            rng.uniform(settings.plateau_beta[0], 1) if rng.random() < 0.5 else rng.uniform(1, settings.plateau_beta[1])
        )
        kernel = 1 / (1 + radius_squared**beta)
    return _pad_kernel((kernel / kernel.sum()).astype(np.float32), support)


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
    second_stage: bool = False,
    upstream: bool = False,
) -> Pixels:
    """Resample every recipe on the same centered integer pixel grid."""
    available = _REAL_ESRGAN_RESIZE_MODES if upstream else _RESIZE_MODES
    selected = str(rng.choice(available)) if mode is None else mode
    if selected not in available:
        raise ValueError(f"Unsupported resize mode: {selected}")
    return resize_centered(image, (max(1, height), max(1, width)), selected)


def _resize_scale(stage: StageConfig, rng: np.random.Generator, scale: float = 16.0) -> float:
    direction = int(rng.choice(3, p=stage.resize_probabilities))
    if direction == 0:
        return float(rng.uniform(1, stage.resize_range[1]))
    if direction == 1:
        return float(rng.uniform(min(1.0, max(stage.resize_range[0], 1 / scale)), 1))
    return 1.0


def add_noise(
    image: Pixels,
    settings: NoiseConfig,
    rng: np.random.Generator,
    *,
    trace: list[dict] | None = None,
) -> Pixels:
    """Apply one Gaussian, Poisson or camera-ISO noise draw and clip."""
    poisson_probability = 1 - settings.gaussian_probability - settings.iso_probability
    kind_index = int(rng.choice(3, p=(settings.gaussian_probability, poisson_probability, settings.iso_probability)))
    gray = rng.random() < settings.gray_probability
    if kind_index == 0:
        parameter = _sample(settings.gaussian_sigma, rng)
        shape = (*image.shape[:2], 1 if gray else 3)
        noise = rng.normal(0, parameter / 255, shape)
        kind = "gaussian"
    elif kind_index == 1:
        signal = (
            (image[..., 0] * 0.2989 + image[..., 1] * 0.5870 + image[..., 2] * 0.1140)[..., None] if gray else image
        )
        signal = (signal * 255).round().clip(0, 255) / 255
        levels = 2 ** math.ceil(math.log2(max(1, np.unique(signal).size)))
        parameter = _sample(settings.poisson_scale, rng)
        noise = (rng.poisson(signal * levels) / levels - signal) * parameter
        kind = "poisson"
    else:
        shot = _sample(settings.iso_shot_noise, rng)
        read = _sample(settings.iso_read_noise, rng)
        gains = np.array(
            [_sample(settings.iso_color_gain, rng), 1.0, _sample(settings.iso_color_gain, rng)],
            dtype=np.float32,
        )
        strength = settings.iso_strong_scale if rng.random() < settings.iso_strong_probability else 1.0
        variance = image.clip(0, 1) * gains * shot + read
        standard = rng.standard_normal(image.shape, dtype=np.float32)
        noise = standard * np.sqrt(variance.clip(1e-10), dtype=np.float32)
        noise *= strength
        if gray:
            noise = np.repeat(noise.mean(2, keepdims=True), 3, axis=2)
        parameter = {"shot": shot, "read": read, "gains": gains.tolist(), "strength": strength}
        kind = "iso"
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


def _compress(
    image: Pixels,
    settings: CompressionConfig,
    rng: np.random.Generator,
    trace: list[dict] | None,
    *,
    upstream: bool = False,
) -> Pixels:
    if upstream:
        rng.random()
        quality = _sample(settings.jpeg_quality, rng)
        if np.float32(quality) >= 100:
            quality = float(np.nextafter(np.float32(100), np.float32(0)))
        result = diffjpeg(image.clip(0, 1).astype(np.float32), quality)
        if trace is not None:
            trace.append({"op": "compression", "codec": "diffjpeg", "quality": quality, "shape": list(image.shape[:2])})
        return result
    codec = str(rng.choice(("jpeg", "webp"), p=settings.codec_probabilities))
    bounds, extension, flag = {
        "jpeg": (settings.jpeg_quality, ".jpg", cv2.IMWRITE_JPEG_QUALITY),
        "webp": (settings.webp_quality, ".webp", cv2.IMWRITE_WEBP_QUALITY),
    }[codec]
    quality = _sample(bounds, rng)
    rgb = np.rint(image.clip(0, 1) * 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(extension, bgr, [flag, round(quality)])
    if not success:
        raise RuntimeError(f"OpenCV failed to encode {codec} degradation")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError(f"OpenCV failed to decode {codec} degradation")
    result = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    if trace is not None:
        trace.append(
            {
                "op": "compression",
                "codec": codec,
                "quality": quality,
                "shape": list(image.shape[:2]),
            }
        )
    return result


def _jpeg(image: Pixels, quality: int) -> Pixels:
    """Round-trip RGB through an actual JPEG bitstream."""
    scaled = np.multiply(image, 255, order="C")
    np.rint(scaled, out=scaled)
    rgb = scaled.astype(np.uint8)
    del scaled
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        raise RuntimeError("OpenCV failed to encode JPEG degradation")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR if _JPEG_DECODE_RGB is None else _JPEG_DECODE_RGB)
    if decoded is None:
        raise RuntimeError("OpenCV failed to decode JPEG degradation")
    if _JPEG_DECODE_RGB is None:
        decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    return cv2.LUT(decoded, _JPEG_BYTE_TO_FLOAT)


def _degrade_extreme(
    image: Pixels, settings: ExtremeDegradationConfig, scale: int, seed: int, trace: list[dict] | None
) -> Pixels:
    """Shuffle corruptions before the final downsample to the native LQ grid."""
    shape = image.shape[:2]
    intermediate = tuple(max(1, size // settings.intermediate_scale) for size in shape)
    native = tuple(max(1, size // scale) for size in shape)
    order_rng, blur_rng, noise_rng, jpeg_rng = [
        np.random.default_rng(child) for child in np.random.SeedSequence([seed, 0x4558]).spawn(4)
    ]
    operations = ["blur", "intermediate_resize", "noise", "compression"]
    if order_rng.random() < settings.shuffle_probability:
        order_rng.shuffle(operations)
    operations.append("delivery_resize")

    def record(op: str, **parameters) -> None:
        if trace is not None:
            trace.append({"op": op, "shape": list(image.shape[:2]), **parameters})

    record("source", recipe="extreme_bsrgan", scale=scale, target=list(native))
    for operation in operations:
        if operation in ("intermediate_resize", "delivery_resize"):
            grid = intermediate if operation == "intermediate_resize" else native
            image = resize_centered(image, grid, settings.resize_mode).clip(0, 1)
            record(operation, mode=settings.resize_mode)
        elif operation == "blur":
            sigma = _sample(settings.blur_sigma, blur_rng)
            side = 2 * math.ceil(3 * sigma) + 1
            axis = cv2.getGaussianKernel(side, sigma)
            image = _filter(image, (axis @ axis.T).astype(np.float32)).clip(0, 1)
            record(operation, sigma=sigma)
        elif operation == "noise":
            sigma = _sample(settings.gaussian_sigma, noise_rng)
            correlation = _sample(settings.rgb_correlation, noise_rng)
            common = noise_rng.standard_normal((*image.shape[:2], 1), dtype=np.float32)
            independent = noise_rng.standard_normal(image.shape, dtype=np.float32)
            noise = math.sqrt(correlation) * common + math.sqrt(1 - correlation) * independent
            image = (image + noise * (sigma / 255)).clip(0, 1)
            record(operation, kind="correlated_gaussian", sigma=sigma, correlation=correlation)
        else:
            quality = round(_sample(settings.jpeg_quality, jpeg_rng))
            image = _jpeg(image, quality)
            record(operation, codec="jpeg", quality=quality)
    record("native_lq")
    image = resize_centered(image, shape, "bicubic").clip(0, 1)
    record("alignment", mode="bicubic")
    return image


def _linear_camera_noise(image: Pixels, rng: np.random.Generator) -> Pixels:
    """Apply shot and read noise in a linear sensor approximation."""
    shadow = image <= 0.04045
    sensor = image + 0.055
    sensor /= 1.055
    np.power(sensor, 2.4, out=sensor, where=~shadow)
    np.divide(image, 12.92, out=sensor, where=shadow)
    gain = np.array([rng.uniform(1, 1.8), 1.0, rng.uniform(1, 1.8)], dtype=np.float32)
    sensor /= gain
    shot = float(rng.uniform(0.0005, 0.006))
    read = float(rng.uniform(0.00001, 0.0002))
    deviation = sensor * shot
    deviation += read
    np.sqrt(deviation, out=deviation)
    noise = rng.standard_normal(image.shape, dtype=np.float32)
    noise *= deviation
    sensor += noise
    sensor *= gain
    sensor.clip(0, 1, out=sensor)

    shadow = sensor <= 0.0031308
    np.power(sensor, 1 / 2.4, out=sensor, where=~shadow)
    np.multiply(1.055, sensor, out=sensor, where=~shadow)
    np.subtract(sensor, 0.055, out=sensor, where=~shadow)
    np.multiply(12.92, sensor, out=sensor, where=shadow)
    return sensor


def degrade_bsrgan_plus_native(
    image: Pixels, settings: ExtremeDegradationConfig, scale: int, seed: int, trace: list[dict] | None
) -> Pixels:
    """Run the Plus recipe with final JPEG before the native LQ resize."""
    plus = settings.plus
    assert plus is not None
    gaussian_sigma = settings.gaussian_sigma if "gaussian_sigma" in settings.model_fields_set else (2.0, 25.0)
    jpeg_quality = settings.jpeg_quality if "jpeg_quality" in settings.model_fields_set else (50.0, 90.0)
    blur_sigma = settings.blur_sigma if "blur_sigma" in settings.model_fields_set else (0.2, 2.0 + 0.2 * scale)
    shape = image.shape[:2]
    native = tuple(max(1, size // scale) for size in shape)
    minimum_grid = tuple(min(size, math.ceil(target * 1.25)) for size, target in zip(shape, native, strict=True))
    streams = [np.random.default_rng(child) for child in np.random.SeedSequence([seed, 0x504C]).spawn(15)]
    order_rng, delivery_rng, *operation_rngs = streams
    noise_kinds = ("gaussian", "poisson", "speckle", "isp")
    stage1 = [(1, op) for op in ("blur", "resize", *noise_kinds, "jpeg")]
    stage2 = [(2, op) for op in ("blur", "resize", *noise_kinds)]
    global_shuffle = order_rng.random() < plus.global_shuffle_probability
    if global_shuffle:
        operations = stage1 + stage2
        order_rng.shuffle(operations)
    else:
        operations = stage1[:2] + [stage1[2 + i] for i in order_rng.permutation(4)] + stage1[6:] + stage2[:2]
        operations += [stage2[2 + i] for i in order_rng.permutation(4)]
    rngs = dict(zip(stage1 + stage2, operation_rngs, strict=True))

    def record(op: str, **parameters) -> None:
        if trace is not None:
            trace.append({"op": op, "shape": list(image.shape[:2]), **parameters})

    record(
        "source",
        recipe="bsrgan_plus",
        scale=scale,
        target=list(native),
        shuffle="global" if global_shuffle else "local",
    )
    optional = {"poisson": plus.poisson_probability, "speckle": plus.speckle_probability, "isp": plus.isp_probability}
    for stage, op in operations:
        rng = rngs[stage, op]
        if op in optional and rng.random() >= optional[op]:
            continue
        if op == "blur":
            # Bound each blur in units of the final LQ pixel grid.
            pixels_per_native = min(size / target for size, target in zip(image.shape[:2], native, strict=True))
            sigma = min(_sample(blur_sigma, rng), 0.55 * pixels_per_native)
            axis = cv2.getGaussianKernel(2 * math.ceil(3 * sigma) + 1, sigma)
            image = cv2.sepFilter2D(image, -1, axis, axis, borderType=cv2.BORDER_REFLECT_101)
            image.clip(0, 1, out=image)
            record(op, stage=stage, sigma=sigma)
        elif op == "resize":
            # Each slot owns its random stream, independent of its place in the shuffled chain.
            draw = rng.random()
            if draw < 0.7:
                lower = 0.5 / scale
                factor = lower + (1.0 - lower) * (draw / 0.7)
            elif draw < 0.9:
                factor = 1.0 + (draw - 0.7) / 0.2
            else:
                factor = 1.0
            source_grid = image.shape[:2]
            grid = tuple(
                max(size, minimum)
                for size, minimum in zip(scaled_shape(source_grid, factor), minimum_grid, strict=True)
            )
            mode = str(rng.choice(_REAL_ESRGAN_RESIZE_MODES))
            image = resize_centered(image, grid, mode).clip(0, 1)
            record(op, stage=stage, mode=mode, factor=factor, source_shape=list(source_grid))
        elif op == "jpeg":
            quality = round(_sample(jpeg_quality, rng))
            image = _jpeg(image, quality)
            record("compression", stage=stage, codec="jpeg", quality=quality)
        else:
            if op == "gaussian":
                level = _sample(gaussian_sigma, rng)
                sigma = level / 255
                rho = _sample(settings.rgb_correlation, rng)
                common = rng.standard_normal((*image.shape[:2], 1), dtype=np.float32)
                independent = rng.standard_normal(image.shape, dtype=np.float32)
                common *= math.sqrt(rho)
                independent *= math.sqrt(1 - rho)
                np.add(common, independent, out=independent)
                independent *= sigma
                np.add(image, independent, out=independent)
                independent.clip(0, 1, out=independent)
                image = independent
                record("noise", stage=stage, kind=op, sigma=level)
                continue
            if op == "poisson":
                levels = float(rng.uniform(128, 1024))
                image = rng.poisson(image * levels).astype(np.float32)
                image /= levels
                image.clip(0, 1, out=image)
            elif op == "speckle":
                sigma = float(rng.uniform(0.01, 0.06))
                gain = rng.standard_normal(image.shape, dtype=np.float32)
                gain *= sigma
                gain += 1
                np.multiply(image, gain, out=gain)
                gain.clip(0, 1, out=gain)
                image = gain
            else:
                image = _linear_camera_noise(image, rng)
            record("noise", stage=stage, kind=op)
    delivery_mode = str(delivery_rng.choice(_REAL_ESRGAN_RESIZE_MODES))
    quality = round(_sample(jpeg_quality, delivery_rng))
    image = _jpeg(image, quality)
    record("compression", codec="jpeg", quality=quality, final=True)
    image = resize_centered(image, native, delivery_mode).clip(0, 1)
    record("delivery_resize", mode=delivery_mode)
    record("native_lq")
    return image


def select_bsrgan_plus_alignment_mode(seed: int) -> str:
    """Sample the final centered upsampling mode independently of native degradation."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x414C]))
    return str(rng.choice(_LEGACY_ALIGNMENT_MODES))


def select_extreme_scale(settings: ExtremeDegradationConfig, seed: int) -> int | None:
    """Select the native delivery scale using the recipe's dedicated random stream."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x4550]))
    return settings.scale if rng.random() < settings.probability else settings.secondary_scale


@torch.autocast("cpu", enabled=False)
def degrade_pair(
    high: torch.Tensor,
    settings: DegradationConfig,
    seed: int,
    *,
    trace: list[dict] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Trainer-degraded aligned LQ and the unchanged HQ supervision target."""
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
    extreme = settings.extreme
    if extreme is not None:
        extreme_scale = select_extreme_scale(extreme, seed)
        if extreme_scale is not None:
            image = high.detach().permute(1, 2, 0).numpy()
            if extreme.plus is None:
                low = _degrade_extreme(image, extreme, extreme_scale, seed, trace)
            else:
                low = degrade_bsrgan_plus_native(image, extreme, extreme_scale, seed, trace)
                mode = select_bsrgan_plus_alignment_mode(seed)
                low = resize_centered(low, image.shape[:2], mode).clip(0, 1)
                if trace is not None:
                    trace.append({"op": "alignment", "shape": list(low.shape[:2]), "mode": mode})
            low = (low * 255).round() / 255
            return torch.from_numpy(low).permute(2, 0, 1).contiguous(), high.clone()
    rng = np.random.default_rng(seed)
    streams = [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(16)]
    image = high.detach().permute(1, 2, 0).numpy().copy()
    height, width = image.shape[:2]
    upstream = settings.upstream_rotation
    first, second = _upstream_stages() if upstream else (settings.first, settings.second)
    upstream_scale = 4.0 if (height, width) == (512, 512) else 8.0
    scale = upstream_scale if upstream else _sample_scale(settings.scale, streams[12])
    target = (max(1, int(height / scale)), max(1, int(width / scale)))
    profile = _kernel_profile(512 if (height, width) == (512, 512) else 1024)

    def record(op: str, value: Pixels, **params) -> None:
        if trace is not None:
            trace.append({"op": op, "shape": list(value.shape[:2]), **params})

    if upstream:
        record("source", image, scale=scale, target=list(target), recipe="adabridge_dnf_omgsr")
    elif isinstance(settings.scale, tuple):
        record("source", image, scale=scale, scale_range=list(settings.scale), target=list(target))
    else:
        record("source", image, scale=scale, target=list(target))

    noise_after_alignment = False
    for index, stage in enumerate((first, second), 1):
        offset = (index - 1) * 4
        blur_rng, resize_rng, noise_rng, codec_rng = streams[offset : offset + 4]
        order_rng = streams[12 + index]
        factor = _resize_scale(stage, resize_rng, scale)
        base = (height, width) if index == 1 else (height / scale, width / scale)
        requested = (
            scaled_shape((height, width) if index == 1 else target, factor)
            if upstream
            else (max(1, int(base[0] * factor)), max(1, int(base[1] * factor)))
        )
        operations = ["resize", "noise"]
        if not upstream or index == 1:
            operations.append("compression")
        if index == 1 or blur_rng.random() < second.blur_probability:
            operations.insert(0, "blur")
        shuffle = order_rng.random() < stage.random_order_probability
        if shuffle:
            order_rng.shuffle(operations)
        if not upstream and index == 2:
            # Some LQ inputs pick up noise after resizing to the training resolution.
            noise_after_alignment = shuffle and streams[15].random() < 0.5
            if noise_after_alignment:
                operations.remove("noise")
            operations.remove("compression")
            operations.append("compression")
        for operation in operations:
            if operation == "blur":
                is_sinc = blur_rng.random() < stage.sinc_probability
                kernel = (
                    _sinc_kernel(blur_rng, stage=True, profile=profile)
                    if is_sinc
                    else mixed_blur_kernel(blur_rng, stage.blur, profile=profile)
                )
                record("stage_sinc" if is_sinc else "blur", image, stage=index, kernel=kernel.tolist())
                image = _filter(image, kernel)
            elif operation == "resize":
                image = _resize(image, *requested, resize_rng, upstream=upstream)
                record("resize", image, stage=index, factor=factor, requested_shape=list(requested))
            else:
                start = len(trace) if trace is not None else 0
                image = (
                    add_noise(image, stage.noise, noise_rng, trace=trace)
                    if operation == "noise"
                    else _compress(image, stage.compression, codec_rng, trace, upstream=upstream)
                )
                if trace is not None:
                    trace[start]["stage"] = index

    sinc_rng = streams[8]
    final_sinc_probability = 0.8 if upstream else settings.final_sinc_probability
    grid_ratio = scale / upstream_scale if settings.omgsr_final_sinc else 1.0
    final_kernel = (
        _sinc_kernel(sinc_rng, profile=profile, grid_ratio=grid_ratio)
        if sinc_rng.random() < final_sinc_probability
        else None
    )

    def delivery(value: Pixels) -> Pixels:
        value = _resize(value, *target, streams[9], upstream=upstream)
        record("delivery_resize", value)
        if final_kernel is not None:
            record("final_sinc", value, kernel=final_kernel.tolist())
            if grid_ratio == 1.0:
                value = _filter(value, final_kernel)
            else:
                value = cv2.filter2D(value, -1, final_kernel, borderType=cv2.BORDER_REFLECT_101)
        return value

    if upstream:
        if streams[10].random() < 0.5:
            image = delivery(image)
            image = _compress(image, second.compression, streams[7], trace, upstream=True)
        else:
            image = _compress(image, second.compression, streams[7], trace, upstream=True)
            image = delivery(image)
    else:
        image = delivery(image)
    record("native_lq", image)

    value = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
    if not upstream and rng.random() < settings.gray_probability:
        value = image_ops.rgb_to_grayscale(value, num_output_channels=3)
    if not upstream and rng.random() < settings.color_jitter_probability:
        for operation in rng.permutation(4):
            match int(operation):
                case 0:
                    value = image_ops.adjust_brightness(value, _sample(settings.brightness, rng))
                case 1:
                    value = image_ops.adjust_contrast(value, _sample(settings.contrast, rng))
                case 2:
                    value = image_ops.adjust_saturation(value, _sample(settings.saturation, rng))
                case 3:
                    value = image_ops.adjust_hue(value, float(rng.uniform(*settings.hue)))
    image = value.permute(1, 2, 0).contiguous().numpy()
    mode = str(streams[11].choice(_LEGACY_ALIGNMENT_MODES if upstream else _RESIZE_MODES))
    image = _resize(image, height, width, streams[11], mode=mode, upstream=upstream)
    record("alignment", image, mode=mode)
    if noise_after_alignment:
        start = len(trace) if trace is not None else 0
        image = add_noise(image, second.noise, streams[6], trace=trace)
        if trace is not None:
            trace[start]["stage"] = 2
    value = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
    value = (value * 255).round().clamp(0, 255) / 255
    record("quantize", value.permute(1, 2, 0).numpy())
    return value.clamp(0, 1).contiguous(), high.clone()


def degrade_image(
    high: torch.Tensor,
    settings: DegradationConfig,
    seed: int,
    *,
    trace: list[dict] | None = None,
) -> torch.Tensor:
    """Return only the aligned degraded input."""
    return degrade_pair(high, settings, seed, trace=trace)[0]
