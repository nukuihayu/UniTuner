import math
import random

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from torch.nn import functional as F

from unituner.data.degradation.config import DegradationConfig
from unituner.data.degradation.pipeline import _resize, _sample_scale, degrade_image, degrade_pair, sinc_kernel


@pytest.mark.parametrize("scale", [1.0, 4.0, 8.0, 16.0, (4.0, 8.0)])
@pytest.mark.parametrize("shape", [(32, 48), (128, 192)])
def test_finite_deterministic_output_immutable_hq_and_local_rng(scale, shape):
    high = torch.from_numpy(np.random.default_rng(17).random((3, *shape), dtype=np.float32))
    saved = high.clone()
    states = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    cfg = DegradationConfig(scale=scale)
    trace = []
    result = degrade_image(high, cfg, 13, trace=trace)
    torch.testing.assert_close(result, degrade_image(high, cfg, 13), rtol=0, atol=0)
    assert result.shape == high.shape
    assert torch.isfinite(result).all() and result.min() >= 0 and result.max() <= 1
    torch.testing.assert_close(saved, high, rtol=0, atol=0)
    assert torch.equal(states[0], torch.get_rng_state())
    np.testing.assert_array_equal(states[1][1], np.random.get_state()[1])
    assert states[1][2:] == np.random.get_state()[2:]
    assert states[2] == random.getstate()
    assert trace[-1]["op"] == "quantize"


@pytest.mark.parametrize(
    "scale",
    [0.5, 17.0, float("nan"), (0.5, 8.0), (4.0, 17.0), (8.0, 4.0), (4.0, float("nan"))],
)
def test_scale_parameter_is_strictly_bounded(scale):
    with pytest.raises(ValidationError):
        DegradationConfig(scale=scale)


@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
def test_resize_uses_phase_stable_integer_grid(mode):
    source = np.random.default_rng(3).random((101, 99, 3), dtype=np.float32)
    target = (61, 60)
    actual = _resize(source, *target, np.random.default_rng(0), mode=mode)
    reference = (
        F.interpolate(
            torch.from_numpy(source).double().permute(2, 0, 1)[None],
            size=target,
            mode=mode,
            align_corners=False if mode in ("bilinear", "bicubic") else None,
            antialias=False,
        )[0]
        .permute(1, 2, 0)
        .float()
        .numpy()
    )
    np.testing.assert_array_equal(actual, reference)


def test_phase_fix_differs_from_float_scale_factor_on_odd_grids():
    source = np.random.default_rng(4).random((101, 99, 3), dtype=np.float32)
    value = torch.from_numpy(source).permute(2, 0, 1)[None]
    fixed = _resize(source, 61, 60, np.random.default_rng(0), mode="bicubic")
    old = F.interpolate(value, scale_factor=0.613, mode="bicubic", align_corners=False)[0].permute(1, 2, 0).numpy()
    assert fixed.shape == old.shape
    assert np.max(np.abs(fixed - old)) > 1e-3


@pytest.mark.parametrize(
    "shape,target", [((101, 99), (61, 60)), ((7, 5), (11, 8)), ((9, 13), (5, 20)), ((1, 1), (3, 4)), ((8, 12), (4, 3))]
)
def test_area_resize_matches_fractional_pixel_coverage(shape, target):
    source = np.random.default_rng(3).random((*shape, 3), dtype=np.float32)

    def weights(source_size, target_size):
        edges = np.arange(target_size + 1) * source_size / target_size
        pixels = np.arange(source_size)
        overlap = np.minimum(edges[1:, None], pixels + 1) - np.maximum(edges[:-1, None], pixels)
        return overlap.clip(0) * target_size / source_size

    expected = np.einsum("yi,ijc,xj->yxc", weights(shape[0], target[0]), source, weights(shape[1], target[1]))
    actual = _resize(source, *target, np.random.default_rng(0), mode="area")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
    assert actual.dtype == np.float32 and actual.flags.c_contiguous
    np.testing.assert_allclose(actual.mean((0, 1)), source.mean((0, 1)), rtol=0, atol=1e-6)


@pytest.mark.parametrize("mode", ["area", "bilinear", "bicubic"])
def test_noninteger_resize_chain_keeps_image_center(mode):
    source = np.zeros((101, 99, 3), dtype=np.float32)
    source[46:55, 45:54] = 1
    image = source
    for shape in ((61, 60), (21, 19), (101, 99)):
        image = _resize(image, *shape, np.random.default_rng(0), mode=mode)
    yy, xx = np.indices(source.shape[:2])
    mass = image[..., 0].astype(np.float64)
    np.testing.assert_allclose(
        [(mass * yy).sum() / mass.sum(), (mass * xx).sum() / mass.sum()], [50, 49], atol=2e-5, rtol=0
    )


def test_bilinear_roundtrip_retains_pixel_coordinates_on_odd_grids():
    yy, xx = np.indices((101, 99), dtype=np.float32)
    source = np.stack((yy / 100, xx / 100, (yy + xx) / 200), axis=-1)
    resized = _resize(source, 61, 60, np.random.default_rng(0), mode="bilinear")
    restored = _resize(resized, 101, 99, np.random.default_rng(0), mode="bilinear")
    np.testing.assert_allclose(restored[3:-3, 3:-3], source[3:-3, 3:-3], rtol=0, atol=2e-7)


def test_scale_range_is_continuous_deterministic_and_uses_integer_grid():
    cfg = DegradationConfig.model_validate_json('{"scale":[4,8]}', strict=True)
    assert cfg.scale == (4.0, 8.0)
    draws = [_sample_scale(cfg.scale, np.random.default_rng(seed)) for seed in range(100)]
    assert min(draws) >= 4 and max(draws) < 8
    assert len({round(value, 6) for value in draws}) == len(draws)
    assert _sample_scale(cfg.scale, np.random.default_rng(17)) == _sample_scale(cfg.scale, np.random.default_rng(17))

    trace = []
    result = degrade_image(torch.full((3, 129, 193), 0.5), cfg, 7, trace=trace)
    source = trace[0]
    assert source["scale_range"] == [4.0, 8.0]
    assert source["target"] == [int(129 / source["scale"]), int(193 / source["scale"])]
    assert next(event for event in trace if event["op"] == "native_lq")["shape"] == source["target"]
    assert result.shape == (3, 129, 193)


def test_sinc_is_untapered_official_circular_filter():
    kernel = sinc_kernel(21, math.pi / 3)
    axis = torch.arange(-10, 11, dtype=torch.float64)
    radius = (axis[:, None] ** 2 + axis[None, :] ** 2).sqrt()
    cutoff = math.pi / 3
    expected = cutoff * torch.special.bessel_j1(cutoff * radius) / (2 * math.pi * radius)
    expected[10, 10] = cutoff**2 / (4 * math.pi)
    expected /= expected.sum()
    np.testing.assert_allclose(kernel, expected.numpy(), atol=1e-8, rtol=1e-6)
    assert kernel.min() < 0


def test_scale_eight_is_explicit_and_controls_native_grid():
    cfg = DegradationConfig(scale=8.0)
    trace = []
    result, target = degrade_pair(torch.full((3, 129, 193), 0.5), cfg, 7, trace=trace)
    assert trace[0]["scale"] == 8
    assert trace[0]["target"] == [16, 24]
    assert next(event for event in trace if event["op"] == "native_lq")["shape"] == [16, 24]
    assert result.shape == target.shape == (3, 129, 193)
    torch.testing.assert_close(target, torch.full_like(target, 0.5), rtol=0, atol=0)
    torch.testing.assert_close(result * 255, (result * 255).round(), atol=2e-5, rtol=0)


@pytest.mark.parametrize("shape", [(45, 70), (9, 13)])
@pytest.mark.parametrize("synthetic", [False, True])
def test_calibration_tiles_cover_edges_and_degrade_after_crop(tmp_path, shape, synthetic):
    from PIL import Image

    from unituner.data.media.restoration import iter_aligned_images

    array = np.random.default_rng(7).integers(0, 256, (*shape, 3), dtype=np.uint8)
    path = tmp_path / "high.png"
    Image.fromarray(array).save(path)
    settings = DegradationConfig(enabled=True) if synthetic else None
    before = torch.get_rng_state().clone()
    tiles = list(
        iter_aligned_images(
            None if synthetic else path,
            path,
            resolution=(32, 32),
            seed=19,
            degradation=settings,
            sampling="tiles",
        )
    )
    starts = [(0, 0)] if shape == (9, 13) else [(y, x) for y in (0, 13) for x in (0, 32, 38)]
    padded = np.pad(array, ((0, max(0, 32 - shape[0])), (0, max(0, 32 - shape[1])), (0, 0)), mode="reflect")
    assert len(tiles) == len(starts)
    for index, ((low, high), (top, left)) in enumerate(zip(tiles, starts, strict=True)):
        expected = torch.from_numpy(padded[top : top + 32, left : left + 32].copy()).permute(2, 0, 1).float() / 255
        expected_low, expected_high = (
            degrade_pair(expected, settings, 19 + index * 1_000_003) if settings else (expected, expected)
        )
        torch.testing.assert_close(high, expected_high * 2 - 1, atol=0, rtol=0)
        torch.testing.assert_close(low, expected_low * 2 - 1, atol=0, rtol=0)
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("mode", ["area", "bilinear", "bicubic"])
def test_resize_chain_preserves_center_across_odd_and_even_grids(mode):
    from unituner.data.degradation.resize import resize_centered

    impulse = np.zeros((35, 34, 1), dtype=np.float32)
    impulse[16:19, 15:19] = 1
    value = impulse
    for shape in ((22, 21), (31, 37), (35, 34)):
        value = resize_centered(value, shape, mode)
        assert value.max() > 0
        np.testing.assert_allclose(value, value[::-1], rtol=0, atol=1e-7)
        np.testing.assert_allclose(value, value[:, ::-1], rtol=0, atol=1e-7)


@pytest.mark.parametrize("shape", [(64, 80), (65, 81)])
def test_compression_preserves_near_center_color_landmark(shape):
    from unituner.data.degradation.diffjpeg import diffjpeg

    y, x = np.indices(shape)
    cy, cx = (np.array(shape) - 1) / 2
    spot = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 50).astype(np.float32)
    image = spot[..., None] * np.array([1, 0, 0], dtype=np.float32)
    result = diffjpeg(image, 95)
    assert result.shape == image.shape
    weights = np.maximum(result[..., 0] - 0.15, 0)
    center = [(weights * coordinate).sum() / weights.sum() for coordinate in (y, x)]
    np.testing.assert_allclose(center, (cy, cx), rtol=0, atol=0.25)


def test_area_resize_uses_fractional_pixel_overlap():
    from unituner.data.degradation.resize import resize_centered, scaled_shape

    gradient = np.array([[[0.0], [0.0], [1.0], [0.0], [1.0]]], dtype=np.float32)
    expected = np.array([[[0.2], [0.6]]], dtype=np.float32)
    np.testing.assert_allclose(resize_centered(gradient, (1, 2), "area"), expected, atol=1e-7)
    assert scaled_shape((101, 99), 0.613) == (62, 61)
    assert scaled_shape((101, 99), 0.613, multiple=2) == (62, 60)


@pytest.mark.parametrize("scale", [2, 4, 8, 16, (4, 8)])
def test_one_1024_recipe_for_every_scale(scale):
    settings = DegradationConfig(scale=scale)
    image = torch.full((3, 96, 128), 0.5)
    orders = set()
    for seed in range(8):
        trace = []
        degrade_pair(image, settings, seed, trace=trace)
        ops = [event["op"] for event in trace]
        assert trace[0]["recipe"] == "omgsr_1024"
        assert ops[1] in {"blur", "stage_sinc"} and len(trace[1]["kernel"]) == 41
        assert ops[2:5] == ["resize", "noise", "compression"]
        codecs = [event for event in trace if event["op"] == "compression"]
        assert [event["codec"] for event in codecs] == ["diffjpeg", "diffjpeg"]
        assert 60 <= codecs[0]["quality"] < 95 and 60 <= codecs[1]["quality"] < 100
        noises = [event["kind"] for event in trace if event["op"] == "noise"]
        assert len(noises) == 2 and set(noises) <= {"gaussian", "poisson"}
        orders.add(ops.index("compression", 5) < ops.index("delivery_resize"))
        assert ops[-3:] == ["native_lq", "alignment", "quantize"]
    assert orders == {False, True}


@pytest.mark.parametrize("option", ["upstream_rotation", "extreme", "first", "second", "omgsr_final_sinc"])
def test_removed_recipe_options_fail_validation(option):
    with pytest.raises(ValidationError):
        DegradationConfig.model_validate({option: True})


def test_usm_target_is_also_the_source_of_lq(monkeypatch):
    from unituner.data.degradation import pipeline

    original = torch.from_numpy(np.random.default_rng(3).random((3, 64, 80), dtype=np.float32))
    saved = original.clone()
    settings = DegradationConfig(enabled=True, scale=4)
    low, target = degrade_pair(original, settings, 23)
    assert not torch.equal(target, original)
    torch.testing.assert_close(original, saved, atol=0, rtol=0)
    monkeypatch.setattr(pipeline, "_sharpen_hq", lambda pixels: pixels.copy())
    expected, _ = degrade_pair(target, settings, 23)
    torch.testing.assert_close(low, expected, atol=0, rtol=0)
