"""Regression tests for same-pass RGB readout and restoration-only supervision."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from unituner.config.loading import load_restoration_inference_config, load_training_config
from unituner.models.components.conditioning import Caption
from unituner.models.qwen_image_2_1.config.model import QwenImage21Config
from unituner.models.qwen_image_2_1.pixel_head import (
    QwenImage21PixelHead,
    QwenImage21PixelHeadV2,
    QwenImage21PixelHeadV3,
    QwenImage21PixelHeadX2,
)
from unituner.models.qwen_image_2_1.restoration import load_restoration_head, restore_pixels
from unituner.models.qwen_image_2_1.transformer import QwenImage21Transformer


@pytest.mark.parametrize("suffix", ["", "_x2", "_v2", "_v3"])
def test_joint_pixelhead_backpropagates_to_dit_and_encoder(tmp_path, suffix):
    model = QwenImage21Transformer(
        QwenImage21Config(
            in_channels=64,
            out_channels=64,
            num_layers=1,
            context_in_dim=16,
            attention_head_dim=16,
            num_attention_heads=2,
            axes_dims_rope=(4, 6, 6),
        )
    )
    dims = {"d_feat": 32, "width": 32}
    base = QwenImage21PixelHead(**dims)
    if suffix == "_v3":
        dims.update(c_4px=16, c_2px=8)
        head = QwenImage21PixelHeadV3(**dims)
    elif suffix == "_v2":
        dims.update(c_4px=16, c_2px=8, c_1px=8)
        head = QwenImage21PixelHeadV2(**dims)
    elif suffix == "_x2":
        head = QwenImage21PixelHeadX2(base)
    else:
        head = base
    path = tmp_path / "head.safetensors"
    meta = {k: str(v) for k, v in dims.items()}
    meta["arch"] = "qwen_image21_pixel_head" + suffix
    save_file(head.state_dict(), path, metadata=meta)
    frozen = load_restoration_head(str(path), model, torch.device("cpu"))
    assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
    trained = load_restoration_head(str(path), model, torch.device("cpu"), trainable=True)
    assert trained.training
    low = torch.randn(1, 64, 1, 2, 3, requires_grad=True)

    def forbid_velocity(module, args):
        pytest.fail("Direct PixelHead must not execute proj_out")

    def check_spatial(module, args):
        assert args[1].data_ptr() == low.data_ptr()
        torch.testing.assert_close(args[1], low.squeeze(2))

    with model.proj_out.register_forward_pre_hook(forbid_velocity), trained.register_forward_pre_hook(check_spatial):
        rgb = restore_pixels(model, trained, low, Caption(torch.randn(1, 3, 16)), sigma=0.001)
    assert rgb.shape == (1, 3, 32, 48)
    rgb.abs().mean().backward()
    assert model.proj_out.weight.grad is None
    for grad in (low.grad, model.img_in.weight.grad):
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    trunk = trained if not suffix else trained.base
    for parameter in (trunk.feat_proj.weight, trunk.lat_proj.weight, trunk.out_proj.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.norm() > 0
    if suffix == "_x2":
        assert not trained.out2_proj.weight.requires_grad
    assert not model.proj_out._forward_pre_hooks


def test_pixelhead_examples_and_loss_policy():
    examples = Path(__file__).resolve().parents[2] / "docs/examples"
    path = examples / "qwen-image-2-1-pixelhead-restoration.toml"
    cfg = load_training_config(path)
    inference = load_restoration_inference_config(examples / "qwen-image-2-1-pixelhead-restore.toml")
    assert cfg.method.restoration.pixel_head_lr_scale == 0.1
    assert inference.pixel_head_weights == f"{cfg.output.directory}/weights/{cfg.output.name}.pixel_head.safetensors"
    assert inference.pixel_head_weights != cfg.method.restoration.pixel_head_weights
    with pytest.raises(ValueError, match="pixel_head_lr_scale"):
        load_training_config(path, overrides={"method": {"restoration": {"pixel_head_lr_scale": 0.0}}})
    assert cfg.method.restoration.midtimestep == 1
    override = load_training_config(path, overrides={"method": {"restoration": {"midtimestep": 244}}})
    assert override.method.restoration.midtimestep == 244
    assert cfg.losses.lrr == cfg.losses.gan == 0
    assert cfg.losses.dv3d > 0 and cfg.losses.l1 > 0
    for key in ("lrr", "gan", "mse"):
        with pytest.raises(ValueError, match="PixelHead"):
            load_training_config(path, overrides={"losses": {key: 1.0}})
