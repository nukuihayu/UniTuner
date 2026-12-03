"""Verify SRCnet's fused RGB projection and public restoration entry point."""

from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from torch.nn import functional as F

from unituner.cli.main import main
from unituner.config.loading import load_restoration_inference_config
from unituner.models.srcnet import SRCNet

EXAMPLE = Path(__file__).resolve().parents[2] / "docs/examples/srcnet-restore.toml"


@torch.no_grad()
def test_fused_entry_preserves_summed_projections():
    torch.manual_seed(17)
    model = SRCNet().eval().to(memory_format=torch.channels_last)
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name.endswith((".beta", ".gamma")):
                value.fill_(0.2)
        model.head.weight.normal_(std=0.01)
    base, lq = torch.randn(2, 1, 3, 32, 48)
    base_weight, lq_weight = model.stem.weight.split(3, dim=1)
    base_bias = torch.randn_like(model.stem.bias)
    lq_bias = model.stem.bias - base_bias

    def unfused(inputs):
        base_rgb, lq_rgb = inputs.split(3, dim=1)
        return F.conv2d(base_rgb, base_weight, base_bias, padding=1) + F.conv2d(lq_rgb, lq_weight, lq_bias, padding=1)

    features = torch.cat((base, lq), dim=1)
    torch.testing.assert_close(model.stem(features), unfused(features), atol=2e-6, rtol=0)
    fused = model(base, lq)
    handle = model.stem.register_forward_hook(lambda _module, args, _output: unfused(args[0]))
    try:
        expected = model(base, lq)
    finally:
        handle.remove()
    assert (expected - base).abs().max() > 0.01
    torch.testing.assert_close(fused, expected, atol=2e-6, rtol=0)


def test_srcnet_cli_preserves_image_geometry(tmp_path, capsys):
    lq, base, output, weights = (tmp_path / name for name in ("lq.png", "base.png", "out.png", "srcnet.safetensors"))
    Image.new("RGB", (41, 19), (32, 64, 96)).save(lq)
    Image.new("RGB", (41, 19), (97, 65, 33)).save(base)
    model = SRCNet()
    with torch.no_grad():
        model.head.bias[0] = 0.21
    save_file(model.state_dict(), weights)
    config = tmp_path / "restore.toml"
    config.write_text(
        EXAMPLE.read_text(encoding="utf-8")
        .replace("/data/low-quality-aligned.png", lq.as_posix())
        .replace("/data/omgsr-vae-output.png", base.as_posix())
        .replace("runs/srcnet/restored.png", output.as_posix())
        .replace("/models/srcnet.safetensors", weights.as_posix()),
        encoding="utf-8",
    )
    assert main(["restore", str(config), "--device", "cpu"]) == 0
    with Image.open(output) as restored:
        assert restored.size == (41, 19)
        assert restored.getpixel((0, 0)) == (124, 65, 33)
        assert restored.getpixel((40, 18)) == (124, 65, 33)

    Image.new("RGB", (40, 19)).save(lq)
    assert main(["restore", str(config), "--device", "cpu"]) != 0
    assert "same size" in capsys.readouterr().err


def test_srcnet_config_requires_both_images():
    with pytest.raises(ValueError, match="base_image"):
        load_restoration_inference_config(EXAMPLE, overrides={"base_image": None})
    with pytest.raises(ValueError, match="without diffusion options"):
        load_restoration_inference_config(EXAMPLE, overrides={"sigma": 0.121})
