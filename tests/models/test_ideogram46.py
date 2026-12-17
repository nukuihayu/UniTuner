"""Verify native Ideogram 4.6 tensor conventions independently of external runtimes."""

import json

import pytest
import torch
from safetensors.torch import save_file

from unituner.artifacts.formats.transformer import convert_transformer, official_projection_sources
from unituner.models.flux2.config.vae import Flux2VAEConfig
from unituner.models.ideogram46.latent_norm import get_latent_norm
from unituner.models.ideogram46.loading import load_ideogram46
from unituner.models.ideogram46.sampling import schedule
from unituner.models.ideogram46.transformer import Ideogram46Config, Ideogram46Transformer, adapter_projections
from unituner.models.ideogram46.vae import Ideogram46VAE
from unituner.training.contracts import ImageFlowRequest
from unituner.training.integrations.ideogram46.binding import Ideogram46Binding, sample_ideogram_sigmas


@pytest.fixture
def model():
    return Ideogram46Transformer(
        Ideogram46Config(
            emb_dim=32,
            num_heads=2,
            num_layers=1,
            intermediate_size=40,
            adaln_dim=8,
            in_channels=8,
            ref_in_channels=32,
            llm_features_dim=12,
            mrope_section=(2, 2, 2),
        )
    )


def test_reference_packing_text_mask_and_velocity(model):
    binding = Ideogram46Binding(model)
    assert len(binding.adapter_targets()) == 5
    x = torch.randn(2, 8, 2, 3)
    eps = torch.randn_like(x)
    sigma = torch.tensor([0.25, 0.75])
    text = torch.randn(2, 3, 12)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    raw = torch.arange(2 * 2 * 4 * 8).float().reshape(2, 2, 4, 8)
    ref = raw.reshape(2, 2, 2, 2, 4, 2).permute(0, 3, 5, 1, 2, 4).reshape(2, 8, 2, 4)
    seen = []

    def record(module, inputs):
        seen.append(inputs[0])

    with model.ref_latent_proj.register_forward_pre_hook(record), model.rotary_emb.register_forward_pre_hook(record):
        result = binding.predict(ImageFlowRequest(x, eps, sigma, text, mask, (ref, ref)))
    expected = raw.reshape(2, 2, 4, 2, 4).permute(0, 3, 2, 4, 1).reshape(2, 2, 32)
    torch.testing.assert_close(seen[0], expected)
    assert seen[-1][0, 3:8].tolist() == [[2, 2, 2], [2, 2, 3], [5, 5, 5], [5, 5, 6], [65536] * 3]
    torch.testing.assert_close(result.timesteps, 1 - sigma)
    torch.testing.assert_close(result.target, eps - x)
    noisy = torch.lerp(x, eps, sigma[:, None, None, None])
    torch.testing.assert_close(
        result.prediction[0], -model(noisy[:1], 1 - sigma[:1], text[:1, :2], references=(ref[:1], ref[:1]))[0]
    )
    result.prediction.square().mean().backward()
    for layer in (*adapter_projections(model).values(), model.ref_latent_proj):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum() > 0


def test_vae_patch_order_and_statistics():
    vae = Ideogram46VAE(
        Flux2VAEConfig(base_channels=8, channel_multipliers=(1, 1, 1, 1), layers_per_block=1, norm_groups=4)
    )
    raw = torch.arange(128).float().reshape(1, 128, 1, 1)
    packed = vae.normalize(raw)
    shift, scale = get_latent_norm()
    torch.testing.assert_close(packed.flatten(), (raw.reshape(32, 4).T.flatten() - shift) / scale)
    torch.testing.assert_close(vae.denormalize(packed), raw)


def test_schedule_resolution_and_bounds(monkeypatch):
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: torch.tensor([0.0, 0.5, 1.0]))
    sigma = sample_ideogram_sigmas(torch.empty(3, 1, 64, 64))
    torch.testing.assert_close(sigma, torch.sigmoid(torch.tensor([-7.5, 0.69314718, 9.0])))


def test_split_shards_and_bfloat16(tmp_path, model):
    tensors = {}
    for key, value in model.state_dict().items():
        paths = official_projection_sources("ideogram4-6", key)
        tensors.update(zip(paths, value.chunk(len(paths)), strict=True))
    assert "layers.0.attention.to_q.weight" in tensors
    converted = convert_transformer("ideogram4-6", tensors, model.state_dict())
    torch.testing.assert_close(converted, model.state_dict())
    mapping = {}
    for i in range(2):
        name = f"part{i}.safetensors"
        shard = {k: tensors[k] for k in list(tensors)[i::2]}
        save_file(shard, tmp_path / name, metadata={"unituner.ideogram46.config": model.config.model_dump_json()})
        mapping.update(dict.fromkeys(shard, name))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    restored = load_ideogram46(tmp_path, dtype=torch.bfloat16)
    for k, v in restored.state_dict().items():
        torch.testing.assert_close(v, model.state_dict()[k].bfloat16())
    output = restored(torch.randn(1, 8, 2, 2), torch.tensor([0.45]), torch.randn(1, 3, 12))
    output.square().mean().backward()
    assert output.dtype == torch.float32 and torch.isfinite(restored.input_proj.weight.grad).all()


@pytest.mark.parametrize(
    "width,height,midpoint",
    [(512, 512, 0.22270013391971588), (1024, 1024, 0.16846105456352234), (768, 1344, 0.16901327669620514)],
)
def test_official_turbo_schedule(width, height, midpoint):
    times = schedule(width, height)
    assert times.shape == (13,) and times[6].item() == midpoint
    assert (times.diff() > 0).all() and 0 < times[0] < times[-1] < 1
