"""Exercise native Ideogram 4.6 cache, adapters, full updates and resume offline."""

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from tokenizers.pre_tokenizers import ByteLevel
from transformers import Qwen2Tokenizer
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

from tests.support.text_assets import main_with_local_tokenizers
from unituner.models.flux2.config.vae import Flux2VAEConfig
from unituner.models.flux2.loading import save_flux2_vae
from unituner.models.ideogram46.loading import load_ideogram46, save_ideogram46
from unituner.models.ideogram46.transformer import Ideogram46Config, Ideogram46Transformer
from unituner.models.ideogram46.vae import Ideogram46VAE


@pytest.fixture
def assets(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(22)
        text = tmp_path / "text"
        vocabulary = {v: i for i, v in enumerate(sorted(ByteLevel.alphabet()))}
        vocabulary.update({"<|endoftext|>": 256, "<|im_start|>": 257, "<|im_end|>": 258})
        Qwen2Tokenizer(vocab=vocabulary, merges=[], pad_token="<|endoftext|>").save_pretrained(text)
        config = Qwen3VLTextConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=36,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=259,
            rope_parameters={"rope_type": "default", "rope_theta": 10000, "mrope_section": [1, 1, 2]},
        )
        Qwen3VLTextModel(config).save_pretrained(text)
        vae = Ideogram46VAE(
            Flux2VAEConfig(base_channels=8, channel_multipliers=(1, 1, 1, 1), layers_per_block=1, norm_groups=4)
        )
        save_flux2_vae(vae, tmp_path / "vae.safetensors")
        dit = Ideogram46Transformer(
            Ideogram46Config(
                emb_dim=32,
                num_heads=2,
                num_layers=2,
                intermediate_size=48,
                adaln_dim=8,
                llm_features_dim=208,
                mrope_section=(2, 2, 2),
            )
        )
        save_ideogram46(dit, tmp_path / "model.safetensors")
        for d in ("images", "ref"):
            (tmp_path / d).mkdir()
            for name in ("a", "longer"):
                Image.new("RGB", (32, 32), color="red").save(tmp_path / d / f"{name}.png")
                (tmp_path / d / f"{name}.txt").write_text(name)
        yield tmp_path
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("mode,fmt", [("adapter", "comfyui"), ("adapter", "diffusers"), ("full", "comfyui")])
def test_cache_train_resume(assets, mode, fmt):
    root = assets.as_posix()
    path = assets / "train.toml"
    refs = f'reference_sources=["{root}/ref"]' if mode == "adapter" else ""
    adapter = '[train.adapter]\nalgorithm="lora"\nrank=2\nalpha=2.0' if mode == "adapter" else ""
    path.write_text(f'''[model]
family="ideogram4-6"
variant="dev"
weights="{root}/model.safetensors"
vae="{root}/vae.safetensors"
text_encoder="{root}/text"
[dataset.groups.main]
source="{root}/images"
cache_directory="{root}/cache"
resolution=[32,32]
batch_size=2
{refs}
[train]
parameter_mode="{mode}"
adapter_scope="{"simpletuner" if fmt == "diffusers" else "native"}"
max_updates=2
learning_rate=0.001
{adapter}
[execution]
precision="fp32"
residency="resident"
recompute="block"
[output]
directory="{root}/run"
name="model"
save_every_updates=1
max_resume_checkpoints=0
adapter_format="{fmt}"
''')

    sample = (
        'prompt="test"\nwidth=32\nheight=32\nsteps=2\nseed=17\n'
        + refs.replace("reference_sources", "reference_images").replace('/ref"', '/ref/a.png"')
        + "\n"
    )
    path.write_text(path.read_text() + "[preview]\nevery_updates=1\n[[preview.samples]]\n" + sample)

    def command(action, *args):
        return main_with_local_tokenizers([action, str(path), "--device", "cpu", *args])

    assert command("cache") == 0
    assert command("train") == 0
    output = assets / "run/weights/model.safetensors"
    values = load_file(output)
    assert values and all(torch.isfinite(t).all() for t in values.values())
    if mode == "adapter":
        prefix = "diffusion_model." if fmt == "comfyui" else "transformer."
        assert all(key.startswith(prefix) for key in values)
    if mode == "full":
        assert not torch.equal(
            load_ideogram46(output).input_proj.weight, load_ideogram46(assets / "model.safetensors").input_proj.weight
        )
    assert command("train", "--resume", str(assets / "run/resume/model.state-00000001.safetensors")) == 0
    for name, value in load_file(output).items():
        torch.testing.assert_close(value, values[name], atol=0, rtol=0)

    generation = assets / "generate.toml"
    header = path.read_text().split("[dataset.")[0]
    if mode == "full":
        header = header.replace(f"{root}/model.safetensors", output.as_posix())
    generation.write_text(
        f'output="{root}/out.png"\n'
        + header
        + "[sampling]\n"
        + sample
        + (
            f'[adapter]\nweights="{output.as_posix()}"\n' + adapter.replace("[train.adapter]", "[adapter.config]")
            if mode == "adapter"
            else ""
        )
    )
    assert main_with_local_tokenizers(["generate", str(generation), "--device", "cpu"]) == 0
    expected = (assets / "run/previews/step-00000002-00.png").read_bytes()
    assert (assets / "out.png").read_bytes() == expected
    if mode == "adapter" and fmt == "comfyui":
        legacy = {key.replace("diffusion_model.", "transformer.", 1): tensor for key, tensor in values.items()}
        save_file(legacy, output)
        (assets / "out.png").unlink()
        assert main_with_local_tokenizers(["generate", str(generation), "--device", "cpu"]) == 0
        assert (assets / "out.png").read_bytes() == expected


def test_edit_cache_shares_grid_and_crop(assets):
    """A 3:4 pair previously used different target and reference buckets."""
    root = assets.as_posix()
    image = Image.effect_noise((96, 128), 60).convert("RGB")
    for folder in ("images", "ref"):
        image.save(assets / folder / "a.png")
    path = assets / "edit.toml"
    path.write_text(f'''[model]
family="ideogram4-6"
variant="dev"
weights="{root}/model.safetensors"
vae="{root}/vae.safetensors"
text_encoder="{root}/text"
[dataset.groups.main]
source="{root}/images"
reference_sources=["{root}/ref"]
cache_directory="{root}/cache"
resolution=[128,128]
enable_bucket=true
horizontal_flip_probability=1.0
''')
    assert main_with_local_tokenizers(["cache", str(path), "--device", "cpu"]) == 0
    records = list((assets / "cache").rglob("*.safetensors"))
    assert len(records) == 2
    for record in records:
        values = load_file(record)
        assert all(side % 2 == 0 for side in values["latents"].shape[-2:])
        torch.testing.assert_close(values["latents"], values["reference.0"])


def test_ideogram_pair_geometry(tmp_path):
    from unituner.data.cache.images import _ideogram_pair_bucket
    from unituner.data.media.buckets import ImageBuckets

    target, ref = tmp_path / "target.png", tmp_path / "ref.png"
    Image.new("RGB", (1776, 2368)).save(target)
    Image.new("RGB", (888, 1184)).save(ref)
    grid = ImageBuckets((1024, 1024), alignment=32)
    assert _ideogram_pair_bucket(grid, target, ref) == (864, 1184)
    Image.new("RGB", (384, 512)).save(ref)
    small = ImageBuckets((1024, 1024), alignment=32, no_upscale=True)
    assert _ideogram_pair_bucket(small, target, ref) == (384, 512)
    Image.new("RGB", (512, 384)).save(ref)
    assert _ideogram_pair_bucket(grid, target, ref) is None
