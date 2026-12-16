"""Check official LoRA factors against native updates without merging adapter layers."""

import json
from contextlib import closing
from importlib import import_module

import pytest
import torch

from tests.models.test_transformer_external_loading import _CASES
from unituner.adapters.config import AdapterConfig
from unituner.adapters.loading import LoadedAdapter
from unituner.analysis.adapters import groups, load_delta
from unituner.analysis.artifacts import inspect_artifact
from unituner.artifacts.formats.transformer import convert_transformer, official_projection_sources
from unituner.artifacts.tensors import TensorReader, save_tensors
from unituner.training.adapter_scope import training_targets
from unituner.training.parameters import ParameterInstallation
from unituner.training.publishing import publish_adapter


@pytest.mark.parametrize("module,stem,options", _CASES)
def test_official_factors_preserve_native_updates_and_source_state(tmp_path, module, stem, options):
    config = getattr(import_module(f"unituner.models.{module}.config.model"), stem + "Config")(**options)
    model = getattr(import_module(f"unituner.models.{module}.transformer"), stem + "Transformer")(config)
    targets = import_module(f"unituner.models.{module}.projections").adapter_projections(model)
    adapter = AdapterConfig(rank=2, alpha=7.0)
    with closing(ParameterInstallation(model, adapter=adapter, targets=targets)) as installation:
        with torch.no_grad():
            for value in installation.branches.parameters():
                value.normal_(0, 0.2)
        before = {k: v.clone() for k, v in installation.branches.state_dict().items()}
        identities = [id(p) for p in model.parameters()]
        path = tmp_path / "official.safetensors"
        publish_adapter(
            path,
            branches=installation.branches,
            target_names=installation.plan.target_names,
            adapter=adapter,
            base_model=module,
            module_identifier="networks.lora_test",
            dtype=torch.float32,
            adapter_format="diffusers",
            family=module.replace("_", "-"),
        )
        with TensorReader(path) as reader:
            assert reader.metadata()["unituner.adapter.format"] == "diffusers"
            assert all(key.endswith((".lora_A.weight", ".lora_B.weight")) for key in reader.keys())
        published_deltas = {}
        with inspect_artifact(path) as artifact:
            for name, parts in groups(artifact).items():
                delta = load_delta(artifact, name, parts)
                assert delta.rank == 2 and delta.scale == 1
                key = name.removeprefix("weights/transformer.") + ".weight"
                published_deltas[key] = delta.rows(0, delta.shape[0])
        expected = {
            name + ".weight": branch.delta().double()
            for name, branch in zip(installation.plan.target_names, installation.branches, strict=True)
        }
        native = convert_transformer(module, published_deltas, expected, external=True)
        assert native.keys() == expected.keys()
        for name, value in expected.items():
            torch.testing.assert_close(native[name], value, rtol=2e-6, atol=1e-7)
        assert identities == [id(p) for p in model.parameters()]
        for key, value in installation.branches.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    family = module.replace("_", "-")
    scoped = training_targets(family, "simpletuner", targets)
    # Independently match the upstream PEFT suffixes against the published names.
    suffixes = (".to_q", ".to_k", ".to_v", ".to_out.0", ".to_qkv_mlp_proj")
    if module == "moss_image":
        suffixes = (
            ".proj.q",
            ".proj.k",
            ".proj.v",
            ".proj.o",
            ".qkv",
            "text_embedder.blocks.0.proj",
            "text_embedder.blocks.1.proj",
        )
    assert scoped and list(scoped) == [
        name
        for name in targets
        if any(
            source.removesuffix(".weight").endswith(suffixes)
            for source in official_projection_sources(family, name + ".weight")
        )
    ]
    with closing(
        LoadedAdapter(path, adapter, targets, external_prefixes={k: k for k in targets}, family=family)
    ) as restored:
        for key, branch in zip(targets, restored.branches, strict=True):
            torch.testing.assert_close(branch.delta().double(), expected[key + ".weight"], rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize(
    "metadata,scale",
    [
        ({}, 1.0),
        ({"transformer.lora_alpha": 6}, 3.0),
        ({"transformer.lora_alpha": 6, "transformer.alpha_pattern": {"^block.to_q": 4}}, 2.0),
        ({"transformer.lora_alpha": 6, "transformer.use_rslora": True}, 6 / 2**0.5),
    ],
)
def test_peft_analysis_uses_official_scaling_metadata(tmp_path, metadata, scale):
    path = tmp_path / "peft.safetensors"
    save_tensors(
        {
            "transformer.block.to_q.lora_A.weight": torch.ones(2, 4),
            "transformer.block.to_q.lora_B.weight": torch.ones(6, 2),
        },
        path,
        metadata={"lora_adapter_metadata": json.dumps(metadata)},
    )
    with inspect_artifact(path) as artifact:
        name, parts = next(iter(groups(artifact).items()))
        delta = load_delta(artifact, name, parts)
        assert delta.scale == pytest.approx(scale)
        torch.testing.assert_close(delta.rows(0, 6), torch.full((6, 4), 2 * scale, dtype=torch.float64))
    targets = {"block.to_q": torch.nn.Linear(4, 6), "block.to_k": torch.nn.Linear(4, 6)}
    with closing(
        LoadedAdapter(
            path,
            AdapterConfig(rank=2, alpha=7.0),
            targets,
            family="qwen-image",
            external_prefixes={k: k for k in targets},
        )
    ) as loaded:
        assert len(loaded.branches) == 1
        torch.testing.assert_close(loaded.branches[0].delta(), torch.full((6, 4), 2 * scale))


@pytest.mark.parametrize("error", ["missing", "independent", "unknown"])
def test_incomplete_or_incompatible_fused_peft_rejected(tmp_path, error):
    path = tmp_path / "invalid.safetensors"
    state = {
        f"transformer.layers.0.attention.to_{axis}.lora_{side}.weight": torch.ones(*shape)
        for axis in "qkv"
        for side, shape in (("A", (2, 4)), ("B", (4, 2)))
    }
    if error == "missing":
        state.popitem()
    elif error == "independent":
        state["transformer.layers.0.attention.to_q.lora_A.weight"].zero_()
    else:
        state["unknown"] = torch.ones(1)
    save_tensors(state, path)
    key = "layers.0.attention.qkv"
    with pytest.raises(ValueError):
        LoadedAdapter(
            path,
            AdapterConfig(rank=2, alpha=2.0),
            {key: torch.nn.Linear(4, 12)},
            family="ideogram4-6",
            external_prefixes={key: key},
        )


def test_flux_single_stream_scope_preserves_mlp_rows_after_save(tmp_path):
    projection = torch.nn.Linear(4, 20)
    key = "single_blocks.0.linear1"
    targets = {key: projection}
    config = AdapterConfig(rank=2, alpha=3.0)
    with closing(
        ParameterInstallation(projection, adapter=config, targets=targets, flux_attention_only=True)
    ) as installation:
        optimizer = torch.optim.AdamW(installation.branches.parameters(), lr=0.01)
        for _ in range(2):
            optimizer.zero_grad()
            projection(torch.randn(3, 4)).sum().backward()
            optimizer.step()
        path = tmp_path / "flux.safetensors"
        publish_adapter(
            path,
            branches=installation.branches,
            target_names=(key,),
            adapter=config,
            base_model="flux",
            module_identifier="networks.lora_flux",
            dtype=torch.float32,
            adapter_format="diffusers",
            family="flux",
        )
    with closing(LoadedAdapter(path, config, targets, external_prefixes={key: key}, family="flux")) as loaded:
        delta = loaded.branches[0].delta()
        assert delta[:12].count_nonzero() and not delta[12:].count_nonzero()
