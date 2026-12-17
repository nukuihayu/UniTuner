"""Load local Ideogram 4.6 transformer and autoencoder safetensors."""

from collections.abc import Mapping
from pathlib import Path

import torch

from unituner.artifacts.tensors import save_tensors
from unituner.models.components.state_loading import load_model_state
from unituner.models.components.transformer_artifacts import transformer_metadata, transformer_tensors
from unituner.models.components.vae_loading import flux_vae_tensors, load_vae_state
from unituner.models.flux2.config.vae import Flux2VAEConfig
from unituner.models.ideogram46.transformer import Ideogram46Config, Ideogram46Transformer
from unituner.models.ideogram46.vae import Ideogram46VAE

_CPU = torch.device("cpu")
_KEY = "unituner.ideogram46.config"


def load_ideogram46_vae(path: Path, *, device: torch.device) -> Ideogram46VAE:
    embedded = transformer_metadata(path).get("unituner.flux2.vae_config")
    config = Flux2VAEConfig.model_validate_json(embedded) if embedded else Flux2VAEConfig()
    if config.latent_channels != 32 or config.spatial_factor != 16:
        raise ValueError("Ideogram requires a stride-8 VAE with 32 raw channels")
    with torch.device("meta"):
        vae = Ideogram46VAE(config)
    tensors, _ = flux_vae_tensors(path, stages=4, source_format="auto", prefix="", label="Ideogram 4.6 VAE")
    tensors.setdefault("bn.num_batches_tracked", torch.tensor(0))
    load_vae_state(vae, tensors, device=device, label="Ideogram 4.6 VAE")
    return vae


def save_ideogram46(
    model: Ideogram46Transformer,
    path: Path,
    *,
    metadata: Mapping[str, str] | None = None,
    dtype: torch.dtype | None = None,
) -> None:
    save_tensors(
        model.state_dict(), path, dtype=dtype, metadata={**(metadata or {}), _KEY: model.config.model_dump_json()}
    )


def load_ideogram46(
    path: Path,
    *,
    variant: str = "dev",
    device: torch.device = _CPU,
    dtype: torch.dtype = torch.float32,
    preserve_quantization_sources: bool = False,
) -> Ideogram46Transformer:
    if variant != "dev":
        raise ValueError("Ideogram 4.6 requires dev weights")
    embedded = transformer_metadata(path).get(_KEY)
    config = Ideogram46Config.model_validate_json(embedded) if embedded else Ideogram46Config()
    with torch.device("meta"):
        model = Ideogram46Transformer(config)
    tensors = transformer_tensors(path)
    for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
        if tensors and all(k.startswith(prefix) for k in tensors):
            tensors = {k.removeprefix(prefix): v for k, v in tensors.items()}
            break
    for i in range(config.num_layers):
        base = f"layers.{i}.attention."
        keys = [base + f"to_{axis}.weight" for axis in "qkv"]
        if any(k in tensors for k in keys):
            if base + "qkv.weight" in tensors or not all(
                k in tensors and tensors[k].shape == (config.emb_dim, config.emb_dim) for k in keys
            ):
                raise ValueError(f"Invalid split projections for {base}")
            tensors[base + "qkv.weight"] = torch.cat([tensors.pop(k) for k in keys])
        if base + "to_out.0.weight" in tensors:
            if base + "o.weight" in tensors:
                raise ValueError(f"Duplicate output projection for {base}")
            tensors[base + "o.weight"] = tensors.pop(base + "to_out.0.weight")
    load_model_state(
        model,
        tensors,
        device=device,
        dtype=dtype,
        label="Ideogram 4.6",
        quantization_family="ideogram4-6" if preserve_quantization_sources else None,
    )
    return model
