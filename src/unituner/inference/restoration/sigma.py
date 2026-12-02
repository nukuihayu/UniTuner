"""Resolve one-step sigma from matching model, adapter and encoder artifacts."""

import math
from pathlib import Path

from unituner.artifacts.tensors import TensorReader, resolve_shards
from unituner.config.restoration_inference import RestorationInferenceConfig


def restoration_sigma(config: RestorationInferenceConfig) -> float:
    paths = [config.model.weights]
    if config.adapter is not None:
        paths.append(config.adapter.weights)
    if config.encoder_weights is not None:
        paths.append(config.encoder_weights)
    head_path = config.pixelhead_weights if config.uses_pixelhead else None
    if head_path is not None:
        paths.append(head_path)
    if config.vae_srcnet_weights is not None:
        paths.append(config.vae_srcnet_weights)
    recorded = []
    joint: dict[str, tuple[str | None, str | None]] = {}
    for path in dict.fromkeys(paths):
        for shard in resolve_shards(Path(path)):
            with TensorReader(shard) as reader:
                metadata = reader.metadata()
            if metadata.get("unituner.restoration.pixelhead_joint") == "dit-adapter":
                identity = (metadata.get("unituner.analysis.identity"), metadata.get("unituner.analysis.step"))
                if None in identity or joint.setdefault(path, identity) != identity:
                    raise ValueError("Invalid joint PixelHead/DiT adapter checkpoint metadata")
            value = metadata.get("unituner.restoration.sigma")
            if value is not None:
                try:
                    sigma = float(value)
                except ValueError as error:
                    raise ValueError("Restoration artifact has invalid sigma metadata") from error
                if not math.isfinite(sigma) or not 0 < sigma < 1:
                    raise ValueError("Restoration artifact sigma must be finite and strictly inside (0,1)")
                recorded.append(sigma)
    if head_path is not None and head_path in joint:
        adapter_path = None if config.adapter is None else config.adapter.weights
        if adapter_path is None or joint.get(adapter_path) != joint[head_path]:
            raise ValueError("Joint PixelHead inference requires its matching DiT adapter from the same update")
    if recorded and any(value != recorded[0] for value in recorded):
        raise ValueError("Restoration model/adapter/encoder artifacts record conflicting sigma values")
    if config.sigma is not None:
        if recorded and config.sigma != recorded[0]:
            raise ValueError("Explicit restoration sigma differs from the trained artifact")
        return config.sigma
    return recorded[0] if recorded else 0.244
