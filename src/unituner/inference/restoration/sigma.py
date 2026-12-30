"""Resolve one-step sigma from matching model, adapter and encoder artifacts."""

import math
from pathlib import Path

from unituner.artifacts.tensors import TensorReader, resolve_shards, weight_artifact_sha256
from unituner.config.restoration_inference import RestorationInferenceConfig


def restoration_sigma(config: RestorationInferenceConfig) -> float:
    paths = [config.model.weights]
    if config.adapter is not None:
        paths.append(config.adapter.weights)
    if config.encoder_weights is not None:
        paths.append(config.encoder_weights)
    recorded = []
    head_digest = None
    for path in paths:
        for shard in resolve_shards(Path(path)):
            with TensorReader(shard) as reader:
                metadata = reader.metadata()
                value = metadata.get("unituner.restoration.sigma")
                expected = metadata.get("unituner.restoration.pixel_head_sha256")
            if expected is not None:
                if not config.pixel_head_weights:
                    raise ValueError("This restoration artifact requires pixel_head_weights")
                if head_digest is None:
                    head_digest = weight_artifact_sha256(Path(config.pixel_head_weights))
                if head_digest != expected:
                    raise ValueError("PixelHead weights differ from the trained artifact")
            if value is not None:
                try:
                    sigma = float(value)
                except ValueError as error:
                    raise ValueError("Restoration artifact has invalid sigma metadata") from error
                if not math.isfinite(sigma) or not 0 < sigma < 1:
                    raise ValueError("Restoration artifact sigma must be finite and strictly inside (0,1)")
                recorded.append(sigma)
    if recorded and any(value != recorded[0] for value in recorded):
        raise ValueError("Restoration model/adapter/encoder artifacts record conflicting sigma values")
    if config.sigma is not None:
        if recorded and config.sigma != recorded[0]:
            raise ValueError("Explicit restoration sigma differs from the trained artifact")
        return config.sigma
    if recorded:
        return recorded[0]
    return 0.001 if config.pixel_head_weights else 0.244
