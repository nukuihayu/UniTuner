"""Read component-specific PEFT scaling shared by analysis and inference."""

import json
import math
import re
from collections.abc import Mapping


def peft_lora_scale(header: Mapping[str, str], name: str, rank: int) -> float:
    metadata = json.loads(header.get("lora_adapter_metadata", "{}"))
    local = name.split("/", 1)[-1]
    component, _, layer = local.partition(".")
    config = {
        key.removeprefix(component + "."): value for key, value in metadata.items() if key.startswith(component + ".")
    }
    if not config:
        config, layer = metadata, local
    if config.get("use_dora"):
        raise ValueError("DoRA updates require magnitude/base-weight normalization; vanilla LoRA is unavailable")
    alpha = config.get("lora_alpha", header.get("network_alpha", rank))
    patterns = dict.fromkeys([*config.get("rank_pattern", {}), *config.get("alpha_pattern", {})])
    match = next((pattern for pattern in patterns if re.match(rf"(.*\.)?({pattern})$", layer)), None)
    alpha = config.get("alpha_pattern", {}).get(match, alpha)
    return float(alpha) / (math.sqrt(rank) if config.get("use_rslora") else rank)
