"""Select SimpleTuner-style LoRA targets in native projection order."""

from collections.abc import Mapping

from torch import nn

# Native names corresponding to the default suffixes in SimpleTuner 5fad66e8.
# A fused projection owns one adapter. FLUX single linear1 also owns MLP rows.
_SUFFIXES = {
    "flux": (".img_attn.qkv", ".img_attn.proj", ".linear1"),
    "flux2": (".img_attn.qkv", ".img_attn.proj", ".linear1"),
    "flux3": (".q_proj", ".k_proj", ".v_proj", ".attn_out"),
    "moss-image": (
        ".proj.q",
        ".proj.k",
        ".proj.v",
        ".proj.o",
        ".qkv",
        "text_embedder.blocks.0.proj",
        "text_embedder.blocks.1.proj",
    ),
    "ideogram4-6": (".attention.qkv", ".attention.o", ".feed_forward.w1", ".feed_forward.w2", ".feed_forward.w3"),
    "z-image": (".attention.to_q", ".attention.to_k", ".attention.to_v", ".attention.to_out.0"),
    "qwen-image": (".attn.to_q", ".attn.to_k", ".attn.to_v", ".attn.to_out.0"),
    "qwen-image-2-1": (".attn.to_q", ".attn.to_k", ".attn.to_v", ".attn.to_out.0"),
    "krea2": (".attn.wq", ".attn.wk", ".attn.wv", ".attn.wo"),
    "wan": (
        ".self_attn.q",
        ".self_attn.k",
        ".self_attn.v",
        ".self_attn.o",
        ".cross_attn.q",
        ".cross_attn.k",
        ".cross_attn.v",
        ".cross_attn.o",
    ),
    "minimax-h3": (".attn.qkv_proj", ".attn.out_proj"),
    "minimax-h3-image": (".attn.qkv_proj", ".attn.out_proj"),
}


def training_targets(family: str, scope: str, targets: Mapping[str, nn.Linear]) -> dict[str, nn.Linear]:
    """Apply the scope before user globs, leaving inference inventories intact."""
    if scope == "native":
        return dict(targets)
    if scope != "simpletuner" or family not in _SUFFIXES:
        raise ValueError(f"Unsupported adapter scope {scope} for {family}")
    selected = {name: layer for name, layer in targets.items() if name.endswith(_SUFFIXES[family])}
    if not selected:
        raise ValueError(f"No {family} projections match SimpleTuner scope")
    return selected
