# Adapted from ideogram-oss/ideogram4.6 (8d4685d), Apache-2.0, see LICENSE.md.
"""Ideogram 4.6 dev transformer backbone.

The transformer consumes Qwen3-VL embeddings, latent encoded reference images, and
flow-matching noise tokens to produce velocity predictions on image latents.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict

from unituner.models.catalog import ModelFamily

QWEN_LAYERS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)


class Ideogram46Config(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    variant: Literal["dev"] = "dev"
    emb_dim: int = 4608
    num_layers: int = 34
    num_heads: int = 18
    intermediate_size: int = 12288
    adaln_dim: int = 512

    # Latent dimension after patchification: ae_channels (32) * patch_size**2 (4) = 128.
    in_channels: int = 128

    ref_in_channels: int = 512

    # Hidden size of Qwen3-VL-8B-Instruct multiplied by the number of layers we extract
    # Qwen3-VL hidden size = 4096
    llm_features_dim: int = 4096 * len(QWEN_LAYERS)

    rope_theta: int = 5_000_000
    mrope_section: tuple[int, ...] = (24, 20, 20)

    norm_eps: float = 1e-5


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: (B, num_heads, L, head_dim); cos/sin: (B, L, head_dim).
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


class Ideogram46MRoPE(nn.Module):
    def __init__(self, head_dim: int, base: int, mrope_section: tuple[int, ...]):
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self.mrope_section = mrope_section

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep the large 65536 image offset and frequencies in FP32 under autocast.
        freq = 1.0 / (
            self.base
            ** (torch.arange(0, self.head_dim, 2, device=position_ids.device, dtype=torch.float32) / self.head_dim)
        )
        freqs = position_ids.permute(2, 0, 1).float().unsqueeze(-1) * freq
        # interleaved mrope: pull H freqs into idx 1 mod 3, W freqs into idx 2 mod 3.
        freqs_t = freqs[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            length = self.mrope_section[axis] * 3
            idx = torch.arange(offset, length, 3, device=freqs_t.device)
            freqs_t[..., idx] = freqs[axis][..., idx]

        emb = torch.cat((freqs_t, freqs_t), dim=-1)
        return emb.cos(), emb.sin()


class Ideogram46RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, self.weight.shape, self.weight.to(x.dtype), self.eps)


class Ideogram46Attention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, eps: float = 1e-5) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.norm_q = Ideogram46RMSNorm(self.head_dim, eps=eps)
        self.norm_k = Ideogram46RMSNorm(self.head_dim, eps=eps)
        self.o = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        key_mask: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        qkv = self.qkv(x)
        qkv = qkv.view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)

        q = self.norm_q(q)
        k = self.norm_k(k)

        # SDPA expects (B, num_heads, L, head_dim).
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, self.hidden_size)
        return self.o(out)


class Ideogram46MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Ideogram46TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        norm_eps: float,
        adaln_dim: int,
    ) -> None:
        super().__init__()
        self.attention = Ideogram46Attention(hidden_size, num_heads, eps=1e-5)
        self.feed_forward = Ideogram46MLP(hidden_size, intermediate_size)

        self.attention_norm1 = Ideogram46RMSNorm(hidden_size, eps=norm_eps)
        self.ffn_norm1 = Ideogram46RMSNorm(hidden_size, eps=norm_eps)
        self.attention_norm2 = Ideogram46RMSNorm(hidden_size, eps=norm_eps)
        self.ffn_norm2 = Ideogram46RMSNorm(hidden_size, eps=norm_eps)

        self.adaln_modulation = nn.Linear(adaln_dim, 4 * hidden_size, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        key_mask: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        adaln_input: torch.Tensor,
    ) -> torch.Tensor:
        mod = self.adaln_modulation(adaln_input)
        scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=-1)
        gate_msa = torch.tanh(gate_msa)
        gate_mlp = torch.tanh(gate_mlp)
        scale_msa = 1.0 + scale_msa
        scale_mlp = 1.0 + scale_mlp

        attn_out = self.attention(
            self.attention_norm1(x) * scale_msa,
            key_mask=key_mask,
            cos=cos,
            sin=sin,
        )
        x = x + gate_msa * self.attention_norm2(attn_out)
        x = x + gate_mlp * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * scale_mlp))
        return x


def _sinusoidal_embedding(t: torch.Tensor, dim: int, scale: float = 1e4) -> torch.Tensor:
    t = t.to(torch.float32)
    half = dim // 2
    step = math.log(scale) / (half - 1)
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -step)
    emb = t.unsqueeze(-1) * freq
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class Ideogram46EmbedScalar(nn.Module):
    def __init__(self, dim: int, input_range: tuple[float, float]) -> None:
        super().__init__()
        self.dim = dim
        self.range_min, self.range_max = input_range
        assert self.range_max > self.range_min
        self.mlp_in = nn.Linear(dim, dim, bias=True)
        self.mlp_out = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is shape (..., 1) or (...,) holding a scalar per token.
        x = x.to(torch.float32)
        scaled = 1e4 * (x - self.range_min) / (self.range_max - self.range_min)
        emb = _sinusoidal_embedding(scaled, self.dim)
        emb = emb.to(getattr(self.mlp_in, "compute_dtype", None) or self.mlp_in.weight.dtype)
        emb = F.silu(self.mlp_in(emb))
        return self.mlp_out(emb)


class Ideogram46FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int, adaln_dim: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaln_modulation = nn.Linear(adaln_dim, hidden_size, bias=True)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        scale = 1.0 + self.adaln_modulation(F.silu(c))
        return self.linear(self.norm_final(x) * scale)


class Ideogram46Transformer(nn.Module):
    """Ideogram 4.6 dev flow-matching transformer with reference image conditioning.

    Pack separately projected text, clean references and noisy target tokens.
    """

    def __init__(self, config: Ideogram46Config) -> None:
        super().__init__()
        self.config = config
        if min(
            config.num_layers,
            config.num_heads,
            config.emb_dim,
            config.intermediate_size,
            config.adaln_dim,
            config.llm_features_dim,
        ) <= 0 or config.emb_dim % (2 * config.num_heads):
            raise ValueError("Ideogram requires positive dimensions and even attention head width")
        head_dim = config.emb_dim // config.num_heads
        if (
            len(config.mrope_section) != 3
            or min(config.mrope_section) < 0
            or max(config.mrope_section[1:]) * 3 > head_dim // 2
        ):
            raise ValueError("Invalid Ideogram rotary sections")
        if config.in_channels % 4 or config.ref_in_channels != config.in_channels * 4:
            raise ValueError("Invalid 2x2 and 4x4 patch widths")

        self.input_proj = nn.Linear(config.in_channels, config.emb_dim, bias=True)
        self.ref_latent_proj = nn.Linear(config.ref_in_channels, config.emb_dim, bias=True)
        self.llm_cond_norm = Ideogram46RMSNorm(config.llm_features_dim, eps=1e-6)
        self.llm_cond_proj = nn.Linear(config.llm_features_dim, config.emb_dim, bias=True)
        self.t_embedding = Ideogram46EmbedScalar(config.emb_dim, input_range=(0.0, 1.0))
        self.adaln_proj = nn.Linear(config.emb_dim, config.adaln_dim, bias=True)

        self.embed_image_indicator = nn.Embedding(2, config.emb_dim)
        self.reference_latent_indicator = nn.Embedding(2, config.emb_dim)

        self.rotary_emb = Ideogram46MRoPE(
            head_dim=head_dim,
            base=config.rope_theta,
            mrope_section=config.mrope_section,
        )

        self.layers = nn.ModuleList(
            [
                Ideogram46TransformerBlock(
                    hidden_size=config.emb_dim,
                    intermediate_size=config.intermediate_size,
                    num_heads=config.num_heads,
                    norm_eps=config.norm_eps,
                    adaln_dim=config.adaln_dim,
                )
                for _ in range(config.num_layers)
            ]
        )

        self.final_layer = Ideogram46FinalLayer(
            hidden_size=config.emb_dim,
            out_channels=config.in_channels,
            adaln_dim=config.adaln_dim,
        )

    family = ModelFamily.IDEOGRAM46

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        captions: torch.Tensor,
        mask: torch.Tensor | None = None,
        references: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        """Project each modality separately to avoid image-length 53248-wide padding."""
        batch, channels, height, width = x.shape
        if (
            channels != self.config.in_channels
            or captions.ndim != 3
            or captions.shape[0] != batch
            or captions.shape[-1] != self.config.llm_features_dim
            or not 0 < captions.shape[1] <= 2048
        ):
            raise ValueError("Invalid Ideogram latent or caption geometry")
        if mask is not None and (mask.shape != captions.shape[:2] or mask.dtype != torch.bool):
            raise ValueError("Expected boolean BL caption mask")
        dtype = self.embed_image_indicator.weight.dtype
        text = self.llm_cond_proj(self.llm_cond_norm(captions.to(dtype)))
        image = self.input_proj(x.flatten(2).transpose(1, 2).to(dtype))
        flags = self.embed_image_indicator.weight
        ref_flags = self.reference_latent_indicator.weight
        parts = [text + flags[0] + ref_flags[0]]
        ids = torch.arange(text.shape[1], device=x.device).expand(batch, -1)
        if mask is not None:
            ids = (mask.long().cumsum(1) - 1).clamp_min(0)
        positions = [ids.unsqueeze(-1).expand(-1, -1, 3)]
        start = mask.sum(1)[:, None, None] if mask is not None else text.shape[1]
        count = 0
        for ref in references:
            if ref.ndim != 4 or ref.shape[:2] != (batch, channels) or ref.shape[2] % 2 or ref.shape[3] % 2:
                raise ValueError("Reference images require pixel dimensions divisible by 32")
            rh, rw = ref.shape[2] // 2, ref.shape[3] // 2
            count += rh * rw
            if count > 20480:
                raise ValueError("Too many Ideogram reference tokens")
            # [patch_y,patch_x,C] 2x2 cache cells -> 4x4 reference patches.
            tokens = (
                ref.reshape(batch, 2, 2, -1, rh, 2, rw, 2).permute(0, 4, 6, 5, 1, 7, 2, 3).reshape(batch, rh * rw, -1)
            )
            parts.append(self.ref_latent_proj(tokens.to(dtype)) + flags[0] + ref_flags[1])
            positions.append(_grid(ref, rh, rw) + start)
            start = start + max(rh, rw) + 1
        parts.append(image + flags[1] + ref_flags[0])
        positions.append(_grid(x, height, width) + 65536)
        h = torch.cat(parts, dim=1)
        cos, sin = self.rotary_emb(torch.cat(positions, dim=1))
        cos, sin = cos.to(image.dtype), sin.to(image.dtype)
        key_mask = None if mask is None else F.pad(mask, (0, count + height * width), value=True)[:, None, None, :]
        cond = F.silu(self.adaln_proj(self.t_embedding(t.to(dtype)))).unsqueeze(1)
        for layer in self.layers:
            h = layer(h, key_mask, cos, sin, cond)
        out = self.final_layer(h[:, -height * width :], cond)
        return out.transpose(1, 2).reshape_as(x).float()


def _grid(x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    rows, cols = torch.meshgrid(
        torch.arange(height, device=x.device), torch.arange(width, device=x.device), indexing="ij"
    )
    return torch.stack((torch.zeros_like(rows), rows, cols), dim=-1).reshape(1, -1, 3).expand(x.shape[0], -1, -1)


def adapter_projections(model: Ideogram46Transformer) -> dict[str, nn.Linear]:
    return {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, nn.Linear)
        and name.startswith("layers.")
        and name.endswith((".qkv", ".o", ".w1", ".w2", ".w3"))
    }
