"""Paired RGB restoration with a five-scale NAF encoder-decoder."""

from itertools import pairwise
from pathlib import Path

import torch
from torch import Tensor, nn

from unituner.artifacts.tensors import TensorReader
from unituner.config.restoration_inference import RestorationInferenceConfig
from unituner.data.media.image import save_image
from unituner.data.media.restoration import read_restoration_image
from unituner.execution.runtime import runtime_scope
from unituner.logging import publish_result


def _gate(x: Tensor) -> Tensor:
    left, right = x.chunk(2, dim=1)
    return left * right


class NAFBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.expand = nn.Conv2d(width, width * 2, 1)
        self.spatial = nn.Conv2d(width * 2, width * 2, 3, padding=1, groups=width * 2)
        self.attention = nn.Conv2d(width, width, 1)
        self.project = nn.Conv2d(width, width, 1)
        self.norm2 = nn.LayerNorm(width)
        self.ffn_expand = nn.Conv2d(width, width * 2, 1)
        self.ffn_project = nn.Conv2d(width, width, 1)
        self.beta = nn.Parameter(torch.zeros(1, width, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, width, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        features = self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        features = _gate(self.spatial(self.expand(features)))
        features = self.project(features * self.attention(features.mean(dim=(2, 3), keepdim=True)))
        x = x + features * self.beta
        features = self.norm2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return x + self.ffn_project(_gate(self.ffn_expand(features))) * self.gamma


def _blocks(width: int, count: int) -> nn.Sequential:
    return nn.Sequential(*(NAFBlock(width) for _ in range(count)))


def _up(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(in_channels, 4 * out_channels, 1, bias=False), nn.PixelShuffle(2))


class SRCNet(nn.Module):
    """Predict an RGB correction from aligned base and LQ images in [-1, 1]."""

    alignment = 16

    def __init__(self) -> None:
        super().__init__()
        widths = (64, 128, 256, 512, 1024)
        pairs = tuple(pairwise(widths))
        # Concatenated kernels implement Conv(base) + Conv(lq) with one full-resolution output.
        self.stem = nn.Conv2d(6, widths[0], 3, padding=1)
        self.encoders = nn.ModuleList(
            _blocks(width, depth) for width, depth in zip(widths[:-1], (2, 2, 4, 8), strict=True)
        )
        self.down = nn.ModuleList(nn.Conv2d(fine, coarse, 2, stride=2) for fine, coarse in pairs)
        self.middle = _blocks(widths[-1], 12)
        self.up = nn.ModuleList(_up(coarse, fine) for fine, coarse in reversed(pairs))
        self.decoders = nn.ModuleList(_blocks(width, 2) for width in reversed(widths[:-1]))
        self.head = nn.Conv2d(widths[0], 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, base: Tensor, lq: Tensor) -> Tensor:
        if base.ndim != 4 or base.shape[1] != 3 or base.shape != lq.shape:
            raise ValueError("SRCnet requires same-size NCHW RGB inputs")
        height, width = base.shape[-2:]
        if min(height, width) < self.alignment or height % self.alignment or width % self.alignment:
            raise ValueError("SRCnet input dimensions must be positive multiples of 16")
        x = self.stem(torch.cat((base, lq), dim=1))
        skips = []
        for encoder, down in zip(self.encoders, self.down, strict=True):
            x = encoder(x)
            skips.append(x)
            x = down(x)
        x = self.middle(x)
        for up, decoder in zip(self.up, self.decoders, strict=True):
            x = decoder(up(x) + skips.pop())
        return base + self.head(x)


def load_srcnet(path: Path, *, device: torch.device) -> SRCNet:
    model = SRCNet()
    with TensorReader(path) as reader:
        state = {key: reader.read(key) for key in reader.keys()}
    stem = state.get("stem.weight")
    if stem is not None and stem.shape in ((64, 6, 4, 4), (64, 96, 1, 1)):
        raise ValueError("The quarter-resolution SRCnet checkpoint requires the previous architecture")
    model.load_state_dict(state, strict=True)
    return model.to(device=device, memory_format=torch.channels_last).eval().requires_grad_(False)


@runtime_scope
@torch.inference_mode()
def restore(config: RestorationInferenceConfig, *, device: str) -> int:
    if config.base_image is None:
        raise ValueError("SRCnet requires base_image")
    lq, size = read_restoration_image(Path(config.input), granularity=SRCNet.alignment)
    base, base_size = read_restoration_image(Path(config.base_image), granularity=SRCNet.alignment)
    if size != base_size:
        raise ValueError("SRCnet requires spatially aligned LQ and base images of the same size")
    if config.resolution is not None and size != (config.resolution, config.resolution):
        raise ValueError("Image dimensions do not match the configured resolution")
    selected = torch.device(device)
    model = load_srcnet(Path(config.model.weights), device=selected)
    base = base.unsqueeze(0).to(device=selected, memory_format=torch.channels_last)
    lq = lq.unsqueeze(0).to(device=selected, memory_format=torch.channels_last)
    width, height = size
    save_image(model(base, lq)[0, :, :height, :width].cpu(), Path(config.output))
    publish_result(
        {"restored": True, "width": width, "height": height},
        stage="restore",
        message=f"Saved SRCnet restoration, {width}x{height}: {config.output}",
    )
    return 0
