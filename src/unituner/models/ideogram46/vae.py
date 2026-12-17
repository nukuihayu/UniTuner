"""Use the native FLUX.2 convolution stack with Ideogram patch order and fixed statistics."""

from torch import Tensor

from unituner.models.flux2.vae import Flux2VAE
from unituner.models.ideogram46.latent_norm import get_latent_norm


class Ideogram46VAE(Flux2VAE):
    def normalize(self, latents: Tensor) -> Tensor:
        self._validate(latents, 128)
        shift, scale = (v.to(latents.device).view(1, 128, 1, 1) for v in get_latent_norm())
        packed = latents.unflatten(1, (32, 4)).transpose(1, 2).flatten(1, 2)
        return (packed.float() - shift) / scale

    def denormalize(self, latents: Tensor) -> Tensor:
        self._validate(latents, 128)
        shift, scale = (v.to(latents.device).view(1, 128, 1, 1) for v in get_latent_norm())
        packed = latents.float() * scale + shift
        return packed.unflatten(1, (4, 32)).transpose(1, 2).flatten(1, 2)
