"""Encode native image/text caches with explicit content and preprocessing identities."""

import hashlib
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from torch import Tensor
from transformers import __version__ as transformers_version

from unituner.artifacts.hashing import canonical_sha256, file_sha256
from unituner.config.dataset_inputs import DatasetInputConfig
from unituner.data.cache.feature_encoding import RepaCacheWriter
from unituner.data.cache.schema import CacheIdentity
from unituner.data.cache.storage import (
    CacheEntry,
    LatentManifest,
    load_latent_manifest,
    save_latent_manifest,
    save_latent_record,
)
from unituner.data.media.augmentation import flip_identity, sample_horizontal_flip
from unituner.data.media.buckets import ImageBuckets
from unituner.data.media.image import discover_images, index_conditions, read_image
from unituner.models.components.conditioning import Caption
from unituner.models.components.text_loading import text_execution, validate_cache_text
from unituner.models.flux.conditioning import pack_fill_mask
from unituner.models.flux.data.encoding import encode_latents
from unituner.models.flux.data.media import read_fill_condition
from unituner.models.flux.text.encoder import FluxTextEncoder
from unituner.models.flux.vae import FluxVAE
from unituner.models.flux2.text.encoder import Flux2TextEncoder
from unituner.models.flux2.vae import Flux2VAE
from unituner.models.flux3.text.encoder import Flux3TextEncoder
from unituner.models.ideogram46.text import Ideogram46TextEncoder
from unituner.models.ideogram46.vae import Ideogram46VAE
from unituner.models.moss_image.text.encoder import MossImageTextEncoder
from unituner.models.z_image.text.encoder import ZImageTextEncoder
from unituner.models.z_image.vae import ZImageVAE
from unituner.progress import progress


def _klein_mean(vae: Flux2VAE, pixels: Tensor) -> Tensor:
    """Encode packed FLUX.2 latents."""
    return vae.encode(pixels)[0]


def _cache_z_image_batch(
    items: list[tuple[Path, tuple[int, int], str, CacheIdentity, bool]],
    destination: Path,
    vae: ZImageVAE,
    text: ZImageTextEncoder,
    reusable: dict[str, CacheEntry],
    repa: RepaCacheWriter | None,
) -> list[CacheEntry]:
    """Encode a stable batch, retaining per-image records and native caption masks."""
    sources = [identity.source_sha256 for _, _, _, identity, _ in items]
    identities = [
        identity.model_copy(
            update={"transform_sha256": canonical_sha256({"item": identity.transform_sha256, "batch_sources": sources})}
        )
        for _, _, _, identity, _ in items
    ]
    cached = [reusable.get(identity.digest() + ".safetensors") for identity in identities]
    if all(entry is not None for entry in cached):
        entries = [entry for entry in cached if entry is not None]
        if repa is not None:
            for entry, (path, resolution, _, _, flip) in zip(entries, items, strict=True):
                repa.publish_normalized(entry, read_image(path, resolution, flip_x=flip).unsqueeze(1))
        return entries
    # Encode the complete original batch even on partial reuse: changing peers
    # can change kernel rounding, so retries must retain the same inputs/order.
    pixels = torch.stack([read_image(path, resolution, flip_x=flip) for path, resolution, _, _, flip in items]).to(
        next(vae.parameters()).device
    )
    with ExitStack() as stack:
        for device_type in {pixels.device.type, next(text.model.parameters()).device.type}:
            stack.enter_context(torch.autocast(device_type, enabled=False))
        latents = vae.normalize(vae.encode(pixels).mean)
        captions = text.encode([prompt for _, _, prompt, _, _ in items])
    entries = []
    for index, identity in enumerate(identities):
        features = captions.features[index]
        if captions.mask is not None:
            features = features[captions.mask[index]]
        entry = cached[index]
        if entry is None:
            entry = save_latent_record(destination, identity, latents[index], features.float())
        entries.append(entry)
        if repa is not None:
            repa.publish_normalized(entry, pixels[index].unsqueeze(1))
    return entries


def _ideogram_pair_bucket(buckets: ImageBuckets, target: Path, reference: Path) -> tuple[int, int] | None:
    """Share one crop grid for proportional pairs, retaining independent grids for unrelated aspects."""
    with Image.open(target) as a, Image.open(reference) as b:
        w, h = a.size
        rw, rh = b.size
    # Allow one pixel of rounding when the pair was exported at different scales.
    if abs(w * rh - rw * h) > max(w, h, rw, rh):
        return None
    if buckets.no_upscale and rw * rh < w * h:
        return buckets.select((rw, rh))
    return buckets.select((w, h))


@torch.no_grad()
def cache_images(
    source: Path,
    destination: Path,
    vae: ZImageVAE | Flux2VAE | FluxVAE,
    text: ZImageTextEncoder
    | MossImageTextEncoder
    | FluxTextEncoder
    | Flux2TextEncoder
    | Flux3TextEncoder
    | Ideogram46TextEncoder,
    *,
    resolution: tuple[int, int],
    buckets: ImageBuckets | None = None,
    encoder_sha256: str,
    variant: str | None = None,
    data: DatasetInputConfig | None = None,
    version: str | None = None,
    kind: Literal["image", "restoration"] = "image",
    seed: int = 42,
    repa: RepaCacheWriter | None = None,
    batch_size: int = 1,
) -> LatentManifest:
    """Encode ordered images and optional UTF-8 .txt sidecars into native caches.

    Use model-native normalization and text semantics; Flux preserves all T5
    padding and CLIP pooled features. FLUX3 retains encoder padding and ordered
    clean reference means rounded to BF16 then stored as FP32. Flux posterior
    uses image-content-seeded draws from the run seed; other families use posterior
    mean. Caller supplies
    owned frozen eval encoders and a
    digest covering both artifacts. Publish the manifest only after all records
    succeed. Old manifests survive failures; newly completed records are reusable.
    This eager FP32 producer does not alter global RNG or encoder modes.
    """
    moss, flux, flux3 = (
        isinstance(text, MossImageTextEncoder),
        isinstance(text, FluxTextEncoder),
        isinstance(text, Flux3TextEncoder),
    )
    ideogram = isinstance(text, Ideogram46TextEncoder)
    if ideogram != isinstance(vae, Ideogram46VAE):
        raise ValueError("Ideogram 4.6 requires matching text and VAE providers")
    flux2 = isinstance(text, Flux2TextEncoder)
    if isinstance(vae, Flux2VAE) != (moss or flux2 or flux3 or ideogram) or isinstance(vae, FluxVAE) != flux:
        raise ValueError("Cache vae/text families must match")
    family = (
        "ideogram4-6"
        if ideogram
        else "flux2"
        if flux2
        else "flux3"
        if flux3
        else "flux"
        if flux
        else "moss-image"
        if moss
        else "z-image"
    )
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Cache batch_size must be a positive integer")
    if batch_size > 1 and (not isinstance(text, ZImageTextEncoder) or not isinstance(vae, ZImageVAE)):
        raise ValueError("Batched caching currently supports Z-Image only")
    if flux2:
        if variant not in ("base", "distilled") or version not in ("dev", "klein-4b", "klein-9b"):
            raise ValueError("FLUX.2 cache requires explicit version and base/distilled variant")
        if (
            not isinstance(text, Flux2TextEncoder)
            or version != text.version
            or (version == "dev" and variant != "distilled")
        ):
            raise ValueError("FLUX.2 cache version/variant differs from text or published topology")
    elif version is not None:
        raise ValueError("FLUX.2 reference/version cache policy requires FLUX.2 text")
    if flux3:
        if variant not in ("base", "distilled"):
            raise ValueError("FLUX3 cache requires explicit base/distilled variant")
    if flux:
        if variant not in ("dev", "kontext", "fill"):
            raise ValueError("Flux cache requires explicit dev/kontext/fill variant")
        if variant != "dev" and not (data and data.reference_sources):
            raise ValueError("Flux Kontext/Fill requires a reference source")
        if variant == "fill" and isinstance(vae, FluxVAE) and vae.config.spatial_factor != 8:
            raise ValueError("Flux Fill requires the native vae spatial factor eight")
    elif variant is not None and not (flux2 or flux3 or (moss and variant == "edit")):
        raise ValueError("Variant cache policy is supported only for Flux")
    data = DatasetInputConfig() if data is None else data
    data.validate_for(family, variant or "base", kind=kind)
    flip_probability = data.horizontal_flip_probability if kind == "image" else 0.0
    posterior = "sample" if flux else "mean"
    moss_edit = moss and variant == "edit"
    files = discover_images(source, caption_extension=None if buckets is None else buckets.required_caption_extension)
    reference_indices = (
        tuple(index_conditions(files, Path(directory)) for directory in data.reference_sources)
        if flux2 or flux3 or ideogram or moss_edit
        else ()
    )
    conditions = index_conditions(files, Path(data.reference_sources[0])) if flux and data.reference_sources else {}
    masks = {} if data.mask_source is None else index_conditions(files, Path(data.mask_source))
    normalization = (
        {"packed": "row-column-channel/2x2", "normalization": "ideogram4-6/shift-scale"}
        if ideogram
        else {
            "packed": "channel-row-column/2x2",
            "normalization": "frozen-checkpoint-BN",
            "epsilon": vae.config.normalization_eps,
        }
        if isinstance(vae, Flux2VAE)
        else {"latent_scale": vae.config.scaling_factor, "latent_shift": vae.config.shift_factor}
    )
    edit_grid = ideogram and bool(reference_indices)
    alignment = 32 if edit_grid else 16
    if min(resolution) < alignment or any(value % alignment for value in resolution):
        raise ValueError(f"Image cache resolution must be at least {alignment} and divisible by {alignment}")
    parameter = next(vae.parameters())
    text_models = (text.t5, text.clip) if isinstance(text, FluxTextEncoder) else (text.model,)
    text_parameters = tuple(next(model.parameters()) for model in text_models)
    for model in text_models:
        validate_cache_text(model)
    if any(module.training for model in (vae, *text_models) for module in model.modules()) or any(
        value.dtype != torch.float32 for value in (parameter,)
    ):
        raise ValueError("Cache encoders must be in eval mode and FP32")
    transform = canonical_sha256(
        {
            **(
                {"text_execution": [text_execution(model) for model in text_models]}
                if any(text_execution(model) for model in text_models)
                else {}
            ),
            **flip_identity(flip_probability, seed),
            "schema": f"{family}/image-text-1",
            **({"batch_size": batch_size} if batch_size > 1 else {}),
            "resolution_width_height": list(resolution),
            "reference_bucket_policy": {
                "geometry": "ideogram-paired-32-v2" if edit_grid else "independent-source-buckets-v1",
                "no_upscale": False if buckets is None else buckets.no_upscale,
                "enabled": False if buckets is None else buckets.enabled,
            },
            "resize": "lanczos/half-up/center-crop",
            "pixels": "RGB/drop-alpha/no-exif/float32/127.5-1",
            "posterior": posterior,
            "posterior_seed": seed if flux else None,
            "posterior_rng": "image-content-local-CPU-target-then-condition" if flux else None,
            "variant": variant,
            "version": version,
            "fill_mask": "nearest/bucket-aligned/white-repaint" if variant == "fill" else None,
            **({"fill_rgb": "drop-alpha-before-resize/shared-mask-geometry-v2"} if variant == "fill" else {}),
            **normalization,
            "text": "Qwen3-VL/13-interleaved/pre-norm"
            if ideogram
            else "Mistral3/system/layers10-20-30/left512"
            if flux2 and version == "dev"
            else "Qwen3/thinking-disabled/layers9-18-27/retained512"
            if flux2
            else "Qwen3-VL/processor-template/eight-layers/retained-padding"
            if flux3
            else "T5/final/unmasked/512+CLIP/ftfy/pooled/77"
            if flux
            else "thinking-enabled/final/unpadded"
            if moss
            else "thinking-enabled/penultimate/right-padding",
            "max_length": 4096 if isinstance(text, Flux3TextEncoder) else 512 if flux2 else text.max_length,
            **(
                {
                    "references": "own-aspect-bucket/alpha-after-resize/no-exif/mean-BF16-roundtrip",
                    "reference_count": len(reference_indices),
                    "text_padding_multiple": 80,
                    "text_layers": [4, 8, 12, 16, 20, 24, 28, 32],
                    "text_output_dtype": "bfloat16",
                }
                if flux3
                else {}
            ),
            **(
                {
                    "references": "own-aspect-bucket/alpha-after-resize/no-exif/mean-BF16-roundtrip",
                    "reference_count": len(reference_indices),
                    "text_layers": [10, 20, 30] if version == "dev" else [9, 18, 27],
                    "text_output_dtype": "float32",
                }
                if flux2
                else {}
            ),
            **(
                {
                    "references": "own-aspect-bucket/mean-FP32",
                    "reference_count": len(reference_indices),
                    "edit_contract": "index_timestep_zero_text_start",
                }
                if moss_edit
                else {}
            ),
            "torch": torch.__version__,
            "transformers": transformers_version,
            "vae_device": str(parameter.device),
            "text_devices": [str(value.device) for value in text_parameters],
            "matmul_precision": torch.get_float32_matmul_precision(),
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_devices": {
                str(device): {
                    "name": torch.cuda.get_device_properties(device).name,
                    "capability": list(torch.cuda.get_device_capability(device)),
                }
                for device in {parameter.device, *(value.device for value in text_parameters)}
                if device.type == "cuda"
            },
        }
    )
    reference_buckets = buckets or ImageBuckets(resolution, alignment=alignment, enabled=False)
    if edit_grid:
        # A reference token spans two target cells along each axis.
        buckets = reference_buckets = replace(reference_buckets, alignment=32)
    previous = load_latent_manifest(destination) if (destination / "manifest.json").exists() else None
    reusable = {} if previous is None else {entry.file: entry for entry in previous.entries}
    entries: list[CacheEntry] = []
    pending: list[tuple[Path, tuple[int, int], str, CacheIdentity, bool]] = []

    def flush() -> None:
        if pending:
            assert isinstance(vae, ZImageVAE) and isinstance(text, ZImageTextEncoder)
            entries.extend(_cache_z_image_batch(pending, destination, vae, text, reusable, repa))
            pending.clear()

    for path in progress(files, f"[cache] {family} images"):
        source_hash = file_sha256(path)
        flip = sample_horizontal_flip(flip_probability, seed, source_hash)
        pair_bucket = None
        if edit_grid and len(reference_indices) == 1:
            pair_bucket = _ideogram_pair_bucket(reference_buckets, path, reference_indices[0][path.stem])
        resolution = pair_bucket or (resolution if buckets is None else buckets.for_image(path))
        prompt = (buckets or ImageBuckets(resolution)).caption(path)
        source_digest = canonical_sha256(
            {
                "image": source_hash,
                "caption_utf8": hashlib.sha256(prompt.encode()).hexdigest(),
                **({"condition": file_sha256(conditions[path.stem])} if conditions else {}),
                **({"mask": file_sha256(masks[path.stem])} if masks else {}),
                **(
                    {"references": [file_sha256(index[path.stem]) for index in reference_indices]}
                    if flux2 or flux3 or ideogram or moss_edit
                    else {}
                ),
            }
        )
        identity = CacheIdentity(
            source_sha256=source_digest,
            encoder_sha256=encoder_sha256,
            transform_sha256=canonical_sha256({"policy": transform, "bucket": list(resolution)}),
            layout=f"ideogram4-6/CHW+LD+R{len(reference_indices)}"
            if ideogram
            else f"flux2/{version}/{variant}/CHW+LD+R{len(reference_indices)}"
            if flux2
            else f"flux3/{variant}/CHW+LD+R{len(reference_indices)}"
            if flux3
            else f"flux/{variant}/CHW+LD+V"
            if flux
            else f"moss-image/edit/CHW+LD+R{len(reference_indices)}"
            if moss_edit
            else f"{family}/CHW+LD",
        )
        if batch_size > 1:
            if pending and pending[0][1] != resolution:
                flush()
            pending.append((path, resolution, prompt, identity, flip))
            if len(pending) == batch_size:
                flush()
            continue
        filename = identity.digest() + ".safetensors"
        if filename in reusable:
            entries.append(reusable[filename])
            if repa is not None:
                repa.publish_normalized(entries[-1], read_image(path, resolution, flip_x=flip).unsqueeze(1))
            continue
        pixels = read_image(path, resolution, flip_x=flip).unsqueeze(0).to(parameter.device)
        with ExitStack() as stack:
            for device_type in {parameter.device.type, *(value.device.type for value in text_parameters)}:
                stack.enter_context(torch.autocast(device_type, enabled=False))
            pooled, control_latents, fill_mask = None, None, None
            reference_latents = ()
            if isinstance(vae, FluxVAE) and isinstance(text, FluxTextEncoder):
                image_seed = (int(source_hash[:16], 16) + seed) % (2**63)
                generator = torch.Generator(device="cpu").manual_seed(image_seed)

                latents = encode_latents(vae, pixels, generator, sample=posterior == "sample")
                if conditions:
                    if variant == "fill":
                        control_pixels, mask = read_fill_condition(
                            path, conditions[path.stem], masks.get(path.stem), resolution
                        )
                        if flip:
                            control_pixels, mask = control_pixels.flip(-1), mask.flip(-1)
                        fill_mask = pack_fill_mask(mask.unsqueeze(0))[0]
                    else:
                        control_pixels = read_image(
                            conditions[path.stem], reference_buckets.for_image(conditions[path.stem]), flip_x=flip
                        )
                    control_latents = encode_latents(
                        vae,
                        control_pixels.unsqueeze(0).to(parameter.device),
                        generator,
                        sample=posterior == "sample",
                    )
                encoded = text.encode([prompt])
                features, pooled = encoded.captions[0].float(), encoded.pooled[0].float()
            else:
                if isinstance(vae, Flux2VAE):
                    latents = _klein_mean(vae, pixels)
                elif isinstance(vae, ZImageVAE):
                    latents = vae.normalize(vae.encode(pixels).mean)[0]
                else:
                    raise TypeError("Flux cache requires matched native text provider")
                if isinstance(text, Ideogram46TextEncoder) and isinstance(vae, Ideogram46VAE):
                    reference_latents = tuple(
                        vae.encode(
                            read_image(
                                index[path.stem],
                                pair_bucket or reference_buckets.for_image(index[path.stem]),
                                flip_x=flip,
                            )[None].to(parameter.device)
                        )[0].cpu()
                        for index in reference_indices
                    )
                    if pair_bucket is not None and reference_latents[0].shape != latents.shape:
                        raise ValueError("Ideogram paired target and reference must share a latent grid")
                    caption = text.encode_prompt(prompt, has_reference=bool(reference_latents))
                elif isinstance(text, Flux2TextEncoder | Flux3TextEncoder) and isinstance(vae, Flux2VAE):
                    reference_latents = tuple(
                        _klein_mean(
                            vae,
                            read_image(index[path.stem], reference_buckets.for_image(index[path.stem]), flip_x=flip)[
                                None
                            ].to(parameter.device),
                        )
                        .to(torch.bfloat16)
                        .float()
                        .cpu()
                        for index in reference_indices
                    )
                    caption = text.encode_prompt(prompt)
                else:
                    if moss_edit and isinstance(vae, Flux2VAE):
                        reference_latents = tuple(
                            _klein_mean(
                                vae,
                                read_image(
                                    index[path.stem], reference_buckets.for_image(index[path.stem]), flip_x=flip
                                )[None].to(parameter.device),
                            )
                            .float()
                            .cpu()
                            for index in reference_indices
                        )
                    caption = text.encode([prompt])
                if not isinstance(caption, Caption):
                    raise TypeError("Image text encoder must return a native caption")
                features = (
                    caption.features[0].float()
                    if caption.mask is None
                    else caption.features[0, caption.mask[0]].float()
                )
        entries.append(
            save_latent_record(
                destination,
                identity,
                latents,
                features,
                pooled=pooled,
                control_latents=control_latents,
                fill_mask=fill_mask,
                references=reference_latents,
            )
        )
        if repa is not None:
            repa.publish_normalized(entries[-1], pixels[0].unsqueeze(1))
    flush()
    manifest = LatentManifest.model_validate(
        {
            "family": family,
            "variant": variant if flux or flux2 or flux3 or moss_edit else None,
            "version": version,
            "entries": tuple(entries),
        }
    )
    save_latent_manifest(manifest, destination)
    return manifest
