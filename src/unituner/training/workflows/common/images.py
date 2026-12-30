"""Assemble native image flow/restoration training with explicit storage and compute precision from explicit native cached data."""

import json
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import closing
from pathlib import Path
from time import monotonic

import torch
from pydantic import JsonValue
from torch import nn

from unituner.analysis.context import publication_metadata, record_context
from unituner.artifacts.hashing import canonical_sha256
from unituner.artifacts.tensors import save_tensors, weight_artifact_sha256
from unituner.checkpoints.restore import restore_checkpoint
from unituner.checkpoints.schema import build_resume_identity
from unituner.config.training import TrainingConfig
from unituner.data.cache.representation import RepaTargets, representation_dataset_sha256
from unituner.data.cache.storage import ImageCacheRecord, read_latent_record
from unituner.data.datasets.batching import DatasetBatches, EpochBatches
from unituner.data.datasets.cached_images import index_cached_images
from unituner.data.datasets.restoration import RestorationDataset
from unituner.execution.frozen_blocks import FrozenModelPlacement
from unituner.execution.installation import (
    ExecutionInstallation,
    prepare_base_weights,
    training_base_dtype,
    validate_training_execution,
)
from unituner.execution.precision import resolve_training_precision
from unituner.execution.runtime import runtime_scope
from unituner.logging import set_context
from unituner.models.catalog import IMAGE_FAMILIES, image_family_spec
from unituner.models.components.conditioning import batch_captions
from unituner.models.flux.transformer import FluxTransformer
from unituner.models.image import ImageModel, image_adapter_targets, load_image_model, validate_model_selection
from unituner.models.qwen_image_2_1.data.cache.storage import QwenImage21CacheRecord, read_qwen_image_21_record
from unituner.precision import FLOAT_DTYPES
from unituner.progress import Progress, status
from unituner.training.adapter_scope import training_targets
from unituner.training.contracts import ImageFlowRequest, RunState, StepResult
from unituner.training.engine import run_updates
from unituner.training.integrations.flux.binding import FluxBinding
from unituner.training.integrations.flux2.binding import Flux2Binding, Flux2FlowRequest
from unituner.training.integrations.flux3.binding import Flux3Binding, Flux3FlowRequest
from unituner.training.integrations.image_models import bind_image_model
from unituner.training.integrations.image_publication import publish_image_model
from unituner.training.integrations.krea2.binding import Krea2Binding, Krea2FlowRequest
from unituner.training.integrations.qwen_image.binding import QwenImageBinding
from unituner.training.integrations.qwen_image_2_1.binding import QwenImage21Binding
from unituner.training.integrations.z_image.binding import ZImageBinding
from unituner.training.losses.wavelet import WaveletLoss
from unituner.training.methods.restoration import RestorationMethod
from unituner.training.objectives import align_steps, install_objectives
from unituner.training.optimizers.adamw import create_adamw
from unituner.training.output import publish_latest_weights, weights_path
from unituner.training.parameters import ParameterGroup, ParameterInstallation
from unituner.training.session import TrainingSession
from unituner.training.timesteps import sample_musubi_flux_sigmas, sample_sigmas, training_sigma_grid
from unituner.training.workflows.common.batches import batch_latents

type PreviewWriter = Callable[
    [
        int,
        ImageModel,
        nn.Module,
        RestorationMethod | None,
    ],
    None,
]


def _sample_cached_noise(records: Sequence[ImageCacheRecord | QwenImage21CacheRecord]) -> torch.Tensor:
    """Match randn_like(stacked latents) without allocating an unused stacked batch."""
    if not records:
        raise ValueError("Cached noise requires a nonempty batch")
    first = records[0].latents
    if any(
        record.latents.shape != first.shape
        or record.latents.dtype != first.dtype
        or record.latents.device != first.device
        for record in records[1:]
    ):
        raise ValueError("Cached noise requires uniform latent geometry, dtype and device")
    return torch.randn((len(records), *first.shape), device=first.device, dtype=first.dtype)


@runtime_scope
def train(
    config: TrainingConfig,
    *,
    device: torch.device,
    resume: Path | None = None,
    restoration_data: RestorationDataset | None = None,
    preview_writer: PreviewWriter | None = None,
) -> RunState:
    """Run one native cached-image training session to the configured update limit.

    Support native image cached flow and Z-Image/Qwen/Krea2 restoration,
    FP32 full masters or BF16/FP32 frozen bases with FP32 adapters,
    optional block recompute and Inductor. Reject all other explicit choices
    before artifact IO. Shape buckets shuffle within each epoch and retain short
    tails; the microbatch cursor reconstructs the exact data order on resume. Save native
    optimizer/RNG checkpoints and full or published-key adapter weights.
    """
    if (config.preview is not None) != (preview_writer is not None):
        raise ValueError("Configured previews require an explicit image preview provider")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Training entry currently supports CPU or CUDA devices")
    config = resolve_training_precision(config)
    execution = config.execution
    restoration = config.method.kind == "restoration"
    spec = image_family_spec(config.model.family)
    if config.model.family not in IMAGE_FAMILIES or any(
        data.kind != ("restoration" if restoration else "image") for data in config.dataset.groups.values()
    ):
        raise ValueError("Training entry supports native cached image flow and Z-Image/Qwen/Krea2 restoration")
    if restoration != (restoration_data is not None):
        raise ValueError("Restoration requires an explicitly indexed image restoration dataset")
    if restoration and any(
        min(data.resolution) < spec.restoration_training_alignment
        or any(value % spec.restoration_training_alignment for value in data.resolution)
        for data in config.dataset.groups.values()
    ):
        raise ValueError(f"Restoration resolution requires {spec.restoration_training_alignment}-aligned dimensions")
    validate_training_execution(execution, device=device, adapter=config.train.adapter is not None)
    precision = execution.precision
    if precision == "auto":
        raise ValueError("Training precision must be resolved before running updates")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Training execution requires CPU/CUDA")
    save_dtype = FLOAT_DTYPES[config.output.save_precision]
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(config.train.seed)
    musubi_sampling = config.uses_musubi_flux_sampling
    ideogram_sampling = config.model.family == "ideogram4-6" and config.train.timestep_sampling == "shifted"
    sigma_grid = (
        None
        if restoration or musubi_sampling or ideogram_sampling
        else training_sigma_grid(config.model.family, config.train.timestep_sampling, device=device)
    )
    if not restoration and config.train.skip_dataset_validation:
        status("[train] Indexing trusted image caches (full dataset validation skipped)")
    cached_groups, batch_sizes, dataset_digest = (
        ({}, {}, "")
        if restoration
        else index_cached_images(
            config.dataset,
            family=config.model.family,
            variant=config.model.variant,
            version=config.model.version,
            skip_validation=config.train.skip_dataset_validation,
            validation_workers=config.train.dataset_validation_workers,
        )
    )
    cached_plan = (
        None
        if restoration
        else EpochBatches(
            cached_groups,
            batch_size=batch_sizes,
            seed=config.train.seed,
        )
    )
    restoration_plan = (
        None
        if restoration_data is None
        else DatasetBatches(
            {
                name: EpochBatches(
                    {
                        (0,): tuple(
                            pair
                            for pair in restoration_data.pairs
                            if pair.cache_directory == Path(data.cache_directory)
                        )
                    },
                    batch_size=data.batch_size,
                    seed=config.train.seed,
                )
                for name, data in config.dataset.groups.items()
            },
            seed=config.train.seed,
            batch_weights=(
                {name: data.sampling_weight for name, data in config.dataset.groups.items()}
                if any(data.sampling_weight != 1 for data in config.dataset.groups.values())
                else None
            ),
        )
    )
    status("[train] Hashing model artifacts for checkpoint identity (large files may take a while)")
    pixel_digest = None
    artifact_digest = weight_artifact_sha256(Path(config.model.weights), release_cache=restoration)
    if restoration:
        paths: dict[str, JsonValue] = {"transformer": artifact_digest}
        if config.model.vae is None or config.method.restoration is None:
            raise ValueError("Restoration requires a vae and method settings")
        for name, path in (
            ("vae", config.model.vae),
            ("dino", config.method.restoration.dino_weights),
            ("pixel_head", config.method.restoration.pixel_head_weights),
        ):
            if path is not None:
                paths[name] = weight_artifact_sha256(Path(path), release_cache=True)
        pixel_digest = paths.get("pixel_head")
        if pixel_digest is not None:
            # Direct features and LQ spatial input are not the previous velocity/x0 objective.
            paths["pixel_readout"] = "joint-direct-feature-to-pixel"
        artifact_digest = canonical_sha256(paths)
    representation_targets = None if config.method.repa is None else RepaTargets(config.method.repa)
    if representation_targets is not None:
        for group in cached_groups.values():
            representation_targets.validate_sources(tuple(item.entry for item in group))
    identity = build_resume_identity(
        config,
        dataset_manifest_sha256=representation_dataset_sha256(
            restoration_data.digest if restoration_data is not None else dataset_digest,
            representation_targets,
        ),
        model_artifact_sha256=artifact_digest,
    )
    load_device = (
        torch.device("cpu") if execution.quantization != "none" or execution.offloads_frozen_weights else device
    )
    base_dtype = training_base_dtype(execution, adapter=config.train.adapter is not None)
    storage = {torch.bfloat16: "BF16", torch.float16: "FP16", torch.float32: "FP32"}[base_dtype]
    status(f"[train] Loading denoiser weights: {config.model.weights} -> {load_device} ({storage} base storage)")
    model = load_image_model(
        config.model,
        device=load_device,
        dtype=base_dtype,
        preserve_quantization_sources=config.train.adapter is not None and execution.quantization != "none",
    )
    binding = bind_image_model(model)
    status(
        f"[train] Denoiser loaded; preparing base weights (quantization={execution.quantization}, residency={execution.residency})"
    )
    prepare_base_weights(
        model,
        execution,
        family=spec.backbone,
        device=device,
    )
    if execution.residency == "resident" and load_device != device:
        model.to(device=device)
    if isinstance(model, FluxTransformer) and config.method.guidance is not None and not model.config.guidance_embed:
        raise ValueError("Explicit method.guidance requires Flux guidance embedding")
    validate_model_selection(config.model, model)
    output = Path(config.output.directory)
    output.mkdir(parents=True, exist_ok=True)
    if config.method.wavelet is not None and not restoration:
        binding.wavelet = WaveletLoss(config.method.wavelet, device=device)
    with TrainingSession() as session:
        alignment = install_objectives(
            model, binding.regions, config.method, session=session, targets=representation_targets, device=device
        )
        status("[train] Installing trainable parameters/adapters")
        targets = None
        if config.train.adapter is not None:
            if isinstance(binding, ZImageBinding) and (
                config.train.include_layers or config.train.adapter_scope == "simpletuner"
            ):
                targets = image_adapter_targets(model)
            else:
                targets = binding.adapter_targets()
            targets = training_targets(config.model.family, config.train.adapter_scope, targets)
        exclusions = config.train.exclude_layers
        if pixel_digest is not None and config.train.adapter is None:
            exclusions = (*exclusions, "proj_out")
        if config.model.family == "ideogram4-6" and config.train.adapter is None:
            # Keep the conditioning projection fixed, matching SimpleTuner full tuning.
            exclusions = (*exclusions, "llm_cond_norm", "llm_cond_proj")
        installation = session.own(
            ParameterInstallation(
                model,
                adapter=config.train.adapter,
                adapter_device=device,
                adapter_dtype=torch.float32,
                include_layers=config.train.include_layers,
                exclude_layers=exclusions,
                flux_attention_only=config.model.family == "flux" and config.train.adapter_scope == "simpletuner",
                targets=targets,
            )
        )
        if config.execution.offloads_frozen_weights:
            session.own(FrozenModelPlacement(model, binding.regions, device=device))
        if restoration:
            method = RestorationMethod(config, binding, device, session)
        else:
            method = None
        generator_groups = installation.plan.groups
        if method is not None and method.encoder is not None:
            generator_groups += (ParameterGroup("encoder", tuple(method.encoder.parameters())),)
        if method is not None and method.pixel_head is not None:
            assert config.method.restoration is not None
            head_parameters = tuple(p for p in method.pixel_head.parameters() if p.requires_grad)
            generator_groups += (
                ParameterGroup("pixel_head", head_parameters, config.method.restoration.pixel_head_lr_scale),
            )
        if alignment is not None and alignment.projection is not None:
            generator_groups += (ParameterGroup("repa", tuple(alignment.projection.parameters())),)
        status(
            f"[train] Creating optimizer; generator trainable parameters={sum(p.numel() for group in generator_groups for p in group.parameters):,}"
        )
        optimizer_started = monotonic()
        set_context(stage="creating generator optimizer")
        optimizer = create_adamw(
            generator_groups,
            lr=config.train.learning_rate,
            weight_decay=config.train.weight_decay,
            config=config.train.optimizer,
        )
        status(
            f"[train] Generator optimizer ready in {monotonic() - optimizer_started:.2f}s; Adam states allocate on first update"
        )
        optimizers = {"generator" if restoration else "main": optimizer}
        modules: dict[str, nn.Module] = {"model": model, "adapter": installation.branches}
        if alignment is not None and alignment.projection is not None:
            modules["repa"] = alignment.projection
        if method is not None:
            modules.update(method.modules)
            if method.discriminator is not None:
                status("[train] Creating discriminator optimizer")
                optimizers["discriminator"] = create_adamw(
                    (ParameterGroup("heads", tuple(method.discriminator.heads.parameters())),),
                    lr=config.train.learning_rate,
                    weight_decay=config.train.weight_decay,
                    config=config.train.optimizer,
                )
        status("[train] Recording training context")
        set_context(stage="recording training context")
        record_context(
            config,
            installation.plan.target_names,
            identity,
            encoder_targets=method.encoder.names if method is not None and method.encoder is not None else (),
        )
        state = RunState()
        if resume is not None:
            status(f"[train] Restoring checkpoint: {resume}")
            cursor = restore_checkpoint(
                resume,
                modules,
                optimizers if restoration else optimizer,
                identity,
                cuda_devices=(device.index or 0,) if device.type == "cuda" else (),
            )
            state = RunState(**cursor.model_dump())
        elif method is not None and restoration_data is not None and config.method.restoration is not None:
            if config.method.restoration.calibrate:
                method.calibrate(config, restoration_data)
        if method is not None:
            if not 0 < method.sigma < 1:
                raise ValueError("Restored method sigma must be finite and strictly inside (0,1)")
            status(f"[train] Restoration timestep sigma={method.sigma:.6g}")
        status(f"[train] Installing execution policy: recompute={execution.recompute}, compile={execution.compile}")
        session.own(ExecutionInstallation(binding.regions, execution, device=device))
        consumed = state.samples
        microbatch = state.microbatches
        plan = restoration_plan if restoration_plan is not None else cached_plan
        if plan is None or consumed != plan.samples_before(microbatch):
            raise ValueError("Checkpoint sample cursor differs from the dataset batch schedule")

        def steps() -> Iterator[StepResult]:
            """Stream graphs one microbatch at a time from the exact consumed-sample cursor."""
            nonlocal consumed, microbatch
            for microbatch_index in range(config.train.accumulation_steps):
                set_context(
                    update=state.updates + 1, microbatch=microbatch_index + 1, phase="forward", stage="training"
                )
                if restoration_data is not None and method is not None:
                    pairs = []
                    selected_pairs = []
                    if restoration_plan is None:
                        raise RuntimeError("Restoration requires its batch schedule")
                    group_name, batch_pairs = restoration_plan.batch(microbatch)
                    set_context(group=group_name, source=", ".join(str(pair.high) for pair in batch_pairs))
                    data = config.dataset.groups[group_name]
                    for offset, pair in enumerate(batch_pairs):
                        pairs.append(
                            restoration_data.read(
                                pair,
                                data.resolution,
                                config.train.seed + consumed + offset,
                                data.horizontal_flip_probability,
                            )
                        )
                        selected_pairs.append(pair)
                    microbatch += 1
                    consumed += len(pairs)
                    low_batch = (
                        pairs[0][0].unsqueeze(0) if len(pairs) == 1 else torch.stack([p[0] for p in pairs])
                    ).to(device)
                    high_batch = (
                        pairs[0][1].unsqueeze(0) if len(pairs) == 1 else torch.stack([p[1] for p in pairs])
                    ).to(device)
                    del pairs
                    yield from method.steps(
                        low_batch,
                        high_batch,
                        method.captions(selected_pairs),
                    )
                    del low_batch, high_batch
                    continue
                if cached_plan is None:
                    raise RuntimeError("Image flow requires its batch schedule")
                selected = cached_plan.batch(microbatch)
                microbatch += 1
                if isinstance(binding, QwenImage21Binding):
                    records21 = [
                        read_qwen_image_21_record(item.directory, item.entry, device=device) for item in selected
                    ]
                    latents21 = (
                        batch_latents([record.latents for record in records21]) if alignment is not None else None
                    )
                    if alignment is not None:
                        assert latents21 is not None
                        alignment.set_targets(
                            tuple(item.entry for item in selected),
                            latents21,
                        )
                    consumed += len(records21)
                    noise21 = _sample_cached_noise(records21) if latents21 is None else torch.randn_like(latents21)
                    sigma21 = sample_sigmas(len(records21), device=device, grid=sigma_grid)
                    del latents21
                    yield binding.cached_step(
                        records21,
                        noise21,
                        sigma21,
                    )
                    del records21, noise21, sigma21
                    continue
                records = [read_latent_record(item.directory, item.entry, device=device) for item in selected]
                latents = (
                    None
                    if alignment is None and isinstance(binding, QwenImageBinding)
                    else batch_latents([record.latents for record in records])
                )
                if alignment is not None:
                    assert latents is not None
                    alignment.set_targets(
                        tuple(item.entry for item in selected),
                        latents,
                        skip_first_frame=isinstance(binding, QwenImageBinding)
                        and config.method.qwen_image is not None
                        and config.method.qwen_image.remove_base,
                    )
                consumed += len(records)
                noise = _sample_cached_noise(records) if latents is None else torch.randn_like(latents)
                model_timestep = None
                if ideogram_sampling:
                    from unituner.training.integrations.ideogram46.binding import sample_ideogram_sigmas

                    assert latents is not None
                    sigma = sample_ideogram_sigmas(latents)
                elif musubi_sampling:
                    assert latents is not None
                    sigma = sample_musubi_flux_sigmas(latents, config.model.family)
                    # Musubi offsets the DiT time without adding the offset to the noise fraction.
                    model_timestep = (sigma * 1000 + 1) / 1000
                else:
                    sigma = sample_sigmas(len(records), device=device, grid=sigma_grid)
                if isinstance(binding, QwenImageBinding):
                    del latents
                    yield binding.cached_step(
                        records,
                        noise,
                        sigma,
                        remove_base=config.method.qwen_image is not None and config.method.qwen_image.remove_base,
                    )
                    del records, noise, sigma
                    continue
                assert latents is not None
                if isinstance(binding, FluxBinding):
                    yield binding.cached_step(
                        records,
                        noise,
                        sigma,
                        guidance=1.0 if config.method.guidance is None else config.method.guidance,
                        latents=latents,
                        model_timestep=model_timestep,
                    )
                    del records, latents, noise, sigma
                    continue
                if isinstance(binding, Flux2Binding):
                    yield binding.step(
                        Flux2FlowRequest(
                            latents,
                            noise,
                            sigma,
                            tuple(record.caption for record in records),
                            tuple(record.references for record in records),
                            guidance=1.0 if config.method.guidance is None else config.method.guidance,
                            model_timestep=model_timestep,
                        )
                    )
                    del records, latents, noise, sigma
                    continue
                if isinstance(binding, Flux3Binding):
                    yield binding.step(
                        Flux3FlowRequest(
                            latents,
                            noise,
                            sigma,
                            tuple(record.caption for record in records),
                            tuple(record.references for record in records),
                        )
                    )
                    del records, latents, noise, sigma
                    continue
                if isinstance(binding, Krea2Binding):
                    yield binding.step(
                        Krea2FlowRequest(latents, noise, sigma, tuple(record.caption for record in records))
                    )
                    del records, latents, noise, sigma
                    continue
                caption = batch_captions([record.caption for record in records])
                yield binding.step(
                    ImageFlowRequest(
                        latents,
                        noise,
                        sigma,
                        caption.features,
                        caption.mask,
                        tuple(
                            batch_latents([record.references[index] for record in records])
                            for index in range(len(records[0].references))
                        ),
                    )
                )
                del records, latents, noise, sigma, caption

        def monitored_steps() -> Generator[StepResult]:
            """Advance accumulation progress only after the microbatch's final backward."""
            last_phase = (
                "discriminator"
                if method is not None and method.discriminator is not None
                else "generator"
                if restoration
                else "main"
            )
            with closing(
                Progress(
                    "[train] accumulation",
                    config.train.accumulation_steps,
                    unit="microbatch",
                    position=1,
                    leave=False,
                )
            ) as progress:
                completed = 0
                for result in align_steps(steps, alignment):
                    yield result
                    if result.phase == last_phase:
                        completed += 1
                        progress.report(completed)
                    del result

        def write_weights(update: int) -> Path:
            """Export matching DiT, encoder and trainable PixelHead artifacts for one update."""
            artifact = weights_path(config, update=update)
            method_metadata = (
                {}
                if method is None
                else {
                    "unituner.restoration.sigma": repr(method.sigma),
                    "unituner.restoration.posterior": method.posterior,
                }
            )
            method_metadata.update(publication_metadata(config, identity, update))
            if method is not None and method.pixel_head is not None:
                method_metadata["unituner.restoration.pixel_readout"] = "direct-feature-to-pixel"
                head_path = weights_path(config, update=update, pixel_head=True)
                # Preserve the upstream loader's architecture fields, not stale training metadata.
                head_meta = {
                    k: v
                    for k, v in sorted(method.pixel_head.meta.items())
                    if not k.startswith("unituner.") and k not in {"eval_psnr_db", "eval_lpips_vgg"}
                }
                save_tensors(
                    method.pixel_head.state_dict(),
                    head_path,
                    dtype=save_dtype,
                    metadata={**head_meta, **method_metadata, "latent_input": "lq_norm"},
                )
                method_metadata["unituner.restoration.pixel_head_sha256"] = weight_artifact_sha256(head_path)
            if method is not None and method.encoder is not None:
                save_tensors(
                    method.encoder.state_dict(),
                    weights_path(config, update=update, encoder=True),
                    dtype=save_dtype,
                    metadata={
                        **method_metadata,
                        "unituner.encoder.targets": json.dumps(method.encoder.names),
                        "unituner.encoder.rank": str(config.method.restoration.encoder_rank)
                        if config.method.restoration is not None
                        else "0",
                    },
                )
            publish_image_model(
                config,
                model,
                binding,
                installation,
                artifact,
                dtype=save_dtype,
                metadata=method_metadata,
            )
            publish_latest_weights(config, update)
            return artifact

        def preview(update: int) -> None:
            if preview_writer is not None:
                preview_writer(update, model, installation.branches, method)

        run_updates(
            config,
            monitored_steps,
            optimizer=optimizers if restoration else optimizer,
            modules=modules,
            state=state,
            identity=identity,
            device=device,
            weights_writer=write_weights,
            preview_writer=preview if preview_writer is not None else None,
        )
        artifact = weights_path(config)
        if not artifact.is_file():
            write_weights(state.updates)
    status(f"[train] Complete; saved {artifact}", complete=True)
    return state
