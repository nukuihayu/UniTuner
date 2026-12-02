"""Resolve one execution identity for artifacts, diagnostic logs and TensorBoard."""

import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Literal

from unituner.artifacts.atomic import atomic_output
from unituner.config.training import TrainingConfig


def _safe_run_name(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name).strip("._-") or "model"


def create_run_directory(root: Path, name: str) -> Path:
    """Allocate a named timestamp directory, retrying atomic mkdir on collisions."""
    base_name = f"{_safe_run_name(name)}_{datetime.now():%Y%m%d-%H%M%S-%f}"
    suffix = 0
    while True:
        directory = root / (base_name if suffix == 0 else f"{base_name}-{suffix}")
        try:
            directory.mkdir(parents=True)
        except FileExistsError:
            suffix += 1
            continue
        return directory


def weights_path(
    config: TrainingConfig,
    *,
    update: int | None = None,
    encoder: bool = False,
    expert: Literal["low", "high"] = "low",
    restoration: Literal["pixelhead", "srcnet", "adapter"] | None = None,
) -> Path:
    """Locate consumer weights independently of exact training continuation files."""
    suffix = "" if update is None else f"-{update:08d}"
    component = restoration
    if encoder:
        component = "encoder"
    elif expert == "high":
        component = "high_noise"
    if component is not None:
        suffix += f".{component}"
    return Path(config.output.directory) / "weights" / f"{config.output.name}{suffix}.safetensors"


def resume_path(config: TrainingConfig, update: int) -> Path:
    """Locate a full training-state snapshot intended only for --resume."""
    return Path(config.output.directory) / "resume" / f"{config.output.name}.state-{update:08d}.safetensors"


def required_weight_paths(config: TrainingConfig, *, update: int | None = None) -> list[Path]:
    """List required consumer exports in their publication order."""
    options = config.method.restoration
    head = (
        "srcnet" if config.uses_vae_srcnet else "pixelhead" if options is not None and options.uses_pixelhead else None
    )
    if head is not None:
        paths = []
        if config.train.adapter is not None:
            paths.append(weights_path(config, update=update, restoration="adapter"))
        elif config.uses_vae_srcnet:
            paths.append(weights_path(config, update=update))
        paths.append(weights_path(config, update=update, restoration=head))
        return paths
    paths = [weights_path(config, update=update)]
    if config.wan_experts is not None:
        paths.append(weights_path(config, update=update, expert="high"))
    return paths


def publish_latest_weights(config: TrainingConfig, update: int) -> None:
    """Update latest inference files at each save boundary without rewriting tensor data."""
    latest_paths = required_weight_paths(config)
    sources = required_weight_paths(config, update=update)
    encoder = weights_path(config, update=update, encoder=True)
    if encoder.is_file():
        latest_paths.append(weights_path(config, encoder=True))
        sources.append(encoder)
    for latest, source in zip(latest_paths, sources, strict=True):
        with atomic_output(latest) as temporary:
            temporary.unlink()
            try:
                os.link(source, temporary)
            except OSError:
                shutil.copyfile(source, temporary)
        from unituner.training.audit import current_audit

        if audit := current_audit():
            audit.record_latest(latest, source)


def prune_checkpoints(config: TrainingConfig) -> None:
    """Apply independent retention only after the new weight/state pair was saved."""
    root = Path(config.output.directory)
    name = re.escape(config.output.name)
    for section, limit, pattern in (
        ("resume", config.output.max_resume_checkpoints, rf"{name}\.state-(\d{{8,}})\.safetensors"),
        (
            "weights",
            config.output.max_weight_checkpoints,
            rf"{name}-(\d{{8,}})(?:\.(?:encoder|high_noise|pixelhead|srcnet|adapter|dit))?\.safetensors",
        ),
    ):
        directory = root / section
        if limit == 0 or not directory.is_dir() or directory.is_symlink():
            continue
        snapshots: dict[int, list[Path]] = {}
        for path in directory.iterdir():
            match = re.fullmatch(pattern, path.name)
            if match is not None and path.is_file():
                snapshots.setdefault(int(match[1]), []).append(path)
        for update in sorted(snapshots, reverse=True)[limit:]:
            for path in snapshots[update]:
                path.unlink()


def prepare_training_output(config: TrainingConfig, *, resume: Path | None = None) -> TrainingConfig:
    """Resolve output once; fresh fixed runs replace only recognized training files."""
    if config.output._run_name is not None:
        return config
    fixed = "directory" in config.output.model_fields_set
    if fixed:
        run_name = _safe_run_name(config.output.name)
        directory = Path(config.output.directory)
        directory.mkdir(parents=True, exist_ok=True)
    else:
        directory = create_run_directory(Path("runs"), config.output.name)
        run_name = directory.name
    if fixed and resume is None:
        # Match literal filenames, never interpret the user-supplied name as a glob.
        # Include legacy PixelHead exports when starting a fresh run in the same directory.
        components = ["encoder", "pixelhead", "srcnet", "adapter", "dit"]
        if config.wan_experts is not None:
            components.append("high_noise")
        known_latest = {f"{config.output.name}.{component}.safetensors" for component in components}
        known_latest.add(f"{config.output.name}.safetensors")
        weight_suffix = rf"\d{{8,}}(?:\.(?:{'|'.join(components)}))?\.safetensors"
        candidates = list(directory.iterdir())
        for section in ("weights", "resume"):
            child = directory / section
            if child.is_dir() and not child.is_symlink():
                candidates.extend(child.iterdir())
        for path in candidates:
            name = path.name
            if path.is_file() and (
                name in known_latest
                or (
                    name.startswith(f"{config.output.name}.state-")
                    and re.fullmatch(r"\d{8,}\.safetensors", name[len(config.output.name) + 7 :])
                )
                or (
                    path.parent == directory / "weights"
                    and name.startswith(f"{config.output.name}-")
                    and re.fullmatch(weight_suffix, name[len(config.output.name) + 1 :])
                )
            ):
                path.unlink()
        previews = directory / "previews"
        if previews.is_dir() and not previews.is_symlink():
            for path in previews.iterdir():
                if path.is_file() and re.fullmatch(r"step-\d{8,}-\d{2,}\.(png|mp4|wav)", path.name):
                    path.unlink()
        if config.output.tensorboard is not None:
            events = Path(config.output.tensorboard) / run_name
            if events.is_dir() and not events.is_symlink():
                for path in events.glob("events.out.tfevents.*"):
                    if path.is_file():
                        path.unlink()
    output = config.output.model_copy(update={"directory": str(directory)})
    output._run_name = run_name
    return config.model_copy(update={"output": output})
