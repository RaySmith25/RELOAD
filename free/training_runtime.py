from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class BatchLayout:
    """Effective and physical batch sizes for one DDP training job."""

    effective_global_batch_size: int
    gradient_accumulation_steps: int
    micro_global_batch_size: int
    per_rank_micro_batch_size: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class ResumeCursor:
    """Position of the next microbatch to consume after loading a checkpoint."""

    start_epoch: int
    micro_batches_consumed_in_epoch: int


@dataclass(frozen=True)
class CheckpointProgress:
    """Epoch fields stored in a resumable optimizer checkpoint."""

    completed_epoch: int
    resume_epoch: int
    micro_batches_consumed_in_epoch: int


def resolve_batch_layout(
    training: Mapping[str, Any], world_size: int
) -> BatchLayout:
    """Resolve an effective batch into equal DDP accumulation microbatches.

    ``training.global_batch_size`` keeps its historical meaning: the effective
    global batch represented by one optimizer/EMA/global-step update.  With
    accumulation enabled, the DataLoader batch is reduced accordingly.
    """

    if world_size <= 0:
        raise ValueError("world_size must be positive")
    effective = int(training.get("global_batch_size", training.get("batch_size", 1)))
    accumulation = int(training.get("gradient_accumulation_steps", 1))
    if effective <= 0:
        raise ValueError("training.global_batch_size must be positive")
    if accumulation <= 0:
        raise ValueError("training.gradient_accumulation_steps must be positive")
    divisor = world_size * accumulation
    if effective % divisor:
        raise ValueError(
            "training.global_batch_size must be divisible by "
            "world_size * gradient_accumulation_steps: "
            f"global_batch_size={effective}, world_size={world_size}, "
            f"gradient_accumulation_steps={accumulation}"
        )
    micro_global = effective // accumulation
    return BatchLayout(
        effective_global_batch_size=effective,
        gradient_accumulation_steps=accumulation,
        micro_global_batch_size=micro_global,
        per_rank_micro_batch_size=micro_global // world_size,
    )


def _normalise_checkpoint_path(value: Any) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    # Do not resolve relative paths: checkpoints are intentionally movable as
    # a project tree.  Normalising separators still catches accidental use of
    # a differently named 256/512 Target checkpoint.
    return Path(os.path.normpath(str(value))).as_posix()


def build_resume_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    """Build the training fields that must not change across a resume.

    Old checkpoints did not contain a dedicated contract.  The defaults below
    deliberately match the historical train_free.py defaults so their saved
    config remains resumable when the current config is equivalent.
    """

    target = config.get("target", {})
    free = config.get("free", {})
    training = config.get("training", {})
    sampling = config.get("sampling", {})
    if not isinstance(target, Mapping):
        target = {}
    if not isinstance(free, Mapping):
        free = {}
    if not isinstance(training, Mapping):
        training = {}
    if not isinstance(sampling, Mapping):
        sampling = {}
    effective = int(training.get("global_batch_size", training.get("batch_size", 1)))
    accumulation = int(training.get("gradient_accumulation_steps", 1))
    if effective <= 0 or accumulation <= 0:
        raise ValueError("resume contract batch sizes must be positive")
    if effective % accumulation:
        raise ValueError(
            "effective global batch must be divisible by gradient accumulation steps"
        )
    required_world_size_value = training.get("required_world_size")
    required_world_size = (
        None
        if required_world_size_value is None
        else int(required_world_size_value)
    )
    float32_matmul_precision = str(
        training.get("float32_matmul_precision", "highest")
    )
    autocast_dtype = str(training.get("autocast_dtype", "none")).lower()
    autocast_dtype = {
        "fp32": "none",
        "bfloat16": "bf16",
        "float16": "fp16",
    }.get(autocast_dtype, autocast_dtype)
    role_groups_value = training.get("role_adapter_train_groups")
    role_adapter_train_groups = (
        None
        if role_groups_value is None
        else tuple(sorted(str(value) for value in role_groups_value))
    )
    return {
        "target_image_size": int(target.get("image_size", 256)),
        "target_checkpoint": _normalise_checkpoint_path(target.get("checkpoint")),
        "drafter_architecture": str(free.get("drafter_architecture", "autoregressive")),
        "effective_global_batch_size": effective,
        "gradient_accumulation_steps": accumulation,
        "micro_global_batch_size": effective // accumulation,
        "data_root": _normalise_checkpoint_path(training.get("data_root")),
        "subset_fraction": float(training.get("subset_fraction", 0.3)),
        "sampling_seed": int(sampling.get("seed", 0)),
        "required_world_size": required_world_size,
        "float32_matmul_precision": float32_matmul_precision,
        "autocast_dtype": autocast_dtype,
        "allow_tf32": bool(
            training.get(
                "allow_tf32", float32_matmul_precision != "highest"
            )
        ),
        "role_adapter_train_groups": role_adapter_train_groups,
    }


def validate_resume_compatibility(
    saved_config: Mapping[str, Any] | None,
    current_config: Mapping[str, Any],
    *,
    saved_contract: Mapping[str, Any] | None = None,
) -> None:
    """Reject resolution/architecture/batch changes during optimizer resume."""

    current = build_resume_contract(current_config)
    if saved_contract is not None:
        saved = dict(saved_contract)
    elif saved_config:
        saved = build_resume_contract(saved_config)
    else:
        # A few very old local checkpoints predate embedded configs.  There is
        # no evidence with which to validate them, so retain historical
        # compatibility.  Newly written checkpoints always carry a contract.
        return

    fields = (
        "target_image_size",
        "target_checkpoint",
        "drafter_architecture",
        "effective_global_batch_size",
        "gradient_accumulation_steps",
        "micro_global_batch_size",
        "data_root",
        "subset_fraction",
        "sampling_seed",
        "required_world_size",
        "float32_matmul_precision",
        "autocast_dtype",
        "allow_tf32",
        "role_adapter_train_groups",
    )
    mismatches: list[str] = []
    for field in fields:
        # Historical configs can lack only identity-like optional fields such
        # as target.checkpoint.  Skip a value that genuinely did not exist;
        # defaults cover image size, architecture, batch and accumulation.
        if field not in saved or saved[field] is None:
            continue
        if saved[field] != current[field]:
            mismatches.append(
                f"{field}: saved={saved[field]!r}, configured={current[field]!r}"
            )
    if mismatches:
        raise ValueError("resume checkpoint contract mismatch: " + "; ".join(mismatches))


def resolve_resume_cursor(payload: Mapping[str, Any]) -> ResumeCursor:
    """Read new mid-epoch cursors while preserving old epoch-only checkpoints."""

    if "resume_epoch" not in payload:
        return ResumeCursor(
            start_epoch=int(payload.get("completed_epoch", -1)) + 1,
            micro_batches_consumed_in_epoch=0,
        )
    start_epoch = int(payload["resume_epoch"])
    consumed = int(payload.get("micro_batches_consumed_in_epoch", 0))
    if start_epoch < 0 or consumed < 0:
        raise ValueError("resume cursor values must be non-negative")
    return ResumeCursor(start_epoch, consumed)


def checkpoint_progress(
    *, epoch: int, micro_batches_consumed: int, usable_micro_batches: int
) -> CheckpointProgress:
    """Describe the next cursor after an optimizer-step checkpoint."""

    if epoch < 0:
        raise ValueError("epoch must be non-negative")
    if usable_micro_batches < 0:
        raise ValueError("usable_micro_batches must be non-negative")
    if not 0 <= micro_batches_consumed <= usable_micro_batches:
        raise ValueError("microbatch cursor is outside the usable epoch")
    if micro_batches_consumed == usable_micro_batches:
        return CheckpointProgress(epoch, epoch + 1, 0)
    return CheckpointProgress(epoch - 1, epoch, micro_batches_consumed)


def should_save_optimizer_step(global_step: int, save_every_steps: int) -> bool:
    if save_every_steps < 0:
        raise ValueError("training.save_every_steps must be non-negative")
    return save_every_steps > 0 and global_step > 0 and global_step % save_every_steps == 0


def has_reached_max_steps(global_step: int, max_steps: int) -> bool:
    """Return whether an absolute optimizer-step cap has already been reached.

    A non-positive ``max_steps`` retains the historical meaning of no step cap.
    Keeping this decision separate from the training loop makes the resume edge
    case testable without constructing models or a DataLoader.
    """

    if global_step < 0:
        raise ValueError("global_step must be non-negative")
    return max_steps > 0 and global_step >= max_steps
