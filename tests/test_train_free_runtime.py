from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "free" / "training_runtime.py"
SPEC = importlib.util.spec_from_file_location("train_free_runtime_under_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
runtime = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runtime
SPEC.loader.exec_module(runtime)


def config(
    *,
    image_size: int = 256,
    checkpoint: str = "checkpoints/DiT-XL-2-256x256.pt",
    architecture: str | None = None,
    global_batch_size: int = 256,
    accumulation: int | None = None,
    data_root: str = "data/imagenet/train",
    subset_fraction: float = 0.3,
    seed: int = 0,
    required_world_size: int | None = 4,
    autocast_dtype: str = "none",
    allow_tf32: bool = True,
) -> dict:
    free = {} if architecture is None else {"drafter_architecture": architecture}
    training = {
        "global_batch_size": global_batch_size,
        "data_root": data_root,
        "subset_fraction": subset_fraction,
        "autocast_dtype": autocast_dtype,
        "allow_tf32": allow_tf32,
    }
    if required_world_size is not None:
        training["required_world_size"] = required_world_size
    if accumulation is not None:
        training["gradient_accumulation_steps"] = accumulation
    return {
        "target": {"image_size": image_size, "checkpoint": checkpoint},
        "free": free,
        "training": training,
        "sampling": {"seed": seed},
    }


def test_batch_layout_preserves_historical_accumulation_one() -> None:
    layout = runtime.resolve_batch_layout(
        {"global_batch_size": 256}, world_size=4
    )
    assert layout.effective_global_batch_size == 256
    assert layout.gradient_accumulation_steps == 1
    assert layout.micro_global_batch_size == 256
    assert layout.per_rank_micro_batch_size == 64


def test_batch_layout_uses_effective_global_batch_semantics() -> None:
    layout = runtime.resolve_batch_layout(
        {"global_batch_size": 256, "gradient_accumulation_steps": 4},
        world_size=4,
    )
    assert layout.effective_global_batch_size == 256
    assert layout.micro_global_batch_size == 64
    assert layout.per_rank_micro_batch_size == 16


@pytest.mark.parametrize(
    "training,world_size",
    [
        ({"global_batch_size": 250, "gradient_accumulation_steps": 4}, 4),
        ({"global_batch_size": 256, "gradient_accumulation_steps": 0}, 4),
        ({"global_batch_size": 256}, 0),
    ],
)
def test_invalid_batch_layout_is_rejected(training: dict, world_size: int) -> None:
    with pytest.raises(ValueError):
        runtime.resolve_batch_layout(training, world_size)


def test_historical_config_defaults_are_resume_compatible() -> None:
    saved = config(architecture=None, accumulation=None)
    current = config(architecture="autoregressive", accumulation=1)
    runtime.validate_resume_compatibility(saved, current)


@pytest.mark.parametrize(
    "changed",
    [
        config(image_size=512),
        config(checkpoint="checkpoints/DiT-XL-2-512x512.pt"),
        config(architecture="parallel"),
        config(global_batch_size=128),
        config(accumulation=4),
        config(data_root="data/imagenet-512/train"),
        config(subset_fraction=0.5),
        config(seed=17),
        config(required_world_size=8),
        config(autocast_dtype="bf16"),
        config(allow_tf32=False),
    ],
)
def test_resume_contract_rejects_training_semantic_changes(changed: dict) -> None:
    with pytest.raises(ValueError, match="resume checkpoint contract mismatch"):
        runtime.validate_resume_compatibility(config(), changed)


def test_resume_cursor_supports_historical_and_mid_epoch_checkpoints() -> None:
    historical = runtime.resolve_resume_cursor({"completed_epoch": 4})
    assert historical.start_epoch == 5
    assert historical.micro_batches_consumed_in_epoch == 0
    current = runtime.resolve_resume_cursor(
        {"completed_epoch": 3, "resume_epoch": 4, "micro_batches_consumed_in_epoch": 24}
    )
    assert current.start_epoch == 4
    assert current.micro_batches_consumed_in_epoch == 24


def test_checkpoint_progress_distinguishes_mid_epoch_and_epoch_end() -> None:
    middle = runtime.checkpoint_progress(
        epoch=3, micro_batches_consumed=24, usable_micro_batches=100
    )
    assert middle.completed_epoch == 2
    assert middle.resume_epoch == 3
    assert middle.micro_batches_consumed_in_epoch == 24
    end = runtime.checkpoint_progress(
        epoch=3, micro_batches_consumed=100, usable_micro_batches=100
    )
    assert end.completed_epoch == 3
    assert end.resume_epoch == 4
    assert end.micro_batches_consumed_in_epoch == 0


def test_step_checkpoint_schedule_uses_optimizer_steps() -> None:
    assert not runtime.should_save_optimizer_step(9, 10)
    assert runtime.should_save_optimizer_step(10, 10)
    assert not runtime.should_save_optimizer_step(10, 0)


def test_legacy_resume_contract_missing_new_fields_is_compatible() -> None:
    saved_contract = {
        key: value
        for key, value in runtime.build_resume_contract(config()).items()
        if key
        in {
            "target_image_size",
            "target_checkpoint",
            "drafter_architecture",
            "effective_global_batch_size",
            "gradient_accumulation_steps",
            "micro_global_batch_size",
        }
    }
    runtime.validate_resume_compatibility(
        None,
        config(),
        saved_contract=saved_contract,
    )


def test_max_step_cap_short_circuits_completed_resume() -> None:
    assert not runtime.has_reached_max_steps(0, 0)
    assert not runtime.has_reached_max_steps(179_999, 180_120)
    assert runtime.has_reached_max_steps(180_120, 180_120)
    assert runtime.has_reached_max_steps(180_121, 180_120)
    with pytest.raises(ValueError, match="global_step"):
        runtime.has_reached_max_steps(-1, 180_120)
