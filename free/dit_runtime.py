from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

from .drafter import FREEDrafter
from .dflash_parallel_drafter import DFlashParallelFREEDrafter
from .parallel_drafter import ParallelFREEDrafter
from .role_decoupled_dflash import RoleDecoupledDFlash
from .low_rank_role_specialization import LowRankRoleSpecializedDFlash
from .packed_free_refiner import PackedFREERefinerDFlash
from .schedules import FixedPosteriorDDPMSchedule, linear_beta_schedule
from .target_wrapper import TargetModelWrapper


def configure_torch_numeric_mode(config: dict[str, Any]) -> None:
    """Apply an explicit, reportable FP32 matmul mode for training or inference."""
    runtime = config.get("runtime", {})
    training = config.get("training", {})
    precision = str(
        runtime.get(
            "float32_matmul_precision",
            training.get("float32_matmul_precision", "highest"),
        )
    )
    if precision not in {"highest", "high", "medium"}:
        raise ValueError("float32_matmul_precision must be highest, high, or medium")
    torch.set_float32_matmul_precision(precision)
    allow_tf32 = bool(runtime.get("allow_tf32", training.get("allow_tf32", precision != "highest")))
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32


def _load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import module at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_dtype(name: str) -> torch.dtype:
    try:
        return {
            "fp32": torch.float32,
            "float32": torch.float32,
            "fp16": torch.float16,
            "float16": torch.float16,
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
        }[name.lower()]
    except KeyError as error:
        raise ValueError(f"unsupported dtype: {name}") from error


def _configure_role_packed_state_rerun(
    drafter: RoleDecoupledDFlash,
    free_config: dict[str, Any],
) -> None:
    """Apply the common packed-rerun policy shared by both Role wrappers."""
    drafter.omit_unused_terminal_coarse_prediction = bool(
        free_config.get("omit_unused_terminal_coarse_prediction", False)
    )
    drafter.packed_state_rerun_noise_mode = str(
        free_config.get("packed_state_rerun_noise_mode", "shared_causal")
    )
    drafter.check_packed_state_rerun_chain = bool(
        free_config.get("check_packed_state_rerun_chain", True)
    )


def load_target_from_config(config: dict[str, Any], device: torch.device) -> TargetModelWrapper:
    configure_torch_numeric_mode(config)
    target_config = config["target"]
    dit_root = Path(target_config.get("dit_root", "upstream/DiT-main"))
    models_path = dit_root / "models.py"
    if not models_path.exists():
        raise FileNotFoundError(
            f"official DiT models.py not found at {models_path}; see docs/REPRODUCING.md"
        )
    # Validate the multi-gigabyte checkpoint before constructing DiT-XL/2 so
    # configuration errors fail without allocating the full model.
    checkpoint_path = Path(target_config["checkpoint"])
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"target checkpoint not found: {checkpoint_path}")
    module = _load_module(models_path, "free_upstream_dit_models")
    model_name = target_config.get("model", "DiT-XL/2")
    if model_name not in module.DiT_models:
        raise KeyError(f"unknown official DiT model: {model_name}")
    image_size = int(target_config.get("image_size", 256))
    latent_size = image_size // 8
    model = module.DiT_models[model_name](
        input_size=latent_size,
        num_classes=int(target_config.get("num_classes", 1000)),
        class_dropout_prob=float(target_config.get("class_dropout_probability", 0.1)),
        learn_sigma=True,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "ema" in checkpoint:
        checkpoint = checkpoint["ema"]
    if not isinstance(checkpoint, dict):
        raise TypeError("target checkpoint must be a state dict or contain an 'ema' state dict")
    incompatible = model.load_state_dict(checkpoint, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"target checkpoint mismatch: {incompatible}")
    dtype = resolve_dtype(target_config.get("dtype", "fp32"))
    model.to(device=device, dtype=dtype).eval()
    schedule_config = config.get("schedule", {})
    steps = int(schedule_config.get("num_train_timesteps", 1000))
    betas = linear_beta_schedule(
        steps,
        float(schedule_config.get("beta_start", 1e-4)),
        float(schedule_config.get("beta_end", 2e-2)),
    )
    wrapper = TargetModelWrapper(model, FixedPosteriorDDPMSchedule(betas))
    wrapper.freeze_target()
    return wrapper


def load_drafter_from_config(
    config: dict[str, Any], target: TargetModelWrapper, device: torch.device
) -> torch.nn.Module:
    architecture = str(config.get("free", {}).get("drafter_architecture", "autoregressive"))
    if architecture == "autoregressive":
        drafter: FREEDrafter = FREEDrafter(target.target)
    elif architecture == "parallel":
        free_config = config.get("free", {})
        drafter = ParallelFREEDrafter(
            target.target,
            num_train_timesteps=target.schedule.num_train_timesteps,
            head_rank=int(free_config.get("parallel_head_rank", 16)),
        )
    elif architecture == "parallel_dflash":
        free_config = config.get("free", {})
        drafter = DFlashParallelFREEDrafter(
            target.target,
            target_hidden_layers=tuple(
                int(index) for index in free_config.get("target_hidden_layers", ())
            ),
            draft_depth=int(free_config.get("draft_depth", 1)),
            num_train_timesteps=target.schedule.num_train_timesteps,
            head_rank=int(free_config.get("parallel_head_rank", 16)),
        )
    elif architecture == "parallel_dflash_role_decoupled":
        free_config = config.get("free", {})
        base_drafter = DFlashParallelFREEDrafter(
            target.target,
            target_hidden_layers=tuple(
                int(index) for index in free_config.get("target_hidden_layers", ())
            ),
            draft_depth=int(free_config.get("draft_depth", 1)),
            num_train_timesteps=target.schedule.num_train_timesteps,
            head_rank=int(free_config.get("parallel_head_rank", 16)),
        )
        drafter = RoleDecoupledDFlash(base_drafter)
        _configure_role_packed_state_rerun(drafter, free_config)
    elif architecture == "parallel_dflash_role_low_rank":
        free_config = config.get("free", {})
        base_drafter = DFlashParallelFREEDrafter(
            target.target,
            target_hidden_layers=tuple(
                int(index) for index in free_config.get("target_hidden_layers", ())
            ),
            draft_depth=int(free_config.get("draft_depth", 1)),
            num_train_timesteps=target.schedule.num_train_timesteps,
            head_rank=int(free_config.get("parallel_head_rank", 16)),
        )
        initialize_from_base = bool(
            free_config.get("role_low_rank_initialize_from_base", False)
        )
        drafter = LowRankRoleSpecializedDFlash(
            base_drafter,
            role_rank=int(free_config.get("role_low_rank", 8)),
            role_alpha=float(free_config.get("role_low_rank_alpha", 8)),
            role_ranks=free_config.get("role_low_rank_by_module"),
            role_alphas=free_config.get("role_low_rank_alpha_by_module"),
            defer_adapter_init=initialize_from_base,
        )
        _configure_role_packed_state_rerun(drafter, free_config)
    elif architecture == "parallel_dflash_packed_free_refiner":
        free_config = config.get("free", {})
        base_drafter = DFlashParallelFREEDrafter(
            target.target,
            target_hidden_layers=tuple(
                int(index) for index in free_config.get("target_hidden_layers", ())
            ),
            draft_depth=int(free_config.get("draft_depth", 1)),
            num_train_timesteps=target.schedule.num_train_timesteps,
            head_rank=int(free_config.get("parallel_head_rank", 16)),
        )
        drafter = PackedFREERefinerDFlash(base_drafter, target.target)
        # Packed-FREE participates in the same deployed packed-rerun graph as
        # the frozen and Role-LoRA re-encoders.  Runtime-only policy fields are
        # not part of its checkpoint state_dict, so propagate them explicitly
        # before any evaluator readback or sampler execution.
        _configure_role_packed_state_rerun(drafter, free_config)
    else:
        raise ValueError(f"unsupported free.drafter_architecture: {architecture}")
    checkpoint_path = Path(config["free"]["drafter_checkpoint"])
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"drafter checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint_state = str(
        config.get("free", {}).get("checkpoint_state", "ema")
    )
    if checkpoint_state not in {"ema", "model"}:
        raise ValueError("free.checkpoint_state must be ema or model")
    if isinstance(checkpoint, dict) and checkpoint_state in checkpoint:
        checkpoint = checkpoint[checkpoint_state]
    elif isinstance(checkpoint, dict) and "ema" in checkpoint:
        checkpoint = checkpoint["ema"]
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        checkpoint = checkpoint["model"]
    if architecture == "parallel" and bool(
        config.get("free", {}).get("initialize_parallel_from_autoregressive", False)
    ):
        assert isinstance(drafter, ParallelFREEDrafter)
        drafter.load_autoregressive_state_dict(checkpoint)
    elif architecture == "parallel_dflash_role_decoupled" and bool(
        config.get("free", {}).get("role_decoupled_initialize_from_base", False)
    ):
        assert isinstance(drafter, RoleDecoupledDFlash)
        drafter.load_base_state_dict(checkpoint)
    elif architecture == "parallel_dflash_role_low_rank" and bool(
        config.get("free", {}).get("role_low_rank_initialize_from_base", False)
    ):
        assert isinstance(drafter, LowRankRoleSpecializedDFlash)
        drafter.load_base_state_dict(checkpoint)
    else:
        drafter.load_state_dict(checkpoint, strict=True)
    dtype = next(target.target.parameters()).dtype
    drafter = drafter.to(device=device, dtype=dtype).eval()
    if (isinstance(drafter, LowRankRoleSpecializedDFlash) and
            bool(free_config.get("role_low_rank_merge_for_inference", False))):
        drafter.merge_role_adapters_()
    return drafter


def make_initial_noise_and_labels(
    config: dict[str, Any], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Generator]:
    sampling = config["sampling"]
    target = config["target"]
    batch = int(sampling.get("batch_size", 1))
    image_size = int(target.get("image_size", 256))
    latent_size = image_size // 8
    seed = int(sampling.get("seed", 0))
    generator = torch.Generator(device=device).manual_seed(seed)
    dtype = resolve_dtype(target.get("dtype", "fp32"))
    latent = torch.randn((batch, 4, latent_size, latent_size), generator=generator, device=device, dtype=dtype)
    configured_labels = sampling.get("class_labels", [0])
    if len(configured_labels) == 1:
        configured_labels = configured_labels * batch
    if len(configured_labels) != batch:
        raise ValueError("sampling.class_labels must have length 1 or batch_size")
    labels = torch.tensor(configured_labels, device=device, dtype=torch.long)
    return latent, labels, generator
