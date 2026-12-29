from __future__ import annotations

import argparse
import copy
import os
import random
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from free.config import load_config
from free.dit_runtime import load_target_from_config
from free.dflash_parallel_drafter import DFlashParallelFREEDrafter
from free.drafter import FREEDrafter
from free.losses import FREELossOutput, free_training_loss
from free.parallel_drafter import ParallelFREEDrafter
from free.role_decoupled_dflash import RoleDecoupledDFlash
from free.low_rank_role_specialization import LowRankRoleSpecializedDFlash
from free.packed_free_refiner import PackedFREERefinerDFlash
from free.parallel_training import (
    build_parallel_teacher_batch,
    build_parallel_teacher_input,
    weighted_parallel_noise_loss,
)
from free.training_runtime import (
    build_resume_contract,
    checkpoint_progress,
    has_reached_max_steps,
    resolve_batch_layout,
    resolve_resume_cursor,
    should_save_optimizer_step,
    validate_resume_compatibility,
)


def update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        model_parameters = dict(model.named_parameters())
        for name, ema_parameter in ema.named_parameters():
            ema_parameter.mul_(decay).add_(model_parameters[name], alpha=1.0 - decay)


def save_checkpoint(
    path: Path,
    *,
    drafter: torch.nn.Module,
    ema: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    global_step: int,
    completed_epoch: int,
    resume_epoch: int,
    micro_batches_consumed_in_epoch: int,
    config: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": drafter.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "global_step": global_step,
            "completed_epoch": completed_epoch,
            "resume_epoch": resume_epoch,
            "micro_batches_consumed_in_epoch": micro_batches_consumed_in_epoch,
            "resume_contract": build_resume_contract(config),
            "config": config,
        },
        temporary,
    )
    os.replace(temporary, path)


def save_selection_checkpoint(
    path: Path,
    *,
    drafter: torch.nn.Module,
    ema: torch.nn.Module,
    global_step: int,
    config: dict,
) -> None:
    """Save an inference-only snapshot for checkpoint selection.

    These snapshots intentionally omit the optimizer and dataloader position.
    They are suitable for comparing intermediate training steps, but they must
    not be used as resume checkpoints (resuming mid-epoch without restoring the
    iterator would silently change the training trajectory).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": drafter.state_dict(),
            "ema": ema.state_dict(),
            "global_step": global_step,
            "config": config,
            "selection_checkpoint": True,
            "resume_supported": False,
        },
        temporary,
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the one-block FREE drafter")
    parser.add_argument("--config", required=True)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--check-nan", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    training = config["training"]
    float32_matmul_precision = str(training.get("float32_matmul_precision", "highest"))
    if float32_matmul_precision not in {"highest", "high", "medium"}:
        raise ValueError(
            "training.float32_matmul_precision must be one of: highest, high, medium"
        )
    torch.set_float32_matmul_precision(float32_matmul_precision)
    allow_tf32 = bool(training.get("allow_tf32", float32_matmul_precision != "highest"))
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    autocast_name = str(training.get("autocast_dtype", "none")).lower()
    autocast_dtype = {
        "none": None,
        "fp32": None,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
    }.get(autocast_name)
    if autocast_name not in {"none", "fp32", "bf16", "bfloat16", "fp16", "float16"}:
        raise ValueError(f"unsupported training.autocast_dtype: {autocast_name}")
    seed = int(config["sampling"].get("seed", 0))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    required_world_size = training.get("required_world_size")
    if required_world_size is not None and world_size != int(required_world_size):
        raise ValueError(
            "training world-size contract violated: "
            f"required={int(required_world_size)}, actual={world_size}"
        )
    distributed = world_size > 1
    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("distributed FREE training requires CUDA")
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        rank = 0
        local_rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast_enabled = device.type == "cuda" and autocast_dtype is not None
    process_seed = seed * world_size + rank
    random.seed(process_seed)
    torch.manual_seed(process_seed)

    try:
        from diffusers import AutoencoderKL
        from torch.utils.data import DataLoader, DistributedSampler, Subset
        from torchvision import datasets, transforms
    except ImportError as error:
        raise RuntimeError("training requires the project [dit] dependencies") from error

    target = load_target_from_config(config, device)
    architecture = str(config.get("free", {}).get("drafter_architecture", "autoregressive"))
    if architecture == "autoregressive":
        drafter_model: FREEDrafter = FREEDrafter(target.target)
    elif architecture == "parallel":
        drafter_model = ParallelFREEDrafter(
            target.target,
            num_train_timesteps=target.schedule.num_train_timesteps,
            head_rank=int(config["free"].get("parallel_head_rank", 16)),
        )
    elif architecture == "parallel_dflash":
        drafter_model = DFlashParallelFREEDrafter(
            target.target,
            target_hidden_layers=tuple(
                int(index)
                for index in config["free"].get("target_hidden_layers", ())
            ),
            draft_depth=int(config["free"].get("draft_depth", 1)),
            num_train_timesteps=target.schedule.num_train_timesteps,
            head_rank=int(config["free"].get("parallel_head_rank", 16)),
        )
    elif architecture == "parallel_dflash_role_decoupled":
        base_drafter = DFlashParallelFREEDrafter(
            target.target,
            target_hidden_layers=tuple(
                int(index)
                for index in config["free"].get("target_hidden_layers", ())
            ),
            draft_depth=int(config["free"].get("draft_depth", 1)),
            num_train_timesteps=target.schedule.num_train_timesteps,
            head_rank=int(config["free"].get("parallel_head_rank", 16)),
        )
        drafter_model = RoleDecoupledDFlash(base_drafter)
    elif architecture == "parallel_dflash_role_low_rank":
        base_drafter = DFlashParallelFREEDrafter(
            target.target,
            target_hidden_layers=tuple(
                int(index)
                for index in config["free"].get("target_hidden_layers", ())
            ),
            draft_depth=int(config["free"].get("draft_depth", 1)),
            num_train_timesteps=target.schedule.num_train_timesteps,
            head_rank=int(config["free"].get("parallel_head_rank", 16)),
        )
        role_kwargs = {
            "role_rank": int(config["free"].get("role_low_rank", 8)),
            "role_alpha": float(config["free"].get("role_low_rank_alpha", 8)),
            "defer_adapter_init": True,
        }
        # Keep the uniform Role-LoRA path compatible with older production
        # modules.  The optional PEFT extensions are passed only when a config
        # actually requests them; the effect sweep below uses uniform Rank 8.
        optional_role_kwargs = {
            "role_ranks": config["free"].get("role_low_rank_by_module"),
            "role_alphas": config["free"].get("role_low_rank_alpha_by_module"),
        }
        role_kwargs.update(
            {
                name: value
                for name, value in optional_role_kwargs.items()
                if value is not None
            }
        )
        drafter_model = LowRankRoleSpecializedDFlash(base_drafter, **role_kwargs)
    elif architecture == "parallel_dflash_packed_free_refiner":
        base_drafter = DFlashParallelFREEDrafter(
            target.target,
            target_hidden_layers=tuple(
                int(index)
                for index in config["free"].get("target_hidden_layers", ())
            ),
            draft_depth=int(config["free"].get("draft_depth", 1)),
            num_train_timesteps=target.schedule.num_train_timesteps,
            head_rank=int(config["free"].get("parallel_head_rank", 16)),
        )
        drafter_model = PackedFREERefinerDFlash(base_drafter, target.target)
    else:
        raise ValueError(f"unsupported free.drafter_architecture: {architecture}")

    resume_checkpoint = training.get("resume_checkpoint")
    resume_available = bool(resume_checkpoint and Path(resume_checkpoint).is_file())
    initial_checkpoint = training.get("initial_drafter_checkpoint")
    is_parallel = architecture in {
        "parallel", "parallel_dflash",
        "parallel_dflash_role_decoupled",
        "parallel_dflash_role_low_rank",
        "parallel_dflash_packed_free_refiner",
    }
    if is_parallel and initial_checkpoint and not resume_available:
        initial_path = Path(initial_checkpoint)
        if not initial_path.is_file():
            raise FileNotFoundError(
                f"parallel initial drafter checkpoint not found: {initial_path}"
            )
        initial_payload = torch.load(initial_path, map_location="cpu", weights_only=True)
        initial_branch = str(training.get("initial_checkpoint_state", "ema"))
        if isinstance(initial_payload, dict) and initial_branch in initial_payload:
            initial_state = initial_payload[initial_branch]
        else:
            initial_state = initial_payload
        if not isinstance(initial_state, dict):
            raise TypeError("initial drafter checkpoint must contain a state dict")
        if architecture == "parallel":
            assert isinstance(drafter_model, ParallelFREEDrafter)
            drafter_model.load_autoregressive_state_dict(initial_state)
        elif architecture == "parallel_dflash_role_decoupled":
            assert isinstance(drafter_model, RoleDecoupledDFlash)
            drafter_model.load_base_state_dict(initial_state)
        elif architecture == "parallel_dflash_role_low_rank":
            assert isinstance(drafter_model, LowRankRoleSpecializedDFlash)
            drafter_model.load_base_state_dict(initial_state)
        elif architecture == "parallel_dflash_packed_free_refiner":
            assert isinstance(drafter_model, PackedFREERefinerDFlash)
            drafter_model.load_base_state_dict(initial_state)
        else:
            assert isinstance(drafter_model, DFlashParallelFREEDrafter)
            drafter_model.load_state_dict(initial_state, strict=True)
        if rank == 0:
            print(f"initialized parallel drafter from {initial_path}", flush=True)
    if architecture == "parallel_dflash_packed_free_refiner" and not resume_available:
        assert isinstance(drafter_model, PackedFREERefinerDFlash)
        free_checkpoint = training.get("initial_free_refiner_checkpoint")
        if not free_checkpoint:
            raise ValueError(
                "Packed FREE training requires initial_free_refiner_checkpoint"
            )
        free_path = Path(free_checkpoint)
        if not free_path.is_file():
            raise FileNotFoundError(f"FREE refiner checkpoint not found: {free_path}")
        free_payload = torch.load(free_path, map_location="cpu", weights_only=True)
        free_branch = str(training.get("initial_free_refiner_checkpoint_state", "ema"))
        free_state = (
            free_payload[free_branch]
            if isinstance(free_payload, dict) and free_branch in free_payload
            else free_payload
        )
        if not isinstance(free_state, dict):
            raise TypeError("FREE refiner checkpoint must contain a state dict")
        drafter_model.load_free_refiner_state_dict(free_state)
        if rank == 0:
            print(f"initialized packed FREE refiner from {free_path}", flush=True)
    if architecture == "parallel_dflash_role_low_rank" and resume_available:
        assert isinstance(drafter_model, LowRankRoleSpecializedDFlash)
        # Resume checkpoints already contain adapter weights, but the module
        # structure must exist before optimizer construction/state loading.
        drafter_model.install_role_adapters()

    drafter_model = drafter_model.to(
        device=device, dtype=next(target.parameters()).dtype
    )
    drafter_model.train()
    if distributed:
        if isinstance(drafter_model, RoleDecoupledDFlash):
            raise ValueError("role adaptation requires one GPU")
        drafter: torch.nn.Module = DistributedDataParallel(
            drafter_model,
            device_ids=[local_rank],
            broadcast_buffers=False,
        )
    else:
        drafter = drafter_model
    if isinstance(drafter_model, RoleDecoupledDFlash):
        drafter_model.freeze_coarse_drafter()
    elif isinstance(drafter_model, DFlashParallelFREEDrafter):
        drafter_model.assert_dflash_trainable_contract()
    elif isinstance(drafter_model, ParallelFREEDrafter):
        drafter_model.assert_parallel_trainable_contract()
    else:
        drafter_model.assert_trainable_contract()
    trainable_parameter_count = drafter_model.trainable_parameter_count()
    expected_trainable_parameters = training.get("expected_trainable_parameters")
    if expected_trainable_parameters is not None and trainable_parameter_count != int(
        expected_trainable_parameters
    ):
        raise RuntimeError(
            "unexpected FREE drafter trainable parameter count: "
            f"actual={trainable_parameter_count:,}, expected={int(expected_trainable_parameters):,}"
        )
    if rank == 0:
        total_parameter_count = sum(parameter.numel() for parameter in drafter_model.parameters())
        print(
            f"drafter parameters trainable={trainable_parameter_count:,} total={total_parameter_count:,}",
            flush=True,
        )
        print(
            "numeric mode "
            f"float32_matmul_precision={torch.get_float32_matmul_precision()} "
            f"allow_tf32={torch.backends.cuda.matmul.allow_tf32} "
            f"autocast_dtype={autocast_name}",
            flush=True,
        )
    ema = copy.deepcopy(drafter_model).eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    learning_rate = float(training.get("learning_rate", 1e-4))
    optimizer_parameters = [
        parameter for parameter in drafter.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        optimizer_parameters,
        lr=learning_rate,
        weight_decay=float(training.get("weight_decay", 0.0)),
    )
    image_size = int(config["target"].get("image_size", 256))
    transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ]
    )
    dataset = datasets.ImageFolder(training["data_root"], transform=transform)
    fraction = float(training.get("subset_fraction", 0.3))
    subset_size = max(1, int(len(dataset) * fraction))
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:subset_size].tolist()
    subset = Subset(dataset, indices)
    sampler = (
        DistributedSampler(
            subset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=True,
        )
        if distributed
        else None
    )
    batch_layout = resolve_batch_layout(training, world_size)
    global_batch_size = batch_layout.effective_global_batch_size
    gradient_accumulation_steps = batch_layout.gradient_accumulation_steps
    loader = DataLoader(
        subset,
        batch_size=batch_layout.per_rank_micro_batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=int(training.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    usable_micro_batches_per_epoch = (
        len(loader) // gradient_accumulation_steps
    ) * gradient_accumulation_steps
    if usable_micro_batches_per_epoch == 0:
        raise ValueError(
            "training dataset does not contain one complete gradient-accumulation group"
        )
    if rank == 0:
        print(
            "batch layout "
            f"effective_global={batch_layout.effective_global_batch_size} "
            f"micro_global={batch_layout.micro_global_batch_size} "
            f"per_rank_micro={batch_layout.per_rank_micro_batch_size} "
            f"gradient_accumulation_steps={gradient_accumulation_steps} "
            f"usable_micro_batches_per_epoch={usable_micro_batches_per_epoch}",
            flush=True,
        )
    vae = AutoencoderKL.from_pretrained(training["vae"]).to(device).eval()
    for parameter in vae.parameters():
        parameter.requires_grad_(False)

    max_steps = int(training.get("max_steps", 0))
    selection_checkpoint_steps = tuple(
        sorted({int(step) for step in training.get("selection_checkpoint_steps", ())})
    )
    selection_checkpoint_step_set = set(selection_checkpoint_steps)
    selection_checkpoint_pattern = training.get("selection_checkpoint_pattern")
    if selection_checkpoint_steps:
        if not selection_checkpoint_pattern:
            raise ValueError(
                "training.selection_checkpoint_pattern is required when "
                "selection_checkpoint_steps is nonempty"
            )
        if any(step <= 0 for step in selection_checkpoint_steps):
            raise ValueError("selection checkpoint steps must be positive")
        if max_steps and selection_checkpoint_steps[-1] > max_steps:
            raise ValueError(
                "selection checkpoint steps cannot exceed training.max_steps"
            )
        try:
            rendered_selection_paths = [
                str(selection_checkpoint_pattern).format(step=step)
                for step in selection_checkpoint_steps
            ]
        except (KeyError, ValueError) as error:
            raise ValueError(
                "training.selection_checkpoint_pattern must accept {step}"
            ) from error
        if len(set(rendered_selection_paths)) != len(rendered_selection_paths):
            raise ValueError(
                "training.selection_checkpoint_pattern must produce one path per step"
            )
    parallel_length = int(
        training.get(
            "parallel_draft_length", config.get("free", {}).get("draft_length", 8)
        )
    )
    if is_parallel and parallel_length <= 0:
        raise ValueError("training.parallel_draft_length must be positive")
    parallel_supervision = str(training.get("parallel_supervision", "random_one"))
    if parallel_supervision not in {"random_one", "weighted_all"}:
        raise ValueError(
            "training.parallel_supervision must be random_one or weighted_all"
        )
    if not is_parallel and parallel_supervision != "random_one":
        raise ValueError("weighted_all supervision requires a parallel drafter")
    parallel_head_loss_weights = tuple(
        float(value)
        for value in training.get(
            "parallel_head_loss_weights", [1.0] * parallel_length
        )
    )
    if len(parallel_head_loss_weights) != parallel_length:
        raise ValueError(
            "training.parallel_head_loss_weights must match parallel_draft_length"
        )
    parallel_teacher_position_chunk_size = int(
        training.get("parallel_teacher_position_chunk_size", 1)
    )
    if parallel_teacher_position_chunk_size <= 0:
        raise ValueError(
            "training.parallel_teacher_position_chunk_size must be positive"
        )
    if rank == 0 and is_parallel:
        print(
            "parallel supervision "
            f"mode={parallel_supervision} length={parallel_length} "
            f"weights={parallel_head_loss_weights} "
            f"teacher_position_chunk_size={parallel_teacher_position_chunk_size}",
            flush=True,
        )
    global_step = 0
    start_epoch = 0
    resume_micro_batches_consumed = 0
    if resume_checkpoint:
        resume_path = Path(resume_checkpoint)
        if resume_path.is_file():
            payload = torch.load(resume_path, map_location="cpu", weights_only=False)
            if bool(payload.get("selection_checkpoint", False)):
                raise ValueError(
                    "selection checkpoints are inference-only and cannot be resumed"
                )
            saved_config = payload.get("config", {})
            validate_resume_compatibility(
                saved_config if isinstance(saved_config, dict) else None,
                config,
                saved_contract=(
                    payload.get("resume_contract")
                    if isinstance(payload.get("resume_contract"), dict)
                    else None
                ),
            )
            drafter_model.load_state_dict(payload["model"], strict=True)
            ema.load_state_dict(payload["ema"], strict=True)
            optimizer.load_state_dict(payload["optimizer"])
            global_step = int(payload.get("global_step", 0))
            resume_cursor = resolve_resume_cursor(payload)
            start_epoch = resume_cursor.start_epoch
            resume_micro_batches_consumed = (
                resume_cursor.micro_batches_consumed_in_epoch
            )
            if resume_micro_batches_consumed % gradient_accumulation_steps:
                raise ValueError(
                    "resume microbatch cursor must be on an optimizer-step boundary: "
                    f"cursor={resume_micro_batches_consumed}, "
                    f"gradient_accumulation_steps={gradient_accumulation_steps}"
                )
            if resume_micro_batches_consumed > usable_micro_batches_per_epoch:
                raise ValueError(
                    "resume microbatch cursor exceeds the current epoch: "
                    f"cursor={resume_micro_batches_consumed}, "
                    f"usable={usable_micro_batches_per_epoch}"
                )
            if rank == 0:
                print(
                    f"resumed {resume_path} at epoch={start_epoch} "
                    f"microbatch={resume_micro_batches_consumed} "
                    f"global_step={global_step}",
                    flush=True,
                )
    null_label = int(config["target"].get("num_classes", 1000))
    epochs = int(training.get("epochs", 1))
    completed_epoch = start_epoch - 1
    timing_warmup_steps = int(training.get("timing_warmup_steps", 0))
    timing_start: float | None = None
    timing_start_step = 0
    save_every_steps = int(training.get("save_every_steps", 0))
    if save_every_steps < 0:
        raise ValueError("training.save_every_steps must be non-negative")
    final_resume_epoch = start_epoch
    final_resume_micro_batches = resume_micro_batches_consumed
    stop_before_first_batch = has_reached_max_steps(global_step, max_steps)
    if rank == 0 and stop_before_first_batch:
        print(
            f"max_steps already reached at resume: "
            f"global_step={global_step} max_steps={max_steps}; no update performed",
            flush=True,
        )
    epoch_stop = start_epoch if stop_before_first_batch else epochs
    for epoch in range(start_epoch, epoch_stop):
        if sampler is not None:
            sampler.set_epoch(epoch)
        skipped_micro_batches = (
            resume_micro_batches_consumed if epoch == start_epoch else 0
        )
        for micro_batch_index, (images, labels) in enumerate(loader):
            if micro_batch_index >= usable_micro_batches_per_epoch:
                break
            if micro_batch_index < skipped_micro_batches:
                continue
            accumulation_index = micro_batch_index % gradient_accumulation_steps
            optimizer_step_boundary = (
                accumulation_index == gradient_accumulation_steps - 1
            )
            if accumulation_index == 0:
                optimizer.zero_grad(set_to_none=True)
            if global_step == timing_warmup_steps and accumulation_index == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                if distributed:
                    dist.barrier()
                timing_start = time.perf_counter()
                timing_start_step = global_step
            sync_context = (
                drafter.no_sync()
                if distributed and not optimizer_step_boundary
                else None
            )
            if sync_context is not None:
                # DDP requires the forward as well as backward to run inside
                # no_sync(). Any exception aborts this training process, so
                # there is no subsequent step that can observe the temporary
                # require_backward_grad_sync=False state.
                sync_context.__enter__()
            images = images.to(device)
            labels = labels.to(device)
            dropped = torch.rand(labels.shape, device=device) < float(
                training.get("label_dropout_probability", 0.1)
            )
            labels = torch.where(dropped, torch.full_like(labels, null_label), labels)
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_enabled,
            ):
                with torch.no_grad():
                    latent = vae.encode(images).latent_dist.sample().mul_(0.18215)
                    minimum_timestep = parallel_length if is_parallel else 1
                    timestep = torch.randint(
                        minimum_timestep,
                        target.schedule.num_train_timesteps,
                        (latent.shape[0],),
                        device=device,
                    )
                    noisy = target.schedule.q_sample(latent, timestep, torch.randn_like(latent))
                    first_stats, first_prediction = target.predict_transition_statistics(
                        noisy,
                        timestep,
                        labels,
                        capture_hidden_layers=(
                            tuple(
                                getattr(drafter_model, "target_hidden_layers", ())
                            )
                            or None
                        ),
                    )
                    intermediate = target.schedule.sample_transition(first_stats, timestep)
                    next_timestep = timestep - 1
                parallel_position: int | None = None
                per_head_mse: torch.Tensor | None = None
                if is_parallel:
                    offsets = torch.arange(
                        1,
                        parallel_length + 1,
                        device=device,
                        dtype=timestep.dtype,
                    )
                    draft_timesteps = timestep.unsqueeze(1) - offsets.unsqueeze(0)
                    prediction = drafter(
                        intermediate,
                        first_prediction.feature,
                        draft_timesteps,
                        labels,
                        target_hidden_features=(
                            first_prediction.target_hidden_features
                        ),
                    )
                    if parallel_supervision == "weighted_all":
                        teacher_batch = build_parallel_teacher_batch(
                            target.schedule,
                            intermediate,
                            prediction.epsilon,
                            draft_timesteps,
                        )
                        if isinstance(drafter_model, RoleDecoupledDFlash):
                            if first_prediction.target_hidden_features is None:
                                raise ValueError(
                                    "role-decoupled training requires Target hidden features"
                                )
                            prediction = drafter_model.reencode_parallel(
                                coarse_latents=teacher_batch.latents,
                                previous_feature=first_prediction.feature,
                                timesteps=draft_timesteps,
                                labels=labels,
                                target_hidden_features=tuple(
                                    first_prediction.target_hidden_features
                                ),
                            )
                        reference_epsilon_chunks: list[torch.Tensor] = []
                        for position_start in range(
                            0,
                            parallel_length,
                            parallel_teacher_position_chunk_size,
                        ):
                            position_end = min(
                                position_start + parallel_teacher_position_chunk_size,
                                parallel_length,
                            )
                            position_count = position_end - position_start
                            teacher_latents = teacher_batch.latents[
                                :, position_start:position_end
                            ].reshape(
                                latent.shape[0] * position_count,
                                *latent.shape[1:],
                            )
                            teacher_timesteps = teacher_batch.timesteps[
                                :, position_start:position_end
                            ].reshape(-1)
                            teacher_labels = labels.unsqueeze(1).expand(
                                -1, position_count
                            ).reshape(-1)
                            with torch.no_grad():
                                _, teacher_reference = (
                                    target.predict_transition_statistics(
                                        teacher_latents,
                                        teacher_timesteps,
                                        teacher_labels,
                                    )
                                )
                            reference_epsilon_chunks.append(
                                teacher_reference.epsilon.reshape(
                                    latent.shape[0],
                                    position_count,
                                    *teacher_reference.epsilon.shape[1:],
                                ).detach()
                            )
                        reference_epsilon = torch.cat(
                            reference_epsilon_chunks, dim=1
                        )
                        weighted_noise, per_head_mse, _ = (
                            weighted_parallel_noise_loss(
                                prediction.epsilon,
                                reference_epsilon,
                                parallel_head_loss_weights,
                            )
                        )
                        zero = weighted_noise.new_zeros(())
                        loss = FREELossOutput(
                            total=weighted_noise,
                            noise=weighted_noise,
                            feature=zero,
                            smooth=zero,
                        )
                    else:
                        parallel_position = int(
                            torch.randint(parallel_length, (1,), device=device).item()
                        )
                        teacher_input = build_parallel_teacher_input(
                            target.schedule,
                            intermediate,
                            prediction.epsilon,
                            draft_timesteps,
                            parallel_position,
                        )
                        with torch.no_grad():
                            _, reference = target.predict_transition_statistics(
                                teacher_input.latent, teacher_input.timestep, labels
                            )
                        predicted_epsilon = prediction.epsilon[:, parallel_position]
                        predicted_feature = prediction.feature[:, parallel_position]
                else:
                    with torch.no_grad():
                        _, reference = target.predict_transition_statistics(
                            intermediate, next_timestep, labels
                        )
                    prediction = drafter(
                        intermediate, first_prediction.feature, next_timestep, labels
                    )
                    predicted_epsilon = prediction.epsilon
                    predicted_feature = prediction.feature
            if not (is_parallel and parallel_supervision == "weighted_all"):
                loss = free_training_loss(
                    predicted_epsilon,
                    reference.epsilon.detach(),
                    predicted_feature,
                    reference.feature.detach(),
                    feature_weight=float(training.get("feature_weight", 0.5)),
                    smooth_weight=float(training.get("smooth_weight", 0.005)),
                    smooth_l1_beta=float(training.get("smooth_l1_beta", 1.0)),
                )
            if args.check_nan and not torch.isfinite(loss.total):
                raise FloatingPointError(f"non-finite loss at step {global_step}")
            (loss.total / gradient_accumulation_steps).backward()
            if sync_context is not None:
                sync_context.__exit__(None, None, None)
            if not optimizer_step_boundary:
                continue
            gradient_norm = torch.nn.utils.clip_grad_norm_(drafter.parameters(), float("inf"))
            optimizer.step()
            update_ema(ema, drafter_model, float(training.get("ema_decay", 0.9999)))
            log_this_step = args.debug or global_step % int(
                training.get("log_interval", 50)
            ) == 0
            logged_head_mse = per_head_mse.detach().clone() if per_head_mse is not None else None
            if log_this_step and distributed and logged_head_mse is not None:
                dist.all_reduce(logged_head_mse, op=dist.ReduceOp.SUM)
                logged_head_mse.div_(world_size)
            if rank == 0 and log_this_step:
                memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
                head_metrics = (
                    ""
                    if logged_head_mse is None
                    else "".join(
                        f" mse@{index + 1}={value.item():.6f}"
                        for index, value in enumerate(logged_head_mse)
                    )
                )
                print(
                    f"epoch={epoch} step={global_step} total={loss.total.item():.6f} noise={loss.noise.item():.6f} "
                    f"feature={loss.feature.item():.6f} smooth={loss.smooth.item():.6f} "
                    f"grad={float(gradient_norm):.4f} gpu_bytes={memory}"
                    + (
                        f" parallel_position={parallel_position}"
                        if parallel_position is not None
                        else ""
                    )
                    + head_metrics,
                    flush=True,
                )
            global_step += 1
            save_selection_now = global_step in selection_checkpoint_step_set
            if rank == 0 and save_selection_now:
                selection_path = Path(
                    str(selection_checkpoint_pattern).format(step=global_step)
                )
                save_selection_checkpoint(
                    selection_path,
                    drafter=drafter_model,
                    ema=ema,
                    global_step=global_step,
                    config=config,
                )
                print(
                    f"saved selection checkpoint step={global_step} path={selection_path}",
                    flush=True,
                )
            if distributed and save_selection_now:
                dist.barrier()
            save_latest_now = should_save_optimizer_step(
                global_step, save_every_steps
            )
            if save_latest_now:
                progress = checkpoint_progress(
                    epoch=epoch,
                    micro_batches_consumed=micro_batch_index + 1,
                    usable_micro_batches=usable_micro_batches_per_epoch,
                )
                if rank == 0:
                    latest_path = Path(
                        training.get(
                            "latest_checkpoint", training["output_checkpoint"]
                        )
                    )
                    save_checkpoint(
                        latest_path,
                        drafter=drafter_model,
                        ema=ema,
                        optimizer=optimizer,
                        global_step=global_step,
                        completed_epoch=progress.completed_epoch,
                        resume_epoch=progress.resume_epoch,
                        micro_batches_consumed_in_epoch=(
                            progress.micro_batches_consumed_in_epoch
                        ),
                        config=config,
                    )
                    print(
                        f"saved optimizer checkpoint step={global_step} "
                        f"path={latest_path}",
                        flush=True,
                    )
                if distributed:
                    dist.barrier()
            if max_steps and global_step >= max_steps and timing_start is not None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                if distributed:
                    dist.barrier()
                timing_elapsed = time.perf_counter() - timing_start
                measured_steps = global_step - timing_start_step
                if rank == 0:
                    seconds_per_step = timing_elapsed / measured_steps
                    images_per_second = global_batch_size / seconds_per_step
                    print(
                        "benchmark "
                        f"measured_steps={measured_steps} elapsed={timing_elapsed:.6f} "
                        f"seconds_per_step={seconds_per_step:.6f} "
                        f"images_per_second={images_per_second:.3f}",
                        flush=True,
                    )
            if max_steps and global_step >= max_steps:
                progress = checkpoint_progress(
                    epoch=epoch,
                    micro_batches_consumed=micro_batch_index + 1,
                    usable_micro_batches=usable_micro_batches_per_epoch,
                )
                completed_epoch = progress.completed_epoch
                final_resume_epoch = progress.resume_epoch
                final_resume_micro_batches = (
                    progress.micro_batches_consumed_in_epoch
                )
                break
        if max_steps and global_step >= max_steps:
            break
        completed_epoch = epoch
        final_resume_epoch = epoch + 1
        final_resume_micro_batches = 0
        resume_micro_batches_consumed = 0
        if rank == 0 and (epoch + 1) % int(training.get("save_every_epochs", 1)) == 0:
            save_checkpoint(
                Path(training.get("latest_checkpoint", training["output_checkpoint"])),
                drafter=drafter_model,
                ema=ema,
                optimizer=optimizer,
                global_step=global_step,
                completed_epoch=epoch,
                resume_epoch=epoch + 1,
                micro_batches_consumed_in_epoch=0,
                config=config,
            )
            print(f"saved epoch checkpoint after epoch {epoch}", flush=True)
        if distributed:
            dist.barrier()
    output = Path(training["output_checkpoint"])
    if rank == 0 and bool(training.get("save_final_checkpoint", True)):
        save_checkpoint(
            output,
            drafter=drafter_model,
            ema=ema,
            optimizer=optimizer,
            global_step=global_step,
            completed_epoch=completed_epoch,
            resume_epoch=final_resume_epoch,
            micro_batches_consumed_in_epoch=final_resume_micro_batches,
            config=config,
        )
        print(f"saved {output}", flush=True)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
