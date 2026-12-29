from __future__ import annotations
'U3 fixed-global-workload strong-scaling evaluator.\n\nRun this file with torchrun at G in {1,2,4,8}.  The global workload remains\nB=1, H=8; only the eight packed verification proposals are partitioned as\n8/4/2/1 proposal slots per rank.  All instrumentation is evaluator-local and\ndoes not alter the production sampler, verifier, or distributed-target files.\n'
import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import statistics
import sys
import time
from collections.abc import Mapping
from typing import Any
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from free.config import load_config
from free.distributed_target import balanced_local_slice
from free.dit_runtime import load_drafter_from_config, load_target_from_config, make_initial_noise_and_labels
from free.sampler import sample_free_strict, sample_target
from free.schedules import TransitionStatistics
from free.target_wrapper import TargetModelWrapper
from free.types import ModelPrediction
BATCH_SIZE = 1
HORIZON = 8
GUIDANCE_SCALE = 1.5
METHODS = ('target', 'free180', 'reload_role7000')
ALLOWED_WORLD_SIZES = (1, 2, 4, 8)
IMPLEMENTATION_FILES = ('free/sampler.py', 'free/rollout.py', 'free/verification.py', 'free/distributed_target.py', 'free/dit_runtime.py', 'free/dflash_parallel_drafter.py', 'free/role_decoupled_dflash.py', 'free/low_rank_role_specialization.py')
COMMAND_SHUTDOWN = 0
COMMAND_RESET_METRICS = -1
COMMAND_REPORT_METRICS = -2
M_INVOCATIONS = 0
M_SAMPLE_FORWARDS = 1
M_CFG_SAMPLE_FORWARDS = 2
M_COMMUNICATION = 3
M_BROADCAST = 4
M_ALL_GATHER = 5
M_TARGET_HOST = 6
M_BASELINE_ALLOCATED = 7
M_BASELINE_RESERVED = 8
M_PEAK_ALLOCATED = 9
M_PEAK_RESERVED = 10
METRIC_COUNT = 11

def canonical_config(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)

def file_metadata(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {'path': path.name, 'bytes': path.stat().st_size}

def checkpoint_metadata(path: Path, *, required_state: str, expected_step: int, expected_initial_token: str | None=None) -> dict[str, object]:
    metadata = file_metadata(path)
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(payload, Mapping):
        raise TypeError(f'checkpoint is not a mapping: {path}')
    if required_state not in payload:
        raise ValueError(f'checkpoint lacks {required_state!r}: {path}')
    step = int(payload.get('global_step', -1))
    if step != expected_step:
        raise ValueError(f'checkpoint step mismatch: {path}: {step} != {expected_step}')
    config = payload.get('config')
    training = config.get('training') if isinstance(config, Mapping) else None
    initial = training.get('initial_drafter_checkpoint') if isinstance(training, Mapping) else None
    if expected_initial_token is not None and (initial is None or expected_initial_token not in Path(str(initial)).name):
        raise ValueError(f'checkpoint initial base does not contain {expected_initial_token}: {path}: {initial}')
    state = payload[required_state]
    if not isinstance(state, Mapping) or not any((isinstance(value, torch.Tensor) for value in state.values())):
        raise TypeError(f'checkpoint state has no tensors: {path}:{required_state}')
    metadata.update({'required_state': required_state, 'stored_global_step': step, 'training_initial_drafter_checkpoint': None if initial is None else Path(initial).name, 'top_level_keys': sorted((str(key) for key in payload))})
    del state, payload
    gc.collect()
    return metadata

def _normalize_bank_pairs(value: object, section: str) -> list[dict[str, int]]:
    if not isinstance(value, list):
        value = [value]
    output: list[dict[str, int]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise TypeError(f'bank {section}[{index}] must be a mapping')
        stored_index = item.get('sample_index')
        if stored_index is not None and int(stored_index) != index:
            raise ValueError(f'bank {section}[{index}] sample_index mismatch')
        label_value = item.get('class_label', item.get('label'))
        if label_value is None:
            raise KeyError(f'bank {section}[{index}] lacks class_label/label')
        seed, label = (int(item['seed']), int(label_value))
        if seed <= 0 or not 0 <= label < 1000:
            raise ValueError(f'invalid seed/label in bank {section}[{index}]')
        output.append({'seed': seed, 'label': label})
    return output

def load_locked_bank(path: Path) -> tuple[dict[str, object], list[dict[str, int]], list[dict[str, int]]]:
    raw = path.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise TypeError('locked bank must be a JSON object')
    if payload.get('selection_permitted') is not False:
        raise ValueError('U3 bank must explicitly forbid model/config selection')
    if 'warmup' not in payload or 'measured' not in payload:
        raise ValueError('U3 bank must contain warmup and measured sections')
    warmup = _normalize_bank_pairs(payload['warmup'], 'warmup')
    measured = _normalize_bank_pairs(payload['measured'], 'measured')
    if len(measured) < 32:
        raise ValueError('the pre-locked U3 bank must contain at least 32 timing pairs')
    pairs = [(item['seed'], item['label']) for item in warmup + measured]
    if len(pairs) != len(set(pairs)):
        raise ValueError('U3 warmup/measured pairs overlap')
    return ({'path': path.name, 'bytes': len(raw), 'namespace': payload.get('namespace'), 'warmup_namespace': payload.get('warmup_namespace'), 'measured_count': len(measured), 'warmup_count': len(warmup), 'selection_permitted': False}, warmup, measured)

class RankTelemetry:

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.reset()

    def reset(self) -> None:
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        self.invocations = 0
        self.sample_forwards = 0
        self.cfg_sample_forwards = 0
        self.communication_time_s = 0.0
        self.broadcast_time_s = 0.0
        self.all_gather_time_s = 0.0
        self.target_host_time_s = 0.0
        self.baseline_allocated_bytes = torch.cuda.memory_allocated(self.device)
        self.baseline_reserved_bytes = torch.cuda.memory_reserved(self.device)

    def add_target(self, count: int, guidance_scale: float, host_seconds: float) -> None:
        if count <= 0:
            return
        self.invocations += 1
        self.sample_forwards += count
        self.cfg_sample_forwards += count * (2 if guidance_scale != 1.0 else 1)
        self.target_host_time_s += host_seconds

    def add_broadcast(self, seconds: float) -> None:
        self.broadcast_time_s += seconds
        self.communication_time_s += seconds

    def add_all_gather(self, seconds: float) -> None:
        self.all_gather_time_s += seconds
        self.communication_time_s += seconds

    def tensor(self) -> torch.Tensor:
        values = [0.0] * METRIC_COUNT
        values[M_INVOCATIONS] = float(self.invocations)
        values[M_SAMPLE_FORWARDS] = float(self.sample_forwards)
        values[M_CFG_SAMPLE_FORWARDS] = float(self.cfg_sample_forwards)
        values[M_COMMUNICATION] = self.communication_time_s
        values[M_BROADCAST] = self.broadcast_time_s
        values[M_ALL_GATHER] = self.all_gather_time_s
        values[M_TARGET_HOST] = self.target_host_time_s
        values[M_BASELINE_ALLOCATED] = float(self.baseline_allocated_bytes)
        values[M_BASELINE_RESERVED] = float(self.baseline_reserved_bytes)
        values[M_PEAK_ALLOCATED] = float(torch.cuda.max_memory_allocated(self.device))
        values[M_PEAK_RESERVED] = float(torch.cuda.max_memory_reserved(self.device))
        return torch.tensor(values, device=self.device, dtype=torch.float64)

def _host_timed(callable_: Any) -> float:
    started = time.perf_counter()
    callable_()
    return time.perf_counter() - started

class InstrumentedDistributedVerificationTarget:
    """Production-equivalent verifier partitioning plus evaluator telemetry.

    Communication is the host-observed duration of blocking NCCL broadcast and
    all_gather calls.  No stage-wise CUDA synchronization is inserted in the
    measured region.  Consequently all_gather time can include collective wait
    for another rank, which is the relevant critical-path communication cost.
    """

    def __init__(self, primary: TargetModelWrapper) -> None:
        if not dist.is_initialized() or dist.get_rank() != 0:
            raise RuntimeError('instrumented facade must be constructed on rank zero')
        self.primary = primary
        self.target = primary.target
        self.schedule = primary.schedule
        self.world_size = dist.get_world_size()
        self.device = next(primary.target.parameters()).device
        self.telemetry = RankTelemetry(self.device)

    def _broadcast(self, tensor: torch.Tensor) -> None:
        elapsed = _host_timed(lambda: dist.broadcast(tensor, src=0))
        self.telemetry.add_broadcast(elapsed)

    def reset_metrics(self) -> None:
        command = torch.tensor([COMMAND_RESET_METRICS, 0], device=self.device, dtype=torch.long)
        dist.broadcast(command, src=0)
        self.telemetry.reset()
        dist.barrier()

    def collect_metrics(self) -> list[dict[str, int | float]]:
        command = torch.tensor([COMMAND_REPORT_METRICS, 0], device=self.device, dtype=torch.long)
        dist.broadcast(command, src=0)
        local = self.telemetry.tensor()
        gathered = [torch.empty_like(local) for _ in range(self.world_size)]
        dist.all_gather(gathered, local)
        dist.barrier()
        output: list[dict[str, int | float]] = []
        for rank, tensor in enumerate(gathered):
            values = tensor.detach().cpu().tolist()
            output.append({'rank': rank, 'target_model_invocations': int(round(values[M_INVOCATIONS])), 'target_sample_forwards': int(round(values[M_SAMPLE_FORWARDS])), 'target_cfg_expanded_sample_forwards': int(round(values[M_CFG_SAMPLE_FORWARDS])), 'communication_time_s': float(values[M_COMMUNICATION]), 'broadcast_time_s': float(values[M_BROADCAST]), 'all_gather_time_s': float(values[M_ALL_GATHER]), 'target_host_time_s': float(values[M_TARGET_HOST]), 'baseline_allocated_bytes': int(round(values[M_BASELINE_ALLOCATED])), 'baseline_reserved_bytes': int(round(values[M_BASELINE_RESERVED])), 'peak_allocated_bytes': int(round(values[M_PEAK_ALLOCATED])), 'peak_reserved_bytes': int(round(values[M_PEAK_RESERVED]))})
        return output

    def predict_transition_statistics(self, x: torch.Tensor, timesteps: torch.Tensor, labels: torch.Tensor, **prediction_kwargs: Any) -> tuple[TransitionStatistics, ModelPrediction]:
        count = int(x.shape[0])
        guidance_scale = float(prediction_kwargs.get('guidance_scale', 1.0))
        if count == 1:
            started = time.perf_counter()
            output = self.primary.predict_transition_statistics(x, timesteps, labels, **prediction_kwargs)
            self.telemetry.add_target(1, guidance_scale, time.perf_counter() - started)
            return output
        if prediction_kwargs.get('capture_hidden_layers'):
            raise ValueError('distributed packed verification cannot capture hidden layers')
        null_labels = prediction_kwargs.pop('null_labels', None)
        command = torch.tensor([count, int(null_labels is not None)], device=self.device, dtype=torch.long)
        self._broadcast(command)
        packed_x = x.contiguous()
        packed_t = timesteps.contiguous()
        packed_y = labels.contiguous()
        for value in (packed_x, packed_t, packed_y):
            self._broadcast(value)
        packed_null = null_labels.contiguous() if null_labels is not None else None
        if packed_null is not None:
            self._broadcast(packed_null)
        start, end = balanced_local_slice(count, self.world_size, 0)
        local_count = end - start
        local_kwargs = dict(prediction_kwargs)
        if packed_null is not None:
            local_kwargs['null_labels'] = packed_null[start:end]
        started = time.perf_counter()
        local_stats, _ = self.primary.predict_transition_statistics(packed_x[start:end], packed_t[start:end], packed_y[start:end], **local_kwargs)
        self.telemetry.add_target(local_count, guidance_scale, time.perf_counter() - started)
        max_local_batch = (count + self.world_size - 1) // self.world_size
        padded_mean = local_stats.mean.new_zeros((max_local_batch, *local_stats.mean.shape[1:]))
        padded_mean[:local_count].copy_(local_stats.mean)
        gathered = [torch.empty_like(padded_mean) for _ in range(self.world_size)]
        elapsed = _host_timed(lambda: dist.all_gather(gathered, padded_mean))
        self.telemetry.add_all_gather(elapsed)
        mean = torch.cat([gathered[rank][:balanced_local_slice(count, self.world_size, rank)[1] - balanced_local_slice(count, self.world_size, rank)[0]] for rank in range(self.world_size)], dim=0)
        variance = self.schedule._extract(self.schedule.posterior_variance, timesteps, x)
        log_variance = torch.log(variance.clamp_min(torch.finfo(variance.dtype).tiny))
        empty = torch.empty(0, device=self.device)
        return (TransitionStatistics(mean, variance, log_variance), ModelPrediction(epsilon=empty, feature=empty))

    def shutdown_workers(self) -> None:
        command = torch.tensor([COMMAND_SHUTDOWN, 0], device=self.device, dtype=torch.long)
        dist.broadcast(command, src=0)

@torch.inference_mode()
def instrumented_worker(target: TargetModelWrapper, *, latent_size: int, guidance_scale: float) -> None:
    if not dist.is_initialized() or dist.get_rank() == 0:
        raise RuntimeError('instrumented worker requires a nonzero distributed rank')
    rank, world_size = (dist.get_rank(), dist.get_world_size())
    device = next(target.target.parameters()).device
    dtype = next(target.target.parameters()).dtype
    telemetry = RankTelemetry(device)
    while True:
        command = torch.zeros(2, device=device, dtype=torch.long)
        dist.broadcast(command, src=0)
        count = int(command[0].item())
        has_null = bool(command[1].item())
        if count == COMMAND_SHUTDOWN:
            break
        if count == COMMAND_RESET_METRICS:
            telemetry.reset()
            dist.barrier()
            continue
        if count == COMMAND_REPORT_METRICS:
            local = telemetry.tensor()
            gathered = [torch.empty_like(local) for _ in range(world_size)]
            dist.all_gather(gathered, local)
            dist.barrier()
            continue
        if count < 2:
            raise ValueError(f'unexpected distributed worker command: {count}')
        packed_x = torch.empty((count, target.in_channels, latent_size, latent_size), device=device, dtype=dtype)
        packed_t = torch.empty(count, device=device, dtype=torch.long)
        packed_y = torch.empty(count, device=device, dtype=torch.long)
        for value in (packed_x, packed_t, packed_y):
            elapsed = _host_timed(lambda value=value: dist.broadcast(value, src=0))
            telemetry.add_broadcast(elapsed)
        packed_null = None
        if has_null:
            packed_null = torch.empty(count, device=device, dtype=torch.long)
            elapsed = _host_timed(lambda: dist.broadcast(packed_null, src=0))
            telemetry.add_broadcast(elapsed)
        start, end = balanced_local_slice(count, world_size, rank)
        local_count = end - start
        max_local_batch = (count + world_size - 1) // world_size
        local_mean = torch.zeros((max_local_batch, target.in_channels, latent_size, latent_size), device=device, dtype=dtype)
        if local_count:
            kwargs: dict[str, Any] = {'guidance_scale': guidance_scale}
            if packed_null is not None:
                kwargs['null_labels'] = packed_null[start:end]
            started = time.perf_counter()
            local_stats, _ = target.predict_transition_statistics(packed_x[start:end], packed_t[start:end], packed_y[start:end], **kwargs)
            telemetry.add_target(local_count, guidance_scale, time.perf_counter() - started)
            local_mean[:local_count].copy_(local_stats.mean)
        gathered = [torch.empty_like(local_mean) for _ in range(world_size)]
        elapsed = _host_timed(lambda: dist.all_gather(gathered, local_mean))
        telemetry.add_all_gather(elapsed)

def configure_configs(role_config: dict[str, object], free_config: dict[str, object], *, role_checkpoint: Path, free_checkpoint: Path) -> tuple[dict[str, object], dict[str, object]]:
    for config in (role_config, free_config):
        sampling = config.get('sampling')
        target = config.get('target')
        free = config.get('free')
        if not isinstance(sampling, dict) or not isinstance(target, dict) or (not isinstance(free, dict)):
            raise TypeError('config target/free/sampling sections must be mappings')
        sampling['batch_size'] = BATCH_SIZE
        sampling['guidance_scale'] = GUIDANCE_SCALE
        free['draft_length'] = HORIZON
        free['max_draft_length'] = HORIZON
        free.pop('draft_length_policy', None)
        free['strict_verification'] = True
        free['relax_verification'] = False
        free['verification_mode'] = 'sample'
        if int(target.get('image_size', -1)) != 256:
            raise ValueError('U3 is locked to ImageNet-256')
        if str(target.get('dtype', 'fp32')) not in {'fp32', 'float32'}:
            raise ValueError('U3 requires an FP32 Target')
    for section in ('target', 'schedule', 'runtime'):
        if canonical_config(role_config.get(section)) != canonical_config(free_config.get(section)):
            raise ValueError(f'role/FREE configs disagree in {section}')
    role = role_config['free']
    free = free_config['free']
    assert isinstance(role, dict) and isinstance(free, dict)
    if str(role.get('drafter_architecture')) != 'parallel_dflash_role_low_rank':
        raise ValueError('U3 RELOAD must use parallel_dflash_role_low_rank')
    if int(role.get('role_low_rank', -1)) != 8 or float(role.get('role_low_rank_alpha', -1.0)) != 8.0:
        raise ValueError('U3 RELOAD is locked to rank=8, alpha=8')
    role.update({'draft_strategy': 'parallel', 'draft_depth': 1, 'parallel_head_rank': 16, 'target_hidden_layers': [1, 7, 13, 19, 25], 'drafter_checkpoint': str(role_checkpoint), 'checkpoint_state': 'ema', 'role_low_rank_merge_for_inference': True, 'packed_state_rerun_noise_mode': 'shared_causal', 'check_packed_state_rerun_chain': False, 'omit_unused_terminal_coarse_prediction': True})
    if str(free.get('drafter_architecture')) != 'autoregressive':
        raise ValueError('U3 FREE180 must use autoregressive architecture')
    free.update({'draft_strategy': 'autoregressive', 'drafter_checkpoint': str(free_checkpoint), 'checkpoint_state': 'ema'})
    return (role_config, free_config)

def configure_loaded_role(drafter: torch.nn.Module) -> None:
    drafter.packed_state_rerun = True
    drafter.packed_state_rerun_noise_mode = 'shared_causal'
    drafter.check_packed_state_rerun_chain = False
    drafter.omit_unused_terminal_coarse_prediction = True
    unmerged = [name for name, module in drafter.named_modules() if module.__class__.__name__ == 'LowRankLinearDelta']
    if unmerged:
        raise RuntimeError(f'Role-LoRA remains unmerged: {unmerged[:4]}')

def prepare(config: dict[str, object], seed: int, label: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Generator, torch.Tensor]:
    sampling = config['sampling']
    target = config['target']
    assert isinstance(sampling, dict) and isinstance(target, dict)
    sampling['seed'] = seed
    sampling['class_labels'] = [label]
    sampling['batch_size'] = BATCH_SIZE
    noise, labels, generator = make_initial_noise_and_labels(config, device)
    null_labels = torch.full_like(labels, int(target.get('num_classes', 1000)))
    return (noise, labels, generator, null_labels)

def run_case(method: str, config: dict[str, object], target: InstrumentedDistributedVerificationTarget, drafter: torch.nn.Module | None, seed: int, label: int, device: torch.device) -> dict[str, object]:
    noise, labels, generator, null_labels = prepare(config, seed, label, device)
    target.reset_metrics()
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    if method == 'target':
        result = sample_target(target, noise, labels, generator=generator, guidance_scale=GUIDANCE_SCALE, null_labels=null_labels)
    else:
        if drafter is None:
            raise RuntimeError(f'missing drafter for {method}')
        result = sample_free_strict(target, drafter, noise, labels, draft_length=HORIZON, generator=generator, guidance_scale=GUIDANCE_SCALE, null_labels=null_labels, draft_strategy='autoregressive' if method == 'free180' else 'parallel', target_context_mode='fresh', verification_mode='sample', vectorized_verification=True, precompute_verification_uniforms=True, profile_internal_timing=False)
    torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - started
    rank_metrics = target.collect_metrics()
    rounds = [item for item in result.statistics.rounds if item.proposed_length]
    if method == 'target':
        accepted_sum = proposed_sum = 0
        accepted_length = acceptance_rate = None
    else:
        if not rounds or max((item.proposed_length for item in rounds)) != HORIZON:
            raise RuntimeError(f'{method} did not execute a full H8 block')
        accepted_sum = sum((item.accepted_length for item in rounds))
        proposed_sum = sum((item.proposed_length for item in rounds))
        accepted_length = statistics.mean((item.accepted_length for item in rounds))
        acceptance_rate = accepted_sum / proposed_sum
    active_indices = [int(item['rank']) for item in rank_metrics if int(item['target_model_invocations']) > 0]
    world_size = target.world_size
    per_rank_sample_forwards = [int(item['target_sample_forwards']) for item in rank_metrics]
    per_rank_invocations = [int(item['target_model_invocations']) for item in rank_metrics]
    per_rank_peak_allocated = [int(item['peak_allocated_bytes']) for item in rank_metrics]
    per_rank_peak_reserved = [int(item['peak_reserved_bytes']) for item in rank_metrics]
    communication_per_rank = [float(item['communication_time_s']) for item in rank_metrics]
    broadcast_per_rank = [float(item['broadcast_time_s']) for item in rank_metrics]
    gather_per_rank = [float(item['all_gather_time_s']) for item in rank_metrics]
    return {'gpu_count': world_size, 'elapsed_s': elapsed_s, 'wall_seconds': elapsed_s, 'e2e_seconds': elapsed_s, 'gpu_seconds': elapsed_s * world_size, 'allocated_gpu_seconds': elapsed_s * world_size, 'active_gpu_seconds': elapsed_s * len(active_indices), 'communication_time_s': max(communication_per_rank, default=0.0), 'communication_time_s_per_rank': communication_per_rank, 'broadcast_time_s_per_rank': broadcast_per_rank, 'all_gather_time_s_per_rank': gather_per_rank, 'active_ranks': len(active_indices), 'active_rank_indices': active_indices, 'per_rank_sample_forwards': per_rank_sample_forwards, 'per_rank_target_model_invocations': per_rank_invocations, 'per_rank_cfg_expanded_sample_forwards': [int(item['target_cfg_expanded_sample_forwards']) for item in rank_metrics], 'per_rank_peak_allocated_bytes': per_rank_peak_allocated, 'per_rank_peak_reserved_bytes': per_rank_peak_reserved, 'per_rank_baseline_allocated_bytes': [int(item['baseline_allocated_bytes']) for item in rank_metrics], 'proposal_slots_per_rank': [HORIZON // world_size] * world_size, 'accepted_length': accepted_length, 'strict_al': accepted_length, 'acceptance_rate': acceptance_rate, 'target_forwards': int(result.statistics.target_forwards), 'target_calls': int(result.statistics.target_forwards), 'speculative_rounds': len(rounds), 'accepted_sum': accepted_sum, 'proposed_sum': proposed_sum, 'drafter_forwards': int(result.statistics.drafter_forwards), 'drafter_backbone_samples': int(result.statistics.drafter_backbone_samples), 'drafter_head_predictions': int(result.statistics.drafter_head_predictions), 'rank_metrics': rank_metrics}

def atomic_write(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    temporary.replace(path)

def main() -> None:
    parser = argparse.ArgumentParser(description='U3 H8 B1 1/2/4/8-GPU fixed-work strong-scaling evaluator')
    parser.add_argument('--master-config')
    parser.add_argument('--role-config')
    parser.add_argument('--free-config')
    parser.add_argument('--target-checkpoint')
    parser.add_argument('--base-checkpoint')
    parser.add_argument('--role-checkpoint')
    parser.add_argument('--free-checkpoint')
    parser.add_argument('--seed-bank-file', required=True)
    parser.add_argument('--measured-offset', type=int, default=0)
    parser.add_argument('--measured-count', type=int, default=32, help='Formal U3 uses the same 32 locked pairs for every GPU count')
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    dist.init_process_group('nccl')
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ['LOCAL_RANK'])
    if world_size not in ALLOWED_WORLD_SIZES:
        raise ValueError(f'U3 world size must be one of {ALLOWED_WORLD_SIZES}')
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    master_metadata: dict[str, object] | None = None
    if args.master_config:
        master_path = Path(args.master_config)
        master = load_config(master_path)
        if rank == 0:
            master_metadata = {**file_metadata(master_path)}
        templates = master.get('config_templates')
        checkpoints = master.get('checkpoints')
        if not isinstance(templates, Mapping) or not isinstance(checkpoints, Mapping):
            raise TypeError('master config lacks config_templates/checkpoints')

        def entry(name: str) -> Mapping[str, object]:
            value = checkpoints.get(name)
            if not isinstance(value, Mapping):
                raise TypeError(f'master checkpoint {name} must be a mapping')
            return value
        args.role_config = args.role_config or str(templates['role7000'])
        args.free_config = args.free_config or str(templates['free180'])
        args.target_checkpoint = args.target_checkpoint or str(entry('target')['path'])
        args.base_checkpoint = args.base_checkpoint or str(entry('dflash180')['path'])
        args.role_checkpoint = args.role_checkpoint or str(entry('role7000')['path'])
        args.free_checkpoint = args.free_checkpoint or str(entry('free180')['path'])
    required = {'role_config': args.role_config, 'free_config': args.free_config, 'target_checkpoint': args.target_checkpoint, 'base_checkpoint': args.base_checkpoint, 'role_checkpoint': args.role_checkpoint, 'free_checkpoint': args.free_checkpoint}
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError(f'provide --master-config or explicit inputs; missing={missing}')
    role_config_path, free_config_path = (Path(args.role_config), Path(args.free_config))
    target_checkpoint, base_checkpoint = (Path(args.target_checkpoint), Path(args.base_checkpoint))
    role_checkpoint, free_checkpoint = (Path(args.role_checkpoint), Path(args.free_checkpoint))
    role_config, free_config = configure_configs(load_config(role_config_path), load_config(free_config_path), role_checkpoint=role_checkpoint, free_checkpoint=free_checkpoint)
    for config in (role_config, free_config):
        target_section = config['target']
        assert isinstance(target_section, dict)
        target_section['checkpoint'] = str(target_checkpoint)
    target = load_target_from_config(role_config, device)
    dist.barrier()
    if rank != 0:
        instrumented_worker(target, latent_size=int(role_config['target'].get('image_size', 256)) // 8, guidance_scale=GUIDANCE_SCALE)
        dist.barrier()
        dist.destroy_process_group()
        return
    facade = InstrumentedDistributedVerificationTarget(target)
    try:
        bank_metadata, warmup_pairs, measured_pairs = load_locked_bank(Path(args.seed_bank_file))
        end = args.measured_offset + args.measured_count
        if args.measured_offset < 0 or args.measured_count <= 0 or end > len(measured_pairs):
            raise ValueError('invalid U3 measured range')
        sample_indices = list(range(args.measured_offset, end))
        target_metadata = file_metadata(target_checkpoint)
        base_metadata = checkpoint_metadata(base_checkpoint, required_state='ema', expected_step=180120)
        role_metadata = checkpoint_metadata(role_checkpoint, required_state='ema', expected_step=7000, expected_initial_token='180120')
        free_metadata = checkpoint_metadata(free_checkpoint, required_state='ema', expected_step=180120)
        free_drafter = load_drafter_from_config(free_config, target, device)
        role_drafter = load_drafter_from_config(role_config, target, device)
        configure_loaded_role(role_drafter)
        drafters: dict[str, torch.nn.Module | None] = {'target': None, 'free180': free_drafter, 'reload_role7000': role_drafter}
        configs = {'target': role_config, 'free180': free_config, 'reload_role7000': role_config}
        project_root = Path(__file__).resolve().parents[1]
        implementation_metadata = {name: file_metadata(project_root / name) for name in IMPLEMENTATION_FILES}
        implementation_metadata['runner'] = file_metadata(Path(__file__))
        config_metadata = {'role': file_metadata(role_config_path), 'free': file_metadata(free_config_path)}
        method_provenance: dict[str, object] = {'target': {'checkpoint': target_metadata, 'draft_strategy': None}, 'free180': {'checkpoint': free_metadata, 'checkpoint_state': 'ema', 'draft_strategy': 'autoregressive'}, 'reload_role7000': {'checkpoint': role_metadata, 'base_checkpoint': base_metadata, 'checkpoint_state': 'ema', 'draft_strategy': 'parallel', 'adapter_rank': 8, 'adapter_alpha': 8, 'adapter_merged': True}}
        protocol: dict[str, object] = {'protocol_version': 'reload-u3-h8-strong-scaling-v1', 'audit': 'U3 fixed-global-workload 1/2/4/8-GPU strong scaling', 'host': 'local', 'gpu_count': world_size, 'world_size': world_size, 'batch_size': BATCH_SIZE, 'horizon': HORIZON, 'guidance_scale': GUIDANCE_SCALE, 'image_size': 256, 'proposal_slots_per_rank': [HORIZON // world_size] * world_size, 'fixed_global_workload': True, 'distributed_harness': True, 'distributed_harness_methods': list(METHODS), 'target_baseline_execution': 'B=1 sequential Target runs on rank zero inside the same G-rank harness; nonzero ranks remain allocated and wait because Target has no packed proposal batch to partition', 'active_rank_definition': 'rank with at least one measured Target-model invocation; measured from evaluator-local per-rank counters, never inferred from G', 'proposal_slots_definition': 'nominal H8 packed-verification slots per rank under production balanced contiguous partitioning', 'strict_verification': True, 'strict_verifier_modified': False, 'relax_verification': False, 'verification_mode': 'sample', 'vectorized_verification_all_speculative_rows': True, 'precompute_verification_uniforms_all_speculative_rows': True, 'profile_internal_timing': False, 'communication_time_definition': 'host-observed blocking NCCL broadcast/all_gather duration; no additional CUDA synchronization; all_gather may include rank wait', 'distributed_partition_semantics': 'production balanced contiguous slices', 'rank0_drafters_resident_for_all_three_way_pairs': True, 'memory_scope': 'resident-process peak; incremental values available in rank_metrics', 'bank': bank_metadata, 'seed_class_bank_locked_before_run': True, 'selection_permitted': False, 'measured_offset': args.measured_offset, 'measured_count': args.measured_count, 'sample_indices': sample_indices, 'order': 'three-way cyclic rotation by global sample index', 'config_files': config_metadata, 'master_config': master_metadata, 'method_provenance': method_provenance, 'implementation_files': implementation_metadata, 'torch_version': torch.__version__, 'cuda_version': torch.version.cuda, 'float32_matmul_precision': torch.get_float32_matmul_precision(), 'allow_tf32': bool(torch.backends.cuda.matmul.allow_tf32), 'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'device_names': [torch.cuda.get_device_name(index) for index in range(world_size)], 'case_bank_pairs': measured_pairs, 'effective_configs': {'role': role_config, 'free': free_config}}
        output = Path(args.output)
        payload: dict[str, object] = {'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(), 'protocol': protocol, 'rows': []}
        if output.exists():
            if not args.resume:
                raise FileExistsError(f'output exists; pass --resume: {output}')
            existing = json.loads(output.read_text(encoding='utf-8'))
            old_protocol = existing.get('protocol', {})
            for key in ('gpu_count', 'batch_size', 'horizon', 'sample_indices', 'method_provenance', 'implementation_files', 'case_bank_pairs', 'effective_configs'):
                if old_protocol.get(key) != protocol.get(key):
                    raise ValueError(f'resume protocol mismatch: {key}')
            payload = existing
        rows = payload.get('rows')
        if not isinstance(rows, list):
            raise TypeError('output rows must be a list')
        completed = {(str(row['method']), int(row['sample_index'])) for row in rows}
        if len(warmup_pairs) < len(METHODS):
            raise ValueError('U3 bank needs at least three disjoint warmup pairs')
        for method_index, method in enumerate(METHODS):
            pair = warmup_pairs[method_index]
            run_case(method, configs[method], facade, drafters[method], int(pair['seed']), int(pair['label']), device)
        for sample_index in sample_indices:
            pair = measured_pairs[sample_index]
            shift = sample_index % len(METHODS)
            order = METHODS[shift:] + METHODS[:shift]
            for method in order:
                if (method, sample_index) in completed:
                    continue
                metrics = run_case(method, configs[method], facade, drafters[method], int(pair['seed']), int(pair['label']), device)
                row = {'gpu_config_id': f'g{world_size}_b1_h8', 'gpu_count': world_size, 'sample_index': sample_index, 'seed': int(pair['seed']), 'class_label': int(pair['label']), 'order': list(order), 'method': method, 'method_provenance_key': method, **metrics}
                rows.append(row)
                payload['updated_at'] = datetime.now(timezone.utc).isoformat()
                atomic_write(output, payload)
                print(json.dumps({key: value for key, value in row.items() if key not in ('rank_metrics',)}), flush=True)
        payload['completed_at'] = datetime.now(timezone.utc).isoformat()
        atomic_write(output, payload)
        print(json.dumps({'saved': str(output), 'rows': len(rows)}), flush=True)
    finally:
        facade.shutdown_workers()
        dist.barrier()
        dist.destroy_process_group()
if __name__ == '__main__':
    main()
