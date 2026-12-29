"""Portable entry point for the retained primary RELOAD runner."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

def check_code():
    with (ROOT / 'FILES.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        path = (ROOT / row['file']).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise FileNotFoundError(row['file'])
    print(f'PASS: {len(rows)} release files', flush=True)

def check_weights(*, drafters_only=False):
    manifest = json.loads((ROOT / 'WEIGHTS_MANIFEST.json').read_text(encoding='utf-8'))
    models = dict(manifest['models'])
    if not drafters_only:
        models['target'] = manifest['target']
    missing = []
    for role, entry in models.items():
        path = ROOT / entry['file']
        if not path.is_file():
            missing.append(entry['file'])
        else:
            if path.stat().st_size != entry["bytes"]:
                raise ValueError(f"Unexpected file size for {entry['file']}")
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {entry['file']}")
            print(f'PASS: {role} checkpoint SHA-256', flush=True)
    if missing:
        raise FileNotFoundError('Missing checkpoints; see README: ' + ', '.join(missing))
    return models

def query_gpus():
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    return {r[0].strip(): {'uuid': r[1].strip(), 'memory_mib': int(r[2]), 'utilization': int(r[3])} for r in csv.reader(text.splitlines())}

def descends_from(pid, parent):
    for _ in range(64):
        if pid == parent:
            return True
        if pid <= 1:
            return False
        try:
            status = Path(f'/proc/{pid}/status').read_text()
            pid = int(next(x.split(':')[1] for x in status.splitlines() if x.startswith('PPid:')))
        except (OSError, StopIteration):
            return False
    return False

def run_monitored(command, devices, output):
    gpus = query_gpus()
    for dev in devices:
        if dev not in gpus or gpus[dev]['memory_mib'] > 16 or gpus[dev]['utilization'] > 2:
            raise RuntimeError(f'GPU {dev} is unavailable/busy; no job started')
    selected = {gpus[d]['uuid'] for d in devices}
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(devices), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    environment.pop('PYTHONPATH', None)
    process = subprocess.Popen(command, cwd=ROOT, env=environment)
    failures, observations = [], 0
    try:
        while process.poll() is None:
            try:
                raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
                foreign = [int(r[1]) for r in csv.reader(raw.splitlines()) if r and r[0].strip() in selected and not descends_from(int(r[1]), process.pid)]
                observations += 1
                if foreign:
                    failures.append({'kind': 'external_process', 'count': len(foreign)})
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                failures.append({'kind': 'monitor_error', 'error_type': type(error).__name__})
            time.sleep(2)
    except KeyboardInterrupt:
        process.terminate()
        process.wait(timeout=30)
        raise
    report = {'observations': observations, 'failures': failures, 'exclusive': not failures and observations > 0, 'returncode': process.returncode}
    output.with_suffix('.occupancy.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if process.returncode:
        raise SystemExit(process.returncode)
    if failures or not observations:
        raise RuntimeError('Run completed but timing INVALID: occupancy audit failed')
    print('PASS: run completed; no observed external GPU process', flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'smoke', 'benchmark', 'train'])
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--weights', action='store_true', help='verify all four checkpoints including DiT')
    checks.add_argument('--drafters', action='store_true', help='verify the three files in the weights release')
    parser.add_argument('--devices', default='0', help='physical GPU indices, e.g. 0 or 0,1,2,3,4,5,6,7')
    parser.add_argument('--cases', type=int, default=2, help='smoke cases only, never a paper estimate')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--stage', choices=['stage_i', 'stage_ii', 'strict_free'])
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--vae', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    check_code()
    if args.action == 'check':
        if args.weights or args.drafters:
            check_weights(drafters_only=args.drafters)
        return
    if args.weights or args.drafters:
        parser.error('--weights and --drafters apply to the check action')
    devices = args.devices.split(',')
    if not all(x.isdigit() for x in devices) or len(set(devices)) != len(devices):
        parser.error('devices must be distinct integer indices')
    if args.action == 'train':
        if not args.stage or not args.data_root or not args.vae:
            parser.error('train requires --stage, --data-root and --vae')
        if not args.data_root.is_dir() or not args.vae.is_dir():
            parser.error('data-root and vae must be existing local directories')
        import yaml
        config = yaml.safe_load((ROOT / 'configs/training' / (args.stage + '.yaml')).read_text())
        config['training']['data_root'] = str(args.data_root.resolve())
        config['training']['vae'] = str(args.vae.resolve())
        if args.stage == 'stage_i' and len(devices) != 4:
            parser.error('paper Stage I uses four GPUs')
        if args.stage == 'stage_ii' and len(devices) != 1:
            parser.error('paper Stage II uses one GPU')
        generated = ROOT / 'outputs/training' / (args.stage + '.json')
        if not args.dry_run:
            if sys.platform != 'linux':
                raise RuntimeError('Distributed training and occupancy monitoring require Linux')
            required = [config['target']['checkpoint']]
            if args.stage == 'stage_ii':
                required.append(config['training']['initial_drafter_checkpoint'])
            for checkpoint in required:
                if not Path(checkpoint).is_file():
                    raise FileNotFoundError(checkpoint)
            generated.parent.mkdir(parents=True, exist_ok=True)
            if generated.exists() or generated.with_suffix('.occupancy.json').exists() or Path(config['training']['output_checkpoint']).exists():
                raise FileExistsError(generated)
            generated.write_text(json.dumps(config, indent=2), encoding='utf-8')
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={len(devices)}', 'scripts/train_free.py', '--config', str(generated), '--check-nan']
        print(' '.join(command))
        if not args.dry_run:
            run_monitored(command, devices, generated)
        return
    if len(devices) not in [1, 2, 4, 8]:
        parser.error('inference supports 1, 2, 4 or 8 GPUs')
    if args.action == 'benchmark' and len(devices) != 8:
        parser.error('primary benchmark requires eight GPUs; use smoke for other allocations')
    if args.cases < 1 or args.cases > 256:
        parser.error('cases must be between 1 and 256')
    models = check_weights()
    output = args.output or ROOT / 'outputs' / (args.action + '.json')
    output = output.resolve()
    if output.exists() or output.with_suffix('.occupancy.json').exists():
        raise FileExistsError('Refusing to overwrite a previous run: ' + str(output))
    count = 256 if args.action == 'benchmark' else args.cases
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={len(devices)}', 'scripts/evaluate_u3_h8_strong_scaling.py', '--role-config', 'configs/reload.yaml', '--free-config', 'configs/free.yaml', '--seed-bank-file', 'configs/locked256.json', '--measured-count', str(count), '--output', str(output)]
    for role in ['target', 'base', 'role', 'free']:
        entry = models[role]
        command += [f'--{role}-checkpoint', entry['file']]
    print(' '.join(command), flush=True)
    if not args.dry_run:
        if sys.platform != 'linux':
            raise RuntimeError('NCCL inference and occupancy monitoring require Linux')
        output.parent.mkdir(parents=True, exist_ok=True)
        run_monitored(command, devices, output)

if __name__ == '__main__':
    main()
