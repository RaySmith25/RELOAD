"""Verify the exported evidence; CPU-only, no downloads or writes."""
from pathlib import Path
import csv
import json
import math
import re
import statistics
import numpy as np
from primary_bootstrap import bootstrap, paired_cases
from seed_extension import verify as verify_seed_extension

ROOT = Path(__file__).resolve().parent


def table_number(label):
    mapping = (ROOT / 'EVIDENCE_MAP.md').read_text(encoding='utf-8')
    found = re.findall(r'(?m)^\| (\d+) \| \d+ \| `' + re.escape(label) + r'` \|', mapping)
    assert len(found) == 1, label
    return found[0]


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def close(x, y):
    assert math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-10), (x, y)


def main():
    with (ROOT / "FILES.csv").open(encoding="utf-8", newline="") as f:
        manifest = list(csv.DictReader(f))
    for item in manifest:
        path = (ROOT / item["file"]).resolve()
        assert path.is_relative_to(ROOT) and path.is_file(), item["file"]
        data = path.read_bytes()
        assert len(data) == int(item["bytes"]), item["file"]
    print(f"PASS: {len(manifest)} evidence files present with expected sizes")

    raw = read("evidence/primary_latency/u2_g8_paper_three_strict256.json")
    summary = read("evidence/primary_latency/summary.json")
    assert summary["pass_integrity"] and len(raw["rows"]) == 768
    times = {}
    banks = []
    for method, values in summary["methods"].items():
        rows = [r for r in raw["rows"] if r["method"] == method]
        assert len(rows) == 256
        bank = {(r["seed"], r["class_label"]) for r in rows}
        assert len(bank) == 256
        banks.append(bank)
        times[method] = statistics.fmean(r["elapsed_s"] for r in rows)
        close(times[method], values["mean_wall_seconds"])
        if values["mean_strict_al"] is None:
            assert all(r["strict_al"] is None for r in rows)
        else:
            close(statistics.fmean(r["strict_al"] for r in rows), values["mean_strict_al"])
        close(statistics.fmean(r["target_forwards"] for r in rows), values["mean_target_forwards"])
    assert all(bank == banks[0] for bank in banks)
    ratio = times["free180"] / times["reload_role7000"]
    close(ratio, summary["paired_point_estimates"]["free_over_reload"])
    print(f"PASS: Table 1, 768 rows; FREE/RELOAD = {ratio:.9f}")
    intervals = bootstrap(paired_cases(raw["rows"]), summary["bootstrap_resamples"], summary["bootstrap_seed"])
    assert intervals == summary["paired_bootstrap_95ci"], intervals
    print("PASS: all four primary paired intervals reproduce exactly with the original bootstrap")

    core = read("evidence/core_components/summary.json")
    rows = []
    for file in sorted((ROOT / "evidence/core_components").glob("shard_*.json")):
        rows.extend(json.loads(file.read_text(encoding="utf-8"))["rows"])
    core_names = {"anchor_onepass": "dflash180_anchor_onepass", "serial_frozen": "dflash180_serial_frozen_rerun", "packed_frozen": "dflash180_packed_frozen_rerun", "role_packed": "reload_r8_role7000_ema"}
    for method, raw_name in core_names.items():
        selected = [r for r in rows if r["method"] == raw_name]
        assert len(selected) == 256
        for metric in ["strict_al", "e2e_seconds"]:
            close(statistics.fmean(r[metric] for r in selected), core["summary"][method][metric]["mean"])
    print(f"PASS: Tables {table_number('tab:core_components')}/{table_number('tab:core_ablation_exact')}, four core-component means")

    noise = read("evidence/mechanism_followups/noise_mode_final128.json")
    for condition, values in noise["summary"].items():
        selected = [r for r in noise["rows"] if r["condition"] == condition and not r.get("warmup", False)]
        assert len(selected) == 128
        close(statistics.fmean(r["strict_al"] for r in selected), values["strict_al"])
        close(sum(r["accepted"] for r in selected) / sum(r["proposed"] for r in selected), values["acceptance_rate"])
    print(f"PASS: Figure 3 / Table {table_number('tab:sep15_noise_modes')}, AL and pooled acceptance")

    data = read("evidence/matched_adaptation/final128.json")
    audit = read("evidence/matched_adaptation/final128_audit.json")
    assert data["pass_integrity"] and data["paired_cases"] == 128
    assert audit["gpu_local_timing_valid"] and audit["occupancy_observations"] == 3420
    assert audit["external_observations"] == audit["monitor_errors"] == 0
    arrays, identities = {}, []
    for method in ["frozen", "lora", "full", "conditioning"]:
        selected = [r for r in data["rows"] if r["method"] == method and not r["warmup"]]
        assert len(selected) == 128
        identities.append([(r["seed"], r["class_label"]) for r in selected])
        arrays[method] = {k: np.array([r[k] for r in selected]) for k in ["strict_al", "wall_seconds", "target_forwards"]}
        for metric, values in arrays[method].items():
            close(float(values.mean()), data["summary"][method][metric])
    assert all(x == identities[0] for x in identities)
    idx = np.random.default_rng(20260906).integers(0, 128, (10000, 128))
    for method in ["frozen", "full", "conditioning"]:
        delta = arrays["lora"]["strict_al"] - arrays[method]["strict_al"]
        ci = np.quantile(delta[idx].mean(1), [.025, .975])
        sci = np.quantile(arrays[method]["wall_seconds"][idx].mean(1) / arrays["lora"]["wall_seconds"][idx].mean(1), [.025, .975])
        saved = audit["comparisons"][method + "_vs_lora"]
        assert np.allclose(ci, saved["AL_difference_ci95"], rtol=0, atol=1e-12)
        assert np.allclose(sci, saved["speedup_ci95"], rtol=0, atol=1e-12)
    print(f"PASS: Table {table_number('tab:matched_role_adaptation')}, 512 measured rows and all three paired intervals")

    seeds = verify_seed_extension(ROOT)
    means = seeds["three_training_seed_summary"]["strict_al"]
    print(f"PASS: Table {table_number('tab:role_adaptation_seeds')}, 32 selection results, four new final results and reused pair; AL {means['lora']['mean']:.6f} vs {means['conditioning']['mean']:.6f}")

    cache = read("evidence/cache_fulltrajectory/summary.json")
    assert cache["pass_integrity"] and all(cache["checks"].values())
    all_calls = cache["aggregate_all_calls"]
    assert all_calls["coarse"]["evaluated"] == all_calls["coarse"]["parent_equal"] == 151
    assert all_calls["reencode"]["evaluated"] == all_calls["reencode"]["parent_equal"] == 151
    assert all_calls["rerun_forward"]["evaluated"] == all_calls["rerun_forward"]["kv_equals_last_built"] == 151
    assert set(cache["all_failures"]) == {"coarse", "reencode", "rerun_forward"}
    assert all(not failures for failures in cache["all_failures"].values())
    print("PASS: Appendix D.2, all 151 rounds in the recorded cache audit")
    print("All checks passed. No GPU generation, new timing or new quality evaluation was performed.")


if __name__ == "__main__":
    main()
