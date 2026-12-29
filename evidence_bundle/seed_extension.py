"""Recompute the training-seed comparison from archived rows; NumPy-only, read-only."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = (20260818, 20260925, 20260926)
STEPS = (200, 250, 500, 1000, 2000, 4000, 7000, 8000)
METRICS = ("strict_al", "target_forwards")


def same_number(actual, expected):
    assert np.allclose(actual, expected, rtol=0, atol=1e-10), (actual, expected)


def identities(rows):
    return [(row["seed"], row["class_label"]) for row in rows]


def checked_rows(record, method, count, expected_bank=None):
    assert record["pass_integrity"] and record["paired_cases"] == count
    assert record["world_size"] == 1 and record["horizon"] == 8
    assert record["cfg"] == 1.5 and not record["profiled"]
    assert not record["protocol"]["strict_verifier_modified"]
    assert record["live_gate"][method]["passed"]
    rows = [r for r in record["rows"] if r["method"] == method and not r["warmup"]]
    bank = identities(rows)
    assert len(rows) == count and len(set(bank)) == count, "duplicate/missing cases"
    if expected_bank is not None:
        assert bank == expected_bank, "case-bank identity or order mismatch"
    for metric in (*METRICS, "wall_seconds"):
        values = np.array([r[metric] for r in rows], dtype=float)
        assert np.isfinite(values).all(), metric
        same_number(values.mean(), record["summary"][method][metric])
    return rows


def choose_step(means):
    assert set(means) == set(STEPS)
    assert all(np.isfinite(v) for v in means.values())
    return max(STEPS, key=lambda step: (means[step], -step))


def paired_comparison(left, right, indices):
    assert identities(left) == identities(right), "unpaired cases"
    result = {}
    for metric in METRICS:
        a = np.array([r[metric] for r in left], dtype=float)
        b = np.array([r[metric] for r in right], dtype=float)
        difference = a - b
        result[metric] = {
            "lora": float(a.mean()), "conditioning": float(b.mean()),
            "difference": float(difference.mean()),
            "paired_case_ci95": np.quantile(difference[indices].mean(1), [.025, .975]).tolist(),
        }
    return result


def verify(root=ROOT):
    root = Path(root)
    def read(path):
        return json.loads((root / path).read_text(encoding="utf-8"))
    group = Path("evidence/adaptation_seeds")
    audit = read(group / "seed_extension_audit.json")
    assert audit["audit_passed"] and audit["selection_test_seed_disjoint"]
    assert audit["bootstrap_seed"] == 20260925 and audit["bootstrap_replicates"] == 10000
    old = read("evidence/matched_adaptation/final128.json")
    rows = {(20260818, m): checked_rows(old, m, 128) for m in ("lora", "conditioning")}
    test_bank = identities(rows[20260818, "lora"])
    assert test_bank == identities(rows[20260818, "conditioning"])
    selection_bank = None
    selected_steps = {20260818: {"lora": 7000, "conditioning": 200}}
    run_records = {(r["seed"], r["method"]): r for r in audit["runs"]}
    assert len(run_records) == len(audit["runs"]) == 4
    for seed in SEEDS[1:]:
        selected_steps[seed] = {}
        for method in ("lora", "conditioning"):
            run = group / f"{method}_seed{seed}"
            alias = "lora" if method == "lora" else "full"
            protocol = read(run / "protocol.json")
            assert protocol["seed"] == seed and protocol["method"] == method
            assert protocol["learning_rate"] == .0001 and protocol["training_steps"] == 8000
            assert tuple(protocol["selection_steps"]) == STEPS
            means = {}
            for step in STEPS:
                selected = checked_rows(read(run / f"selection_{step}.json"), alias, 64, selection_bank)
                selection_bank = identities(selected)
                assert not set(selection_bank) & set(test_bank)
                assert not {r[0] for r in selection_bank} & {r[0] for r in test_bank}
                means[step] = float(np.mean([r["strict_al"] for r in selected]))
            chosen = read(run / "selected.json")
            selected_steps[seed][method] = choose_step(means)
            assert chosen["step"] == selected_steps[seed][method]
            same_number(chosen["al"], means[chosen["step"]])
            rows[seed, method] = checked_rows(read(run / "final128.json"), alias, 128, test_bank)
            record = run_records[seed, method]
            assert record["selected_step"] == chosen["step"]
            assert record["trainable_parameters"] == (267264 if method == "lora" else 14605056)
            assert record["training_cost_valid"] is False
            assert record["timing_valid"] == (record["occupancy"]["external"] == 0 and record["occupancy"]["errors"] == 0)
            for metric in METRICS:
                same_number(np.mean([r[metric] for r in rows[seed, method]]), record["summary"][metric])
    assert run_records[20260925, "lora"]["timing_valid"] is False
    saved = {r["seed"]: r for r in audit["comparisons"]}
    assert len(saved) == len(audit["comparisons"]) == 3 and set(saved) == set(SEEDS)
    indices = np.random.default_rng(20260925).integers(0, 128, (10000, 128))
    comparisons = []
    for seed in SEEDS:
        result = {"seed": seed, **paired_comparison(rows[seed, "lora"], rows[seed, "conditioning"], indices)}
        for metric in METRICS:
            for key, value in result[metric].items():
                same_number(value, saved[seed][metric][key])
        comparisons.append(result)
    aggregate = {}
    for metric in METRICS:
        aggregate[metric] = {}
        reference = audit["three_training_seed_summary"][metric]
        for method in ("lora", "conditioning"):
            values = np.array([r[metric][method] for r in comparisons])
            aggregate[metric][method] = {"mean": float(values.mean()), "training_seed_sd": float(values.std(ddof=1))}
            for key, value in aggregate[metric][method].items():
                same_number(value, reference[method][key])
        differences = np.array([r[metric]["difference"] for r in comparisons])
        for key, value in {"mean_difference": float(differences.mean()), "difference_training_seed_sd": float(differences.std(ddof=1))}.items():
            aggregate[metric][key] = value
            same_number(value, reference[key])
    return {"selection_files_checked": 32, "new_final_files_checked": 4,
            "training_seeds": list(SEEDS), "unique_test_cases": 128,
            "selected_steps": selected_steps, "comparisons": comparisons,
            "three_training_seed_summary": aggregate,
            "trainable_parameters": {"lora": 267264, "conditioning": 14605056},
            "new_timing_used_for_comparison": False}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
