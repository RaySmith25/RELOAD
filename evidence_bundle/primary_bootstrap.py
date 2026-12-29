"""Primary campaign bootstrap, retaining its random stream and arithmetic order.

The resampling and percentile calculations follow the original primary analysis.
Input validation and an optional seed argument support reuse on new runner outputs.
No model, numerical-array library, or external data access is required.
"""
from collections import defaultdict
import math
import random

METHODS = ("target", "free180", "reload_role7000")
BOOTSTRAP_SEED = 20260831
BOOTSTRAP_RESAMPLES = 50000


def paired_cases(rows):
    """Validate complete pairs and return them in the original sample-index order."""
    grouped = {}
    for row in rows:
        if row.get("warmup", False):
            continue
        index = row.get("sample_index")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError("Each measured row needs a nonnegative integer sample_index")
        method = row.get("method")
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        case = grouped.setdefault(index, {})
        if method in case:
            raise ValueError(f"Duplicate case/method: {index}/{method}")
        for key in ("elapsed_s", "target_forwards"):
            value = row.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {key}: {index}/{method}")
        if row["elapsed_s"] == 0:
            raise ValueError("Sampling time must be positive")
        if method != "target":
            value = row.get("strict_al")
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid strict_al: {index}/{method}")
        case[method] = row
    if not grouped:
        raise ValueError("No measured cases")
    identities = set()
    for index, case in grouped.items():
        if set(case) != set(METHODS):
            raise ValueError(f"Incomplete paired case: {index}")
        pairs = [(r.get("seed"), r.get("class_label", r.get("class_id"))) for r in case.values()]
        if any(seed is None or label is None for seed, label in pairs) or len(set(pairs)) != 1:
            raise ValueError(f"Inconsistent seed/class pair: {index}")
        if pairs[0] in identities:
            raise ValueError(f"Duplicate seed/class pair at sample_index {index}")
        identities.add(pairs[0])
    return [grouped[index] for index in sorted(grouped)]


def percentile(sorted_values, q):
    if not sorted_values:
        raise ValueError("empty percentile input")
    p = (len(sorted_values) - 1) * q
    lo = int(p)
    hi = min(lo + 1, len(sorted_values) - 1)
    w = p - lo
    return sorted_values[lo] * (1.0 - w) + sorted_values[hi] * w


def bootstrap(rows_by_case, n=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    if not rows_by_case or n < 1:
        raise ValueError("Bootstrap needs measured cases and at least one resample")
    rng = random.Random(seed)
    out = defaultdict(list)
    count = len(rows_by_case)
    for _ in range(n):
        idx = [rng.randrange(count) for _ in range(count)]
        target_t = sum(rows_by_case[i]["target"]["elapsed_s"] for i in idx) / count
        free_t = sum(rows_by_case[i]["free180"]["elapsed_s"] for i in idx) / count
        ours_t = sum(rows_by_case[i]["reload_role7000"]["elapsed_s"] for i in idx) / count
        out["target_over_reload"].append(target_t / ours_t)
        out["free_over_reload"].append(free_t / ours_t)
        # Keep the AL interval reproducible across Python float-summation implementations.
        out["reload_minus_free_al"].append(
            math.fsum(
                rows_by_case[i]["reload_role7000"]["strict_al"]
                - rows_by_case[i]["free180"]["strict_al"]
                for i in idx
            )
            / count
        )
        out["reload_minus_free_calls"].append(
            sum(
                rows_by_case[i]["reload_role7000"]["target_forwards"]
                - rows_by_case[i]["free180"]["target_forwards"]
                for i in idx
            )
            / count
        )
    return {
        key: [percentile(sorted(values), 0.025), percentile(sorted(values), 0.975)]
        for key, values in out.items()
    }
