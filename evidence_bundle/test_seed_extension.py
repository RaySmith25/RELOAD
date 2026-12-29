"""Small synthetic unit tests for the read-only training-seed analysis helpers."""
import copy
import unittest
import numpy as np
from seed_extension import STEPS, checked_rows, choose_step, paired_comparison


def fixture():
    rows = [dict(method="lora", warmup=False, seed=i, class_label=i + 10,
                 strict_al=float(i + 1), target_forwards=float(5 - i), wall_seconds=1.) for i in range(2)]
    return dict(pass_integrity=True, paired_cases=2, world_size=1, horizon=8, cfg=1.5,
                profiled=False, protocol=dict(strict_verifier_modified=False),
                live_gate={"lora": {"passed": True}}, rows=rows,
                summary={"lora": dict(strict_al=1.5, target_forwards=4.5, wall_seconds=1.)})


class SeedExtensionTests(unittest.TestCase):
    def test_warmup_excluded(self):
        data = fixture()
        data["rows"].append(dict(data["rows"][0], warmup=True, strict_al=99.))
        self.assertEqual(len(checked_rows(data, "lora", 2)), 2)

    def test_duplicate_rejected(self):
        data = fixture()
        data["rows"][1] = copy.deepcopy(data["rows"][0])
        with self.assertRaises(AssertionError):
            checked_rows(data, "lora", 2)

    def test_order_mismatch_rejected(self):
        with self.assertRaises(AssertionError):
            checked_rows(fixture(), "lora", 2, [(1, 11), (0, 10)])

    def test_modified_summary_rejected(self):
        data = fixture()
        data["summary"]["lora"]["strict_al"] += .1
        with self.assertRaises(AssertionError):
            checked_rows(data, "lora", 2)

    def test_runtime_gate_rejected(self):
        data = fixture()
        data["live_gate"]["lora"]["passed"] = False
        with self.assertRaises(AssertionError):
            checked_rows(data, "lora", 2)

    def test_nonfinite_rejected(self):
        data = fixture()
        data["rows"][0]["strict_al"] = float("nan")
        with self.assertRaises(AssertionError):
            checked_rows(data, "lora", 2)

    def test_earlier_step_breaks_ties(self):
        values = dict.fromkeys(STEPS, 1.)
        values[250] = values[1000] = 2.
        self.assertEqual(choose_step(values), 250)

    def test_missing_candidate_rejected(self):
        with self.assertRaises(AssertionError):
            choose_step({200: 1.})

    def test_paired_constant_difference(self):
        a = fixture()["rows"]
        b = copy.deepcopy(a)
        for row in b:
            row["strict_al"] -= .25
        result = paired_comparison(a, b, np.array([[0, 0], [0, 1], [1, 1]]))
        self.assertEqual(result["strict_al"]["paired_case_ci95"], [.25, .25])
        self.assertEqual(result["target_forwards"]["difference"], 0.)

    def test_unpaired_comparison_rejected(self):
        a = fixture()["rows"]
        with self.assertRaises(AssertionError):
            paired_comparison(a, a[::-1], np.array([[0, 1]]))


if __name__ == "__main__":
    unittest.main()
