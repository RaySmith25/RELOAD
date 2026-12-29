"""Weight-free regression tests for the primary statistical protocol."""
import copy
import json
from pathlib import Path
import unittest

from primary_bootstrap import bootstrap, paired_cases, percentile

ROOT = Path(__file__).resolve().parent


class PrimaryBootstrapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads((ROOT / 'evidence/primary_latency/u2_g8_paper_three_strict256.json').read_text(encoding='utf-8'))['rows']
        cls.summary = json.loads((ROOT / 'evidence/primary_latency/summary.json').read_text(encoding='utf-8'))

    def test_all_recorded_intervals(self):
        actual = bootstrap(paired_cases(self.rows), self.summary['bootstrap_resamples'], self.summary['bootstrap_seed'])
        self.assertEqual(actual, self.summary['paired_bootstrap_95ci'])

    def test_row_order_does_not_change_sample_index_order(self):
        forward = paired_cases(self.rows)
        reverse = paired_cases(list(reversed(self.rows)))
        self.assertEqual(forward, reverse)
        self.assertEqual(bootstrap(forward, 20), bootstrap(reverse, 20))

    def test_warmup_excluded(self):
        self.assertEqual(paired_cases(self.rows + [{'warmup': True}]), paired_cases(self.rows))

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            paired_cases(self.rows + [self.rows[0]])

    def test_incomplete_case_rejected(self):
        with self.assertRaises(ValueError):
            paired_cases(self.rows[1:])

    def test_pair_identity_mismatch_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[0]['seed'] += 1
        with self.assertRaises(ValueError):
            paired_cases(rows)

    def test_invalid_time_rejected(self):
        for value in (0, -1, float('nan'), float('inf')):
            rows = copy.deepcopy(self.rows)
            rows[0]['elapsed_s'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                paired_cases(rows)

    def test_empty_inputs_rejected(self):
        with self.assertRaises(ValueError):
            paired_cases([])
        with self.assertRaises(ValueError):
            bootstrap([], 10)
        with self.assertRaises(ValueError):
            bootstrap(paired_cases(self.rows), 0)

    def test_percentile_interpolation(self):
        self.assertEqual(percentile([0.0, 10.0], .025), .25)
        self.assertEqual(percentile([0.0, 10.0], .975), 9.75)
        with self.assertRaises(ValueError):
            percentile([], .5)


if __name__ == '__main__':
    unittest.main()
