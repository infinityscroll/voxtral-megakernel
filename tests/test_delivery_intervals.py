from collections import Counter
from random import Random
import math
import unittest

from bench.delivery_intervals import paired, PooledTail


class SpeakerIntervals(unittest.TestCase):
    def test_nearest_rank_preserves_ties_and_speaker_multiplicity(self):
        rows = [[1, 1, 5, 8], [1, 3, 5, 30, 30, 30, 300], [1], [7, 7, 7, 7]]
        rng = Random(11)
        groups = PooledTail(rows)
        for _ in range(35):
            sample = rng.choices(range(4), k=4)
            reference = sorted(t for idx in sample for t in rows[idx])
            for pct in (1, 10, 50, 95, 99, 100):
                self.assertEqual(
                    groups.percentile(Counter(sample), pct),
                    reference[math.ceil(pct * len(reference) / 100) - 1],
                )

    def test_both_arms_draw_same_speakers_not_pooled_ticks(self):
        base = {"b": [2] * 400, "a": [3] * 3, "d": [4, 5, 6]}
        client = {k: [n * 0.5 for n in v] for k, v in reversed(list(base.items()))}
        result = paired(base, client, draws=300)
        self.assertEqual(result["reduction_95"], [0.5, 0.5])
        self.assertEqual(result["speedup"], 2)
        rng = Random(20261227)
        savings = []
        for _ in range(300):
            draw = rng.choices(sorted(base), k=3)
            values = sorted(t for key in draw for t in base[key])
            savings.append(values[math.ceil(0.95 * len(values)) - 1] * 0.5)
        self.assertEqual(result["saving_ms_95"], [sorted(savings)[i] for i in (7, 292)])

    def test_no_missing_units_or_invalid_clock(self):
        for candidate in ({"a": [1]}, {"a": [], "b": [2]}, {"a": [float("inf")], "b": [5]}):
            with self.assertRaises(ValueError):
                paired({"a": [1], "b": [2]}, candidate, draws=50)
