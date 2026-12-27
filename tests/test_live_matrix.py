import tempfile
import unittest
import json
from collections import Counter
from pathlib import Path

from bench.live_matrix import balance, effects, summary, CELLS, SPEC, digest


class Matrix(unittest.TestCase):
    def test_balance_and_actual_boundaries(self):
        rows = balance(CELLS, 12)
        self.assertEqual(rows, balance(CELLS, 12))
        series = sum(rows, [])
        for j in range(4):
            self.assertEqual(set(Counter(row[j] for row in rows).values()), {3})
        transitions = Counter(zip(series, series[1:]))
        self.assertEqual(len(transitions), 12)
        self.assertFalse(any(a == b for a, b in transitions))
        self.assertEqual(set(transitions.values()), {3, 4})
        self.assertEqual(set(Counter(p for row in rows for p in zip(row, row[1:])).values()), {3})

    def test_direction_and_matching(self):
        self.assertEqual(effects({"a": [4] * 3, "b": [2] * 3}, "a", "b", 20)["paired_95"], [0.5, 0.5])
        with self.assertRaises(ValueError):
            effects({"a": [4] * 2, "b": [2] * 3}, "a", "b", 20)

    def test_reject_incomplete_and_swapped_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "plan.json").write_text(
                json.dumps(
                    dict(
                        plan="cells",
                        arms=CELLS,
                        blocks=1,
                        order=balance(CELLS, 1),
                        protocol=digest(SPEC),
                    )
                )
            )
            log = p / "bursts.jsonl"
            log.write_text("")
            with self.assertRaisesRegex(ValueError, "missing"):
                summary(p)
            log.write_text((json.dumps(dict(block=0, order=3, arm="wrong")) + "\n") * 4)
            with self.assertRaisesRegex(ValueError, "order"):
                summary(p)
