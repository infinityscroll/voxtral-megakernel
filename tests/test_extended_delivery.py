"""Synthetic admission checks for the optional development probe."""

import unittest
from experiments.live_next import extended as ex


class Admission(unittest.TestCase):
    def report(self):
        return dict(
            release=False,
            matched_ids_text_stops_edits=True,
            timings={
                name: dict(
                    scheduled_to_id_ms=dict(n=768, p99=14.9 if name.startswith("aligned-") else 19),
                    dropped_samples=0,
                    late_ids=0,
                    late_deliveries=0,
                    revisions=0,
                    words=dict(reference_coverage=0.8),
                )
                for name in ex.trial.PLAN["cells"]
            },
        )

    def test_requires_both_aligned_pilot_results(self):
        ex.admission(self.report())
        for name in ("aligned-marker", "aligned-separators"):
            for field, value in (("n", 767), ("p99", 15)):
                bad = self.report()
                bad["timings"][name]["scheduled_to_id_ms"][field] = value
                with self.assertRaises(ValueError):
                    ex.admission(bad)

    def test_stop_on_mismatch_drop_or_late(self):
        for key in ("revisions", "dropped_samples", "late_ids", "late_deliveries", "words"):
            bad = self.report()
            bad["timings"]["normal-marker"][key] = 1 if key != "words" else {"reference_coverage": 0.79}
            with self.assertRaises(ValueError):
                ex.admission(bad)
        for bad in (
            dict(self.report(), release=True),
            dict(self.report(), matched_ids_text_stops_edits=False),
            dict(self.report(), timings={}),
        ):
            with self.assertRaises(ValueError):
                ex.admission(bad)
