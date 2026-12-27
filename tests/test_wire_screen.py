"""The optional network comparator must be chosen on development speech only."""

import unittest

from bench import wire_screen as screen


class DevelopmentChoice(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(mode=mode, p95=1000, errors=7, deletions=4, complete=True)
            for mode in screen.PLAN["modes"]
        ]

    def test_unavailable_or_incomplete(self):
        with self.assertRaisesRegex(ValueError, "missing graph"):
            screen.select(self.rows[:-1])
        self.rows[0]["complete"] = False
        with self.assertRaisesRegex(ValueError, "missing combined"):
            screen.select(self.rows)

    def test_faster_but_ineligible(self):
        for change in (
            dict(p95=990.001),
            dict(p95=970, errors=8),
            dict(p95=950, deletions=5),
            dict(p95=900, complete=False),
        ):
            row = [self.rows[0], {**self.rows[1], **change}, self.rows[2]]
            self.assertEqual(screen.select(row), self.rows[0]["mode"])
        self.rows[2]["p95"] = 990
        self.assertEqual(screen.select(self.rows), self.rows[2]["mode"])

    @unittest.skipUnless(
        (screen.BOARD / "wire-pilot-index.json").is_file(), "requires development evidence"
    )
    def test_recompute_actual_selection_and_wire_pilot(self):
        report = screen.inspect()
        self.assertEqual(report["selected"], "FULL_AND_PIECEWISE")
        for r in report["loopback"].values():
            self.assertEqual((r["wire_ordinal_ms"]["n"], r["over_80_ms"]), (192, 0))
            self.assertEqual((r["errors"], r["deletions"]), (7, 4))
