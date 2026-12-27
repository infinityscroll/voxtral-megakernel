"""Offline integrity tests for the published PRO 6000 evidence, not new GPU runs."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from bench.evidence import ARMS, activity, choose, decoder, files, lines, online, qualification, streams
from vox.assets import ROOT, load


PRO = ROOT / "results/pro"


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.checks = qualification(PRO)

    def test_real_replays_and_physical_activities(self):
        self.assertEqual(self.checks["steps"], 156)
        self.assertEqual(self.checks["chain"], 32)
        for kind in ("hidden", "key", "value", "logits"):
            self.assertEqual(self.checks["numerical"][kind]["max_abs"], 0)
        counts = self.checks["controls"]
        self.assertEqual(
            {k: v["total"] for k, v in counts.items()},
            {"full": 48, "layerwise": 1248, "graph-layer": 1248, "graph": 7632},
        )
        self.assertEqual(self.checks["ops"]["scores"]["elements"], 1073872896)
        self.assertTrue(self.checks["warnings"])

    def test_independent_instrumentation(self):
        sample = activity(PRO, self.meta)
        self.assertEqual(set(sample), set(ARMS))
        self.assertTrue(all(v > 0 for v in sample.values()))
        r = online(PRO, self.meta)
        self.assertEqual(r["decisions"], 49)
        self.assertIsNone(r["samples"]["burst"]["full"]["missed"])

    def test_selected_graph_not_changed_after_measurement(self):
        data = load(PRO / "decoder/calibration.json")
        self.assertEqual(choose(data), "graph-layer")
        data["selected"] = "graph"
        with self.assertRaisesRegex(ValueError, "wrong graph"):
            choose(data)
        data["selected"] = "graph-layer"
        data["trials"]["graph"].pop()
        with self.assertRaisesRegex(ValueError, "calibration blocks"):
            choose(data)

    def test_rebuild_all_matched_blocks(self):
        data = decoder(PRO, self.meta)
        self.assertEqual(data["measured_events"], 30000)
        self.assertEqual(set(data["block_wins"]), set(ARMS) - {"full"})
        self.assertTrue(all(v == 60 for v in data["block_wins"].values()))
        self.assertLess(data["paired"][data["selected"]]["paired_percentile_95"][1], 1)

    def test_quality_and_short_tape_reversal(self):
        from bench.positions import summarize

        result = files(PRO, self.meta)
        self.assertEqual((result["timed_files"], result["files"], result["errors"]), (480, 32, []))
        for r in result["arms"].values():
            self.assertEqual((r["word_errors"], r["reference_words"], r["decisions"]), (21, 727, 3543))
        timing = summarize(PRO)
        self.assertEqual((timing["blocks_won_on_median"], timing["blocks_won_on_total"]), (20, 0))
        self.assertEqual(timing["positions_won"], 54)

    def test_all_streams_from_raw_frames(self):
        selected = choose(load(PRO / "decoder/calibration.json"))
        result = streams(PRO, self.meta, selected)
        self.assertTrue(result["all_streams_match"])
        self.assertEqual(result["decisions"], 11251)
        self.assertEqual(set(result["arms"]), set(ARMS))
        self.assertEqual(sum(r["ticks"] for r in result["arms"].values()), 56250)
        self.assertTrue(result["all_deadlines_met"])
        for arm in result["arms"].values():
            self.assertEqual(arm["ticks"], 11250)
            self.assertEqual(sum(t["missed"] for t in arm["by_audio_minute"]), arm["missed"])
            self.assertEqual(arm["max_age_ms"] > 80, arm["missed"] > 0)
            self.assertIsNone(arm["total_active_gpu_s_per_audio_hour"])
            self.assertEqual(arm["dropped"], 0)

    def test_bad_raw_events_are_not_averaged_away(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            shutil.copytree(PRO / "decoder", path / "decoder")
            log = path / "decoder/events.jsonl"
            rows = lines(log)

            def changed(update, reason):
                bad = deepcopy(rows)
                update(bad)
                log.write_text("".join(json.dumps(row) + "\n" for row in bad))
                with self.assertRaisesRegex(ValueError, reason):
                    decoder(path, self.meta)

            changed(lambda t: t.pop(), "incomplete")
            changed(
                lambda t: t[1]["controlled_ids"].__setitem__(0, t[1]["controlled_ids"][0] + 1), "teacher"
            )
            changed(lambda t: t[7]["ms"].__setitem__(38, -1), "bad step")
            changed(lambda t: t[22].update(order=8), "order")
            changed(
                lambda t: t[next(i for i, r in enumerate(t) if r["mode"] == "full")]["ms"].__setitem__(
                    2, 1000
                ),
                "pairs",
            )
