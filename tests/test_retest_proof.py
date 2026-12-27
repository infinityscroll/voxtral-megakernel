"""Read-only cross-checks of the second binary. No Torch, model or GPU import."""

from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import unittest

from bench.evidence import activity, online, profile, qualification
from bench.retest_metrics import DESIGN, matrix_meta, selection
from bench.short_replay import host
from vox.assets import ROOT, load, save


class FollowupProof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = ROOT / "results/pro"
        cls.retest = ROOT / "results/retest"
        cls.current, cls.checks = qualification(cls.retest)
        cls.original, _ = qualification(cls.first)
        cls.choice = selection(cls.retest)

    def test_calibration_winner_is_the_measured_binary(self):
        meta = matrix_meta(self.retest, self.current, self.original, self.choice)
        self.assertEqual(meta["incumbent_binary"], DESIGN["original_binary_sha256"])
        self.assertNotEqual(meta["incumbent_binary"], meta["runner_binary"])
        self.assertEqual(self.choice["selected"], "vector")
        self.assertEqual(self.choice["rejected"], [])
        self.assertEqual(self.checks["capacity"]["file_policy"], 3)
        self.assertEqual(self.choice["medians"]["vector"], min(self.choice["medians"].values()))

    def test_all_modes_and_the_extra_short_branch(self):
        self.assertEqual((self.checks["steps"], self.checks["chain"]), (187, 32))
        for info in self.checks["numerical"].values():
            self.assertEqual(set(info.values()), {0.0})
        expected = {"full": 1, "graph": 159, "graph-compact": 133, "graph-layer": 26, "layerwise": 26}
        self.assertEqual({k: v["per_tick"] for k, v in self.checks["controls"].items()}, expected)
        self.assertEqual({v["ticks"] for v in self.checks["controls"].values()}, {48})
        self.assertTrue(
            all(r["different"] == 0 for r in load(self.retest / "ops.json")["local_attention"])
        )
        self.assertEqual(len(activity(self.retest, self.current)), 5)
        self.assertEqual(online(self.retest, self.current)["decisions"], 49)
        self.assertGreater(profile(self.retest, self.current)["dram_reads"], 0)

    def test_reconstruct_actual_blind_file_matrix(self):
        from bench.retest_metrics import verify

        r, _, _ = verify(self.retest, self.first)
        self.assertEqual((r["timed_files"], r["status"], r["errors"]), (1120, "PASS", []))
        self.assertEqual(set(r["arms"]), set(DESIGN["arms"]))
        for row in r["arms"].values():
            self.assertEqual(
                (row["word_errors"], row["reference_words"], row["decisions"]), (26, 548, 2964)
            )
        self.assertTrue(r["primary_win"] and r["lowest_median"])
        self.assertGreater(r["effects"]["graph"]["paired_95"][0], 0)
        self.assertEqual(r["effects"]["graph"]["full_faster_clips"], 32)
        self.assertEqual(r["effects"]["graph-layer"]["full_faster_clips"], 31)
        self.assertEqual(min(r["effects"], key=lambda k: r["effects"][k]["reduction"]), "graph-layer")

    def test_supplementary_decoder_and_short_sum(self):
        from bench.evidence import decoder
        from bench.positions import summarize

        result = decoder(self.retest, self.current)
        self.assertEqual((result["selected"], result["measured_events"]), ("graph", 30000))
        self.assertEqual(
            result["block_wins"], {"stock": 60, "graph": 60, "graph-layer": 60, "layerwise": 60}
        )
        self.assertEqual(summarize(self.retest)["blocks_won_on_total"], 20)
        self.assertEqual(summarize(self.retest)["positions_won"], 94)
        # The 159-node graph retains a small short p99 advantage. Keep it visible.
        short = result["contexts"]["short"]
        self.assertGreater(short["full"]["p99"], short["graph"]["p99"])

    def test_omitting_one_compact_probe_fails(self):
        with TemporaryDirectory() as d:
            copy = Path(d) / "retest"
            # Only copy proof inputs, not potentially large evaluations or raw traces.
            shutil.copytree(
                self.retest, copy, ignore=shutil.ignore_patterns("files", "decoder", "stream")
            )
            path = copy / "ops.json"
            ops = load(path)
            del ops["local_attention"][64]
            save(path, ops)
            with self.assertRaisesRegex(ValueError, "compact attention"):
                qualification(copy)

    def test_published_host_spans_cannot_be_swapped(self):
        root = ROOT / "results/diagnostic"
        for folder, label in [(self.first, "original"), (self.retest, "retest")]:
            rows = load(root / (label + "-host.json"))
            self.assertGreater(host(folder, rows)["full"], 0)
            records = rows["modes"]["full"]
            samples = records["samples_us"]
            self.assertEqual(len(samples), 48)
            samples[2] = -1
            with self.assertRaisesRegex(ValueError, "bad span"):
                host(folder, rows)
        with self.assertRaisesRegex(ValueError, "different submission"):
            host(self.first, load(root / "retest-host.json"))


if __name__ == "__main__":
    unittest.main()
