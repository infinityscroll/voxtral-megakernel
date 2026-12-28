"""No network. Preserve the real 240 ms refusal and distinguish unrelated failures."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import wire_observations as w
from vox.assets import ROOT


class FailClosed(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(stock=ROOT / "results/live/board-b/chosen/speakers")
        if not (self.args.stock / "failure.json").exists():
            self.skipTest("requires recorded failure")

    def test_known_stock_rejection_is_not_an_award(self):
        with patch.object(w.a, "audit", side_effect=ValueError("stock provenance")):
            self.assertEqual(w.failed_provenance(self.args), "stock provenance")
        with patch.object(w.a, "audit", return_value={"gates": {"native_word_gate": True}}):
            with self.assertRaisesRegex(ValueError, "must not admit"):
                w.failed_provenance(self.args)

    def test_registered_resampling_and_order(self):
        units = {w.a.NATIVE: {"native": []}, w.a.VLLM: {"vllm": []}}
        with patch.object(w.word_score, "paired") as paired:
            w.paired_words(units)
            paired.assert_called_once_with(
                units[w.a.VLLM], units[w.a.NATIVE], repeats=4, seed=20261227, draws=10000
            )

    def test_actual_pilot_clocks_and_input_loss(self):
        for slot in range(2):
            path = ROOT / f"results/live/board-b/wire/debug/{slot}/wire/ami-IN1001-A.json.gz"
            r = w.a.read(path)
            out = w.client_clocks([r])
            self.assertEqual((out["packets"], out["decisions_including_drain"]), (800, 210))
            self.assertEqual(out["committed_before_eof"], 1)
            self.assertFalse(out["server_consumption_verified"])
            self.assertGreater(out["first_word_ms"]["p50"], out["first_partial_ms"]["p50"])
            for k in ("source_jitter_ms", "queue_ms", "due_to_sent_ms", "sends_over_20ms"):
                self.assertEqual(out[k], r["summary"][k])
            with self.assertRaisesRegex(ValueError, "missing client input"):
                w.client_clocks([dict(r, dropped_samples=1)])

    def test_distinct_wire_and_text_clocks(self):
        clips = {
            name: [w.a.read(ROOT / f"results/live/board-b/wire/debug/{slot}/wire/ami-IN1001-A.json.gz")]
            for slot, name in enumerate((w.a.VLLM, w.a.NATIVE))
        }
        out = w.cross_server(clips)
        self.assertEqual(
            (out["recordings"], out["same_final_text"], out["same_delta_strings"]), (1, 0, 0)
        )
        self.assertGreater(out["common_endpoints"], 0)
        self.assertEqual(
            out["same_commit_ordinal"] + out["native_earlier_ordinal"] + out["vllm_earlier_ordinal"],
            out["common_endpoints"],
        )
        clips[w.a.NATIVE].append(dict(clips[w.a.NATIVE][0], final_text="changed"))
        with self.assertRaisesRegex(ValueError, "unstable output ordinals"):
            w.cross_server(clips)

    def test_unrelated_failure_must_stop(self):
        with patch.object(w.a, "audit", side_effect=ValueError("early packet")):
            with self.assertRaisesRegex(ValueError, "early packet"):
                w.failed_provenance(self.args)
