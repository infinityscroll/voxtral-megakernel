"""Position, attribution and rescore tests, not additional measurements."""

from bisect import bisect_left
from collections import Counter
from copy import deepcopy
import gzip
import json
import unittest

from experiments.live_next import trial
from tests.test_live_speakers import fake_log
from vox.assets import ROOT, load


def replay(r, cell):
    r.update(cell=cell, sender_sent=r["samples"], sender_total=r["samples"], dropped=0)
    r["upstream"] = deepcopy(r["events"])
    for e in r["upstream"]:
        e["observed_ns"] = e.pop("received_ns")
    r["events"] = trial.replay_events(r["upstream"], cell.endswith("separators"))
    for e in r["events"]:
        e["received_ns"] = e.pop("observed_ns")
    return r


class DeliveryProbe(unittest.TestCase):
    def test_balance(self):
        all_rows = trial.schedule()
        blocks = [all_rows[i : i + 4] for i in range(0, 16, 4)]
        self.assertTrue(all(sorted(row) == sorted(trial.PLAN["cells"]) for row in blocks))
        pairs = Counter((a, b) for row in blocks for a, b in zip(row, row[1:]))
        self.assertEqual(len(pairs), 12)
        self.assertEqual(set(pairs.values()), {1})

    def test_late_or_missing_packet_and_backdated_commit(self):
        r = replay(fake_log(), "normal-marker")
        trial.clocks(r)
        for failure in ("missing", "early", "identity", "event", "trailing"):
            with self.subTest(failure):
                b = deepcopy(r)
                if failure == "missing":
                    b["packets"].pop()
                if failure == "early":
                    b["packets"][1]["ready_ns"] = b["packets"][1]["due_ns"] - 1
                if failure == "identity":
                    b["cell"] = "aligned-marker"
                if failure == "event":
                    b["events"][1]["received_ns"] -= 1
                if failure == "trailing":
                    b["dropped"] = 1
                with self.assertRaises(ValueError):
                    trial.clocks(b)

    def test_shifted_sender_is_an_independent_clock(self):
        r = replay(fake_log(), "aligned-marker")
        ends = list(trial.ends(r["samples"]))
        r["packets"] = []
        for end in ends:
            due = r["origin_ns"] + 62500 * end
            r["packets"].append(
                dict(end_sample=end, due_ns=due, ready_ns=due + 100, dequeued_ns=due + 200)
            )
        for t in r["ticks"]:
            if not t["draining"]:
                p = r["packets"][bisect_left(ends, t["samples"])]
                t.update(packet_due_ns=p["due_ns"], ready_ns=p["ready_ns"], dequeued_ns=p["dequeued_ns"])
        self.assertEqual(r["ticks"][1]["packet_due_ns"], r["ticks"][1]["due_ns"])
        r["summary"] = trial.live_replay.metrics(r)
        trial.clocks(r)
        r["ticks"][1]["packet_due_ns"] += 7_500_000
        with self.assertRaisesRegex(ValueError, "attribution"):
            trial.clocks(r)

    @unittest.skipUnless(
        (ROOT / "results/live/board-b/vllm/reference.json").exists(), "requires debug logs"
    )
    def test_development_bytes_and_edits_not_time_estimates(self):
        base = ROOT / "results/live/board-b"
        reference = load(base / "vllm/reference.json")
        probe = json.loads(gzip.decompress((base / "chosen/development/480/0001.json.gz").read_bytes()))
        for cell in ("normal-marker", "normal-separators"):
            r = replay(deepcopy(probe), cell)
            # Only test callbacks and timeline on these debug logs. This cannot
            # reproduce the receipt times of an unmeasured alternative sink.
            r["summary"] = trial.live_replay.metrics(r)
            trial.clocks(r)
            score = trial.word_score.score(
                reference, r["events"], r["origin_ns"], r["final_text"], r["samples"]
            )
            self.assertEqual(score["edits"], probe["score"]["edits"])
            self.assertEqual(score["revisions"], 0)
            self.assertEqual(score["matches"], probe["score"]["matches"])
