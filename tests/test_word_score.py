"""Synthetic text deliveries only. No checkpoint, audio, clock measurements or CUDA."""

import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bench.word_score import paired, score
from vox.stream import word_error_rate

ORIGIN = 2**60 + 17  # Subtract clocks as integers before converting to ms.


def event(kind, text, ms, index=0, audio=16000, draining=False):
    return dict(
        kind=kind,
        text=text,
        received_ns=ORIGIN + ms * 1_000_000,
        index=index,
        audio_samples=audio,
        draining=draining,
    )


def reference(text, *ends):
    words = text.split()
    return [dict(word=w, end_sample=n) for w, n in zip(words, ends or [16000] * len(words), strict=True)]


def delivered(ref, deltas, times=None):
    times = times or [1000 + 10 * i for i in range(len(deltas))]
    events = [event("commit", t, ms, i) for i, (t, ms) in enumerate(zip(deltas, times, strict=True))]
    final = "".join(deltas).strip()
    events.append(event("final", final, max(times, default=1000) + 100, len(events), draining=True))
    return score(ref, events, ORIGIN, final, 16000)


class WordScoreTests(unittest.TestCase):
    def test_client_receipts_and_signed_nearest_ranks_include_drain(self):
        events = [
            event("partial", " He", 360, 3, 3200),
            event("partial", " Hel", 420, 4, 6000),
            event("commit", " Hello", 550, 5, 8000),
            event("partial", " world", 551, 5, 8000),
            event("commit", " world!", 1150, 13, draining=True),
            event("final", "Hello world!", 1230, 14, draining=True),
        ]
        events[2]["id_ns"] = ORIGIN + 490_000_000
        events[4]["received_ns"] += 1
        r = score(reference("HELLO world", 9601, 14400), events, ORIGIN, "Hello world!", 16000)
        self.assertTrue(r["complete"])
        self.assertEqual((r["revisions"], r["early_receipts"]), (0, 0))
        self.assertEqual((r["first_partial_ms"], r["first_commit_ms"]), (360, 550))
        self.assertEqual((r["finalization_ms"], r["speech_end_to_final_ms"]), (230, 330))
        self.assertEqual(r["latency_ms"], dict(p50=-50.0625, p95=250.000001, p99=250.000001))
        a, b = r["pairs"]
        self.assertEqual(
            (a["event_index"], a["decision_index"], a["received_ns"]), (2, 5, events[2]["received_ns"])
        )
        self.assertFalse(a["draining"])
        self.assertTrue(b["draining"])
        json.dumps(r, allow_nan=False)

    def test_compounds_equal_ends_and_unicode_across_deltas(self):
        ref = reference("CO-OP CAN’T café Ⅲ Straße", 8000, 9000, 9000, 10000, 11000)
        deltas = [" Co", "-", "op", "!", " CAN", "'", "T", " ca", "fe", "\u0301", " iii STRASSE", "!!!"]
        r = delivered(ref, deltas)
        self.assertEqual(
            (r["reference_words"], r["hypothesis_words"], r["matches"], r["wer"]), (6, 6, 6, 0)
        )
        self.assertEqual((r["endpoint_words"], r["timed_matches"], r["coverage"]), (5, 5, 1))
        self.assertEqual((r["untimed_reference_words"], r["reference_coverage"]), (1, 5 / 6))
        self.assertEqual([p["source_index"] for p in r["pairs"]], list(range(5)))
        self.assertEqual([p["reference_index"] for p in r["pairs"]], [1, 2, 3, 4, 5])
        self.assertEqual([p["event_index"] for p in r["pairs"]], [2, 6, 9, 10, 10])
        # A missing last piece cannot borrow the compound's timestamp for the first piece.
        r = delivered(reference("co-op"), ["co"])
        self.assertEqual((r["matches"], r["wer"], r["missing_endpoints"], r["coverage"]), (1, 0.5, 1, 0))
        self.assertIsNone(r["latency_ms"])

    def test_only_changed_suffix_gets_later_receipt(self):
        r = delivered(
            reference("foo bar can't done"),
            [".", " foo", "-", "bar", "!", " ", "can", "’", "t", "\tDONE.", " "],
        )
        self.assertEqual([p["event_index"] for p in r["pairs"]], [1, 3, 8, 9])
        self.assertEqual((r["first_commit_ms"], r["first_committed_word_ms"]), (1000, 1010))
        self.assertIsNone(r["first_partial_ms"])
        r = delivered(reference("today"), ["to", "day", "..."])
        self.assertEqual((r["first_committed_word_ms"], r["pairs"][0]["latency_ms"]), (1010, 10))

    def test_edits_missing_words_and_tail_are_not_latency_observations(self):
        r = delivered(reference("a b c d e f g h i"), ["a x c d f extra g h"])
        self.assertEqual((r["insertions"], r["substitutions"], r["deletions"]), (1, 1, 2))
        self.assertEqual(
            (r["matches"], r["missing_words"], r["omissions"], r["tail_errors"]), (6, 3, [4, 8], 1)
        )
        self.assertEqual((r["word_errors"], r["wer"], r["coverage"]), (4, 4 / 9, 6 / 9))
        self.assertEqual([p["reference_index"] for p in r["pairs"]], [0, 2, 3, 5, 6, 7])
        self.assertEqual([p["hypothesis_index"] for p in r["pairs"]], [0, 2, 3, 4, 6, 7])
        self.assertEqual(delivered(reference("keep a b"), ["keep wrong extra end"])["tail_errors"], 3)

    def test_provisional_rewrites_not_extensions(self):
        events = [
            event(kind, text, 1000 + i, i)
            for i, (kind, text) in enumerate(
                [
                    ("partial", " I"),
                    ("partial", " It"),
                    ("commit", " It"),
                    ("partial", " ca"),
                    ("partial", " car"),
                    ("partial", " cat"),
                    ("commit", " dog"),
                    ("final", "It dog"),
                ]
            )
        ]
        r = score(reference("it dog"), events, ORIGIN, "It dog", 16000)
        self.assertEqual((r["revisions"], r["wer"], r["complete"]), (2, 0, True))

    def test_missing_final_cancel_and_early_eos_remain_visible(self):
        ref = reference("hi bye", 8000, 14000)
        events = [event("commit", "hi", 700, 1, 9000)]
        r = score(ref, events, ORIGIN, "hi", 16000)
        self.assertFalse(r["complete"])
        self.assertEqual(r["incomplete_reasons"], ["missing_final"])
        self.assertIsNone(r["finalization_ms"])
        self.assertIsNone(r["unconsumed_samples"])
        self.assertEqual((r["wer"], r["coverage"], r["timed_matches"]), (0.5, 0.5, 1))
        events.extend([event("partial", " by", 800, 2, 9600), event("final", "hi", 825, 2, 9600)])
        r = score(ref, events, ORIGIN, "hi", 16000)
        self.assertEqual(r["incomplete_reasons"], ["unconsumed_samples", "uncommitted_partial"])
        self.assertEqual((r["unconsumed_samples"], r["revisions"], r["omissions"]), (6400, 1, [1]))
        self.assertEqual(r["finalization_ms"], -175)
        r = score(ref, [], ORIGIN, "", 16000)
        self.assertEqual((r["omissions"], r["missing_words"], r["coverage"], r["wer"]), ([0, 1], 2, 0, 1))
        self.assertIsNone(r["latency_ms"])
        self.assertIsNone(r["first_commit_ms"])

    def test_empty_reference_silence_and_hallucination(self):
        for ref in ([], reference("...")):
            r = delivered(ref, ["noise"])
            self.assertEqual((r["insertions"], r["wer"], r["coverage"], r["pairs"]), (1, None, None, []))
        r = score([], [event("final", "", 0, -1, 0, True)], ORIGIN, "", 0)
        self.assertTrue(r["complete"])
        self.assertIsNone(r["speech_end_to_final_ms"])
        self.assertEqual(r["word_errors"], 0)

    def test_reject_malformed_timelines_and_changed_text(self):
        first = event("partial", " h", 1000, 1, 12000)
        commit = event("commit", " hi", 1010, 2)
        final = event("final", "hi", 1020, 3, draining=True)
        bad = [
            dict(kind="preview"),
            dict(text=1),
            dict(received_ns=ORIGIN),
            dict(received_ns=True),
            dict(index=0),
            dict(index=2.0),
            dict(audio_samples=11999),
            dict(audio_samples=16001),
            dict(draining=0),
            dict(id_ns=commit["received_ns"] + 1),
            dict(text=" Hi"),
        ]
        traces = [[first, dict(commit, **change), final] for change in bad]
        traces.extend(
            [
                [dict(commit, draining=True), dict(final, draining=False)],
                [commit, dict(final, text="Hi")],
                [commit, final, final],
                [commit, final, commit],
                [first, final],
                [{}, commit, final],
                [dict(first, index=-1), commit, final],
            ]
        )
        for events in traces:
            with self.subTest(events=events), self.assertRaises(ValueError):
                score(reference("hi"), events, ORIGIN, "hi", 16000)
        with self.assertRaises(ValueError):
            score(reference("hi"), [commit], ORIGIN, " hi", 16000)

    def test_reject_invalid_reference_and_clock(self):
        for ref in (
            [{}],
            [dict(word=None, end_sample=1)],
            reference("a b", 2, 1),
            reference("b", 0),
            reference("a", True),
            reference("a", 16001),
            reference("a", 1.5),
        ):
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                delivered(ref, ["a"])
        for origin, n in ((False, 16000), (-1, 16000), (0, -1), (0, 16000.0)):
            with self.assertRaises(ValueError):
                score([], [], origin, "", n)

    def test_time_blind_alignment_and_legacy_distance(self):
        r = delivered(reference("a a", 2000, 15000), ["a"])
        self.assertEqual(r["pairs"][0]["reference_index"], 0)
        r = delivered(reference("a"), ["a", " a"])
        self.assertEqual(r["pairs"][0]["event_index"], 0)
        r = delivered(reference("a b"), ["b a"])
        self.assertEqual((r["word_errors"], r["matches"]), (2, 1))
        texts = [" ".join(s) for size in range(4) for s in product("ab", repeat=size)]
        for ref, hyp in product(texts[1:], texts):
            r = delivered(reference(ref), [hyp] if hyp else [])
            self.assertEqual(r["wer"], word_error_rate([(ref, hyp)])["wer"], (ref, hyp))
            self.assertEqual(r["matches"] + r["missing_words"], r["reference_words"])

    def test_long_synthetic_session_with_insert_substitute_delete(self):
        words = [f"w{i}" for i in range(1600)]
        ref = reference(" ".join(words), *range(16, 25601, 16))
        words[3] = "other"
        del words[500]
        words.insert(1000, "extra")
        final = " ".join(words)
        events = [event("commit", " " + word, i + 501, i, (i + 1) * 16) for i, word in enumerate(words)]
        events.append(event("final", final, 2200, 1600, 25600, True))
        r = score(ref, events, ORIGIN, final, 25600)
        self.assertEqual((r["word_errors"], r["timed_matches"], r["omissions"]), (3, 1598, [500]))
        self.assertEqual((r["pairs"][-1]["event_index"], r["latency_ms"]["p95"]), (1599, 500))

    def test_cli_diagnostic_and_exit_codes(self):
        with TemporaryDirectory() as directory:
            ref, run = [Path(directory) / name for name in ("reference.json", "run.json")]
            ref.write_text(json.dumps(reference("hello")))
            events = [event("commit", "Hello", 1100), event("final", "Hello", 1200)]
            data = dict(events=events, origin_ns=ORIGIN, final_text="Hello", samples=16000)
            for extra, expected, message in [
                ({}, 0, None),
                (
                    dict(clock="paced", reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest()),
                    0,
                    None,
                ),
                (dict(events=events[:1]), 1, None),
                (dict(status="INCOMPLETE"), 1, None),
                (dict(events=events[1:]), 2, "commit"),
                (dict(clock="burst"), 2, "paced"),
                (dict(reference_sha256="0" * 64), 2, "digest"),
            ]:
                run.write_text(json.dumps({**data, **extra}))
                p = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-S",
                        "-m",
                        "bench.word_score",
                        "--reference",
                        ref,
                        "--run",
                        run,
                    ],
                    cwd=Path(__file__).resolve().parents[1],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p.returncode, expected, p.stderr)
                if message is None:
                    self.assertEqual(json.loads(p.stdout)["complete"], expected == 0)
                else:
                    self.assertIn(message, p.stderr)


class PairedTests(unittest.TestCase):
    def test_per_word_repeat_medians_then_paired_speaker_resampling(self):
        times = [[1050, 1060], [1090, 1130], [1110, 1150], [1900, 2000]]
        a = {
            "x": [delivered(reference("a b"), ["a", " b"], t) for t in times],
            "y": [delivered(reference("c d e"), ["c d", " e"], [1200, 1300])] * 4,
        }
        b = {
            "x": [delivered(reference("a b"), ["a", " wrong"], [1050, 1800])] * 4,
            "y": [delivered(reference("c d e"), ["c d", " e"], [1150, 1250])] * 4,
        }
        r = paired(a, b, draws=200)
        self.assertEqual(r, paired(dict(reversed(a.items())), b, draws=200))
        self.assertEqual((r["common_endpoints"], r["repeats"], r["seed"]), (4, 4, 20261227))
        self.assertEqual((r["baseline"]["timed_matches"], r["candidate"]["coverage"]), (5, 0.8))
        self.assertEqual(
            (r["baseline"]["latency_ms"]["p95"], r["candidate"]["latency_ms"]["p95"]), (300, 250)
        )
        self.assertEqual((r["p95_saving_ms"], r["wer_delta"]), (50, 0.2))
        # Sampling only x gives a 140 - 50 ms saving, not 1000 - 50 or 100 - 50.
        self.assertEqual(r["paired_95"], dict(p95_saving_ms=[50, 90], wer_delta=[0, 0.5]))
        self.assertAlmostEqual(r["reduction"], 1 / 6)
        self.assertEqual(r["speedup"], 1.2)
        a["x"][1] = delivered(reference("a b"), ["a wrong"])
        with self.assertRaisesRegex(ValueError, "alignment"):
            paired(a, b, draws=200)

    def test_no_silent_dropping_or_clock_substitution(self):
        a = {key: [delivered(reference(key), [key])] for key in ("x", "y")}
        self.assertIsNone(paired(a, a, repeats=1, draws=100)["reduction"])
        for b in (
            {"x": a["x"]},
            dict(a, x=a["y"]),
            dict(a, x=[delivered(reference("x"), ["y"])]),
            dict(a, x=[delivered(reference("x"), ["x"], [900])]),
            dict(a, x=[score(reference("x"), [], ORIGIN, "", 16000)]),
        ):
            with self.assertRaises(ValueError):
                paired(a, b, repeats=1, draws=100)
        with self.assertRaisesRegex(ValueError, "expected 4"):
            paired(a, a, draws=100)
        with self.assertRaises(ValueError):
            paired(a, a, draws=1)


if __name__ == "__main__":
    unittest.main()
