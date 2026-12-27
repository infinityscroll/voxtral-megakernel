"""Post-study diagnostics only. The primary client and alignment rule are frozen."""

from itertools import product
import unittest

from bench.word_clock import alternatives, decompose, preview_holds, split
from tests.test_live_speakers import fake_log


def paths(ref, hyp, i=0, j=0):
    if i == len(ref) and j == len(hyp):
        yield 0, 0, ()
    if i < len(ref) and j < len(hyp):
        hit = ref[i] == hyp[j]
        for cost, neg, pairs in paths(ref, hyp, i + 1, j + 1):
            yield cost + (not hit), neg - hit, (j if hit else None, *pairs)
    if i < len(ref):
        for cost, neg, pairs in paths(ref, hyp, i + 1, j):
            yield cost + 1, neg, (None, *pairs)
    if j < len(hyp):
        for cost, neg, pairs in paths(ref, hyp, i, j + 1):
            yield cost + 1, neg, pairs


class WordClock(unittest.TestCase):
    def test_tied_paths_independent_enumeration(self):
        corpus = [s for n in range(4) for s in product("ab", repeat=n)]
        for ref, hyp in product(corpus, repeat=2):
            scores = list(paths(ref, hyp))
            best = min(item[:2] for item in scores)
            winners = [p for c, n, p in scores if (c, n) == best]
            expected = [set(t) for t in zip(*winners)]
            self.assertEqual(alternatives(ref, hyp), expected, (ref, hyp))

    def test_long_gap_with_ambiguous_word_is_not_pruned(self):
        data = fake_log(n=48_000)
        ref = [dict(word="test", end_sample=n) for n in (100, 2000)]
        score = decompose(data, ref)
        self.assertEqual(score["aligned_words"], 1)
        self.assertEqual(score["missing_words"], 1)
        self.assertEqual(score["ambiguous_matches"], 1)
        self.assertEqual(score["ten_slowest"][0]["word_index"], 0)
        row = score["ten_slowest"][0]
        self.assertAlmostEqual(
            row["after_required_pcm_ms"],
            row["wait_to_begin_ms"] + row["begin_to_id_ms"] + row["id_to_commit_ms"],
        )
        self.assertAlmostEqual(
            row["latency_ms"], row["before_required_pcm_ms"] + row["after_required_pcm_ms"]
        )

    def test_negative_time_retained_but_early_receipt_rejected(self):
        scored = decompose(fake_log(), [dict(word="test", end_sample=11000)])
        self.assertEqual(scored["negative"], 1)
        self.assertIsNone(scored["after_required_ms_for_slow"])
        with self.assertRaisesRegex(ValueError, "early"):
            split(dict(received_ns=120, audio_samples=2, kind="commit"), 10, 2)

    def test_preview_is_not_a_commit(self):
        def event(kind, text, i):
            return dict(kind=kind, text=text, index=i, received_ns=5 + i * 80_000_000)

        data = dict(
            ids=[1, 2, 32, 32, 33],
            events=[
                event("partial", " test", 0),
                event("partial", " test.", 1),
                event("commit", " test.", 4),
            ],
        )
        self.assertEqual(
            preview_holds(data)[2],
            dict(
                last_identical_partial_index=1,
                preview_to_commit_ms=240,
                intervening_pad_ids=2,
                only_pad_between=True,
                ended_by_word_marker=True,
            ),
        )
        data["ids"][2] = 4
        self.assertFalse(preview_holds(data)[2]["only_pad_between"])
        data["events"][2]["text"] += "x"
        self.assertEqual(preview_holds(data), {})

    def test_reject_changed_cursor_or_score(self):
        ref = [dict(word="test", end_sample=500)]
        data = fake_log()
        data["score"] = {"pairs": []}
        with self.assertRaisesRegex(ValueError, "alignment differs"):
            decompose(data, ref)
        data = fake_log()
        data["events"][1]["audio_samples"] -= 1
        with self.assertRaisesRegex(ValueError, "unbound client"):
            decompose(data, ref)
