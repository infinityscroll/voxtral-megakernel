"""Synthetic CPU streams only; no ASR, input files or wall-clock measurements."""

from array import array
from dataclasses import asdict, replace
import random
import unittest

from bench.metrics import normalize
from bench.word_score import _deliveries, _hypothesis
from experiments.live_next.boundaries import Boundaries
from vox.live import EOS, HOP, STREAM_PAD, WORD, Session, Update, Words


def event(kind, text, index=0):
    return Update(kind, text, index, (index + 1) * HOP, (index + 1) * 80_000_000, False)


def commits(events):
    return [(e.index, e.text) for e in events if e.kind == "commit"]


def visible(events):
    head = "".join(text for _, text in commits(events))
    return head + (events[-1].text if events and events[-1].kind == "partial" else "")


class Synthetic:
    def __init__(self, pieces):
        self.pieces = pieces
        self.windows = []

    def step(self, window, i):
        self.windows.append((i, window))
        p = self.pieces[i]
        return p if isinstance(p, int) else i + 1000

    def piece(self, token):
        return self.pieces[token - 1000]

    def reset(self):
        self.windows.clear()

    def close(self):
        pass


class BoundaryTests(unittest.TestCase):
    def stream(self, pieces):
        words, raw, out, promoted = Words(), [], [], []
        sink = Boundaries(out.append)

        def send(e):
            raw.append(e)
            before = len(out)
            sink(e)
            for delta in out[before:]:
                self.assertEqual(delta, replace(e, kind=delta.kind, text=delta.text))
                if delta.kind == "partial":
                    self.assertEqual(e.kind, "partial")
                if e.kind == "partial" and delta.kind == "commit":
                    head = "".join(t for _, t in commits(out))
                    promoted.append(normalize(head).split())
            # Same visible characters after *every* callback, even inside a piece.
            self.assertEqual(visible(out), visible(raw))

        for i, piece in enumerate(pieces):
            token = piece if isinstance(piece, int) else 1000
            for k, t in words.push(token, lambda _: piece):
                send(event(k, t, i))
        for k, t in words.finish():
            send(event(k, t, len(pieces)))
        final = words.snapshot()[0]
        send(event("final", final, len(pieces)))
        self.assertEqual(out[-1], raw[-1])
        self.assertEqual(visible(out).strip(), final)
        for prefix in promoted:
            self.assertEqual(prefix, normalize(final).split()[: len(prefix)])

        def check(events):
            rows = [dict(asdict(e), received_ns=e.id_ns) for e in events]
            deltas, _, stats = _deliveries(rows, 0, final, rows[-1]["audio_samples"])
            self.assertTrue(stats["complete"])
            self.assertEqual((stats["revisions"], stats["early_receipts"]), (0, 0))
            tokens, receipts = _hypothesis(deltas, final)
            self.assertEqual(tokens, normalize(final).split())
            return [events[i].index for i in receipts]

        old, new = check(raw), check(out)
        self.assertTrue(all(a <= b for a, b in zip(new, old)))
        return raw, out

    def test_pause_does_not_certify_anything(self):
        pads = [STREAM_PAD] * 40
        raw, out = self.stream([b" Hel", b"lo!"] + pads + [WORD, WORD, b" World", *pads, b"ly"])
        self.assertEqual(commits(raw), [(42, " Hello!"), (86, " Worldly")])
        self.assertEqual(commits(out), [(1, " Hello!"), (86, " Worldly")])
        self.assertEqual(out[0], raw[0])

    def test_two_promotions_then_residual_and_whitespace(self):
        _, out = self.stream([b" hi", b",yo", b"u?un", b"til now.  ", WORD, b" \t"])
        self.assertEqual(commits(out)[:3], [(1, " hi,"), (2, "you?"), (3, "until now. ")])
        self.assertEqual([e.text for e in out if e.kind == "partial"], [" hi", "yo", "un"])
        self.assertEqual(visible(out), " hi,you?until now.   \t")

    def test_ambiguous_tails_never_trigger(self):
        for prefix, suffix in [("can'", "t"), ("can’", "t"), ("you＇", "re"), ("3.", "14"),
                               ("３,", "14"), ("①.", "2"), (".", "5"), ("e", "\u0301"),
                               ("ﬃ", "x"), ("A！", "B"), ("AB", "C")]:
            with self.subTest(prefix=prefix):
                raw, out = self.stream([prefix.encode(), STREAM_PAD, suffix.encode(), WORD])
                self.assertEqual(out, raw)
                self.assertEqual(commits(out), [(3, prefix + suffix)])

    def test_every_byte_split_and_marker_inside_utf8(self):
        text = "  don’t!ﬃx,e\u0301?日３.１４!  "
        data = text.encode()
        for i in range(len(data) + 1):
            self.stream([data[:i], STREAM_PAD, data[i:]])
        _, out = self.stream([b"go!\xe6", WORD, STREAM_PAD, b"\x97", WORD, b"\xa5?"])
        self.assertEqual(commits(out), [(0, "go!"), (5, "日?")])

    def test_mixed_synthetic_streams(self):
        rng = random.Random(302)
        chunks = [
            "é", "\u0301", "A", "a", "1", ".", ",", "?", ":", ";", "!", "\t", " ", "日", "ﬃ",
            "’", "'", "un!done", "?  ", "3.", "１２３", "!x!", "Ⅻ", "🙌",
        ]
        alphabet = [chunk.encode() for chunk in chunks] + [WORD, STREAM_PAD]
        for _ in range(200):
            self.stream(rng.choices(alphabet, k=rng.randrange(1, 30)))

    def test_duplicate_partial_reset_and_invalid_events(self):
        out = []
        sink = Boundaries(out.append)
        p = event("partial", "ok!xy")
        sink(p)
        sink(p)
        self.assertEqual(len(out), 2)
        for kind, text in [("partial", "ok!z"), ("commit", "ok!"), ("bad", "ok!xy"),
                           ("final", ""), ("commit", "")]:
            with self.assertRaises(ValueError):
                sink(event(kind, text))
        sink.reset()
        sink(event("commit", "abc"))
        with self.assertRaises(ValueError):
            sink(event("final", "xyz"))
        sink(event("final", "abc"))
        with self.assertRaises(ValueError):
            sink(p)

    def test_session_cancellation_then_reset(self):
        for piece in (b"ok!rest", b"ok!", b"unfinished", STREAM_PAD):
            out = []
            sink = Boundaries(out.append, cancelled=lambda: session.stop_reason == "cancelled")
            with Session(Synthetic([piece]), on_text=sink) as session:
                session.accept_audio(array("f", [0]) * session.layout.first)
                session.decode()
                prior = commits(out)
                session.cancel()
                self.assertEqual(session.finish().text, "")
                self.assertEqual(prior, commits(out))
                self.assertEqual(visible(out), "ok!" if piece in (b"ok!rest", b"ok!") else "")
                self.assertFalse(any(e.kind == "final" for e in out))
                session.reset()
                sink.reset()
                session.finish()
                session.finish()
                self.assertEqual(out[-1], Update("final", "", -1, 0, 0, True))

    def test_session_identical_windows_decisions_and_drain(self):
        def run(adapt):
            backend = Synthetic([WORD, b"Now", b".", STREAM_PAD, WORD, b" next", EOS])
            out = []
            with Session(backend, on_text=Boundaries(out.append) if adapt else out.append) as s:
                s.accept_audio(array("f", range(s.layout.bounds(3)[1])))
                s.decode()
                result = s.finish()
                return (result, s.ids, s.layout, backend.windows), out

        base, raw = run(False)
        candidate, out = run(True)
        self.assertEqual(candidate, base)
        self.assertEqual(commits(raw), [(4, "Now."), (6, " next")])
        self.assertEqual(commits(out), [(2, "Now."), (6, " next")])
        self.assertFalse(out[1].draining)
        self.assertTrue(out[-1].draining)
