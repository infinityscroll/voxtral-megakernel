"""No model or GPU. Validate the independent chunk clock, bytes and lifecycle."""

from array import array
import unittest
from vox.live import Layout, Session, Words, WORD, HOP, STREAM_PAD


class Backend:
    def __init__(self, tokens=()):
        self.tokens = tokens
        self.windows = []
        self.closes = 0

    def step(self, window, i):
        self.windows.append((i, window[:]))
        return self.tokens[i] if i < len(self.tokens) else STREAM_PAD

    def piece(self, t):
        return {
            1001: b" We",
            1002: b" met",
            1003: b" again, now",
            1004: b" \xe6",
            1005: b"\x97\xa5",
            1006: b"ly",
        }[t]

    def reset(self):
        self.windows = []

    def close(self):
        self.closes += 1


def zeros(n):
    return array("f", [0]) * n


class Live(unittest.TestCase):
    def test_cancellation_during_a_step_never_enters_the_workspace_twice(self):
        from threading import Event, Thread

        entered, resume = Event(), Event()
        model = Backend()

        def paused(window, i):
            entered.set()
            if not resume.wait(5):
                raise TimeoutError("missing release")
            return 1001

        model.step = paused
        with Session(model) as s:
            s.accept_audio(zeros(10000))
            result = []
            t = Thread(target=lambda: result.append(s.finish()))
            t.start()
            try:
                self.assertTrue(entered.wait(3))
                s.cancel()
                with self.assertRaisesRegex(RuntimeError, "already in use"):
                    s.reset()
            finally:
                resume.set()
                t.join(5)
            self.assertFalse(t.is_alive())
            self.assertEqual(result[0].stop_reason, "cancelled")
            self.assertEqual(result[0].text, "")
            self.assertEqual(result[0], s.finish())
            s.reset()
            self.assertEqual(s.finish().stop_reason, "empty")

    def test_every_delay_exact_overlaps_and_no_future_reads(self):
        for delay in (480, 400, 320, 240):
            a = Backend()
            with Session(a, delay_ms=delay) as stream:
                k = delay // 80
                self.assertEqual(stream.layout.prefix, 33 + k)
                first = (k + 1) * 1280 + 40
                x = array("f", range(50943))
                pos = 0
                for n in (10, first - 11, 1, 17, 1278, 145, 14137, 1, 9000, 19001):
                    z = x[pos : pos + n]
                    pos += len(z)
                    stream.accept_audio(z)
                    stream.decode()
                    for j, window in a.windows:
                        start = 0 if not j else (k + j) * 1280 - 200
                        size = first if not j else 1680
                        self.assertLessEqual(start + size, pos)
                        self.assertEqual(window, x[start : start + size])
                stream.accept_audio(x[pos:])
                stream.decode()
                self.assertEqual(len(a.windows), 1 + max(0, (len(x) - 200) // 1280 - k - 1))
                r = stream.finish()
                self.assertEqual(r.decisions, 50)
                self.assertEqual(stream.finish(), r)
                self.assertEqual(r.samples, len(x))
                self.assertEqual(r.unconsumed_samples, 0)
                padded = x + zeros(30000)
                for j, window in a.windows:
                    start = 0 if not j else (k + j) * 1280 - 200
                    self.assertEqual(window, padded[start : start + len(window)])
                self.assertEqual(stream.ids, [32] * 50)
                with self.assertRaises(RuntimeError):
                    stream.accept_audio(x[:1])
            self.assertEqual(a.closes, 1)

    def test_partial_utf8_and_natural_eos(self):
        updates = []
        ticks = []
        b = Backend([1001, WORD, 1004, 32, 1005, 1006, 1003, 2, 1001])
        s = Session(b, on_text=updates.append, on_tick=ticks.append)
        s.accept_audio(zeros(9000))
        s.decode()
        self.assertEqual(s.get_result().partial, " We")
        self.assertFalse(s.get_result().committed)
        s.accept_audio(zeros(19000))
        s.decode()
        r = s.finish()
        self.assertEqual(r.stop_reason, "eos")
        self.assertEqual((r.decisions, r.text), (8, "We 日ly again, now"))
        self.assertGreater(r.unconsumed_samples, 0)
        self.assertEqual(len(ticks), 8)
        self.assertEqual([u.kind for u in updates].count("final"), 1)
        self.assertNotIn("\ufffd", "".join(u.text for u in updates))
        self.assertEqual("".join(u.text for u in updates if u.kind == "commit").strip(), r.text)
        self.assertEqual(updates[1].index, 1)
        self.assertEqual(updates[-1].text, r.text)
        self.assertFalse(updates[-1].draining)
        s.reset()
        self.assertFalse(s.ids)
        self.assertFalse(s.get_result().final)
        self.assertEqual(s.finish().stop_reason, "empty")

    def test_backpressure_and_atomic_rejection(self):
        b = Backend()
        s = Session(b, capacity=9000)
        s.accept_audio(zeros(9000))
        with self.assertRaises(BufferError):
            s.accept_audio(zeros(1))
        self.assertEqual(s.received, 9000)
        s.decode()
        self.assertEqual(s.available, 8760)
        s.accept_audio(zeros(1))
        self.assertEqual(s.received, 9001)
        for a in [array("d", [0]), array("f", [float("nan")]), array("f", [float("-inf")]), [0]]:
            with self.assertRaises(ValueError):
                s.accept_audio(a)
        with self.assertRaises(ValueError):
            s.accept_audio(zeros(8), 8000)
        self.assertEqual(s.received, 9001)
        s.cancel()
        self.assertEqual(s.finish().stop_reason, "cancelled")
        s.reset()
        s.close()
        s.close()
        self.assertEqual(b.closes, 1)
        with self.assertRaises(RuntimeError):
            s.reset()
        with self.assertRaises(ValueError):
            Layout(455)

    def test_short_empty_noise_two_sessions_and_position_guard(self):
        b = Backend([1002])
        s = Session(b, max_position=50)
        t = Session(Backend([1001]))
        s.accept_audio(array("f", [0.1, -0.3, 0.9]))
        t.accept_audio(zeros(1))
        s.decode()
        t.decode()
        with self.assertRaises(OverflowError):
            s.accept_audio(zeros(1280))
        self.assertEqual(s.finish().text, "met")
        self.assertEqual(t.finish().text, "We")
        self.assertEqual(s.ids[0], 1002)
        self.assertEqual(s.received, 3)
        self.assertEqual(len(s.ids), 11)
        self.assertEqual(b.windows[0][1][3:], zeros(8997))

    def test_client_backpressure_and_control_tokens(self):
        now = [1]
        ticks = []

        def sink(update):
            if update.kind == "partial":
                with self.assertRaisesRegex(RuntimeError, "already in use"):
                    s.decode()
                now[0] += 120_000_000

        s = Session(Backend([1001, 32, 33, 2]), on_tick=ticks.append, on_text=sink, clock=lambda: now[0])
        s.accept_audio(zeros(18000))
        s.decode()
        self.assertEqual(ticks[0]["delivered_ns"] - ticks[0]["id_ns"], 120_000_000)
        self.assertEqual([t["position"] for t in ticks], [38, 39, 40, 41])
        self.assertEqual(s.ids, [1001, 32, 33, 2])

    def test_rollover_clock_without_30s_reset(self):
        class Clock(Backend):
            def step(self, window, i):
                self.windows.append((i, len(window)))
                return 32

        b = Clock()
        s = Session(b)
        for _ in range(820):
            s.accept_audio(zeros(12800))
            s.decode()
        self.assertEqual(s.finish().decisions, 8210)
        self.assertEqual(b.windows[8192], (8192, 1680))
        self.assertEqual(b.windows.count((0, 9000)), 1)
        self.assertLessEqual(s.high_water, s.capacity)

    def test_delivery_failure_requires_reset(self):
        def fail(_):
            raise IndexError("client failed")

        s = Session(Backend([1001]), on_text=fail)
        s.accept_audio(zeros(9000))
        with self.assertRaises(IndexError):
            s.decode()
        with self.assertRaisesRegex(RuntimeError, "failed"):
            s.finish()
        s.reset()
        self.assertFalse(s.get_result().final)


if __name__ == "__main__":
    unittest.main()
