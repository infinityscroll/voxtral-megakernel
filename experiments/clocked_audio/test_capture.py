"""CPU contracts for the opt-in pull adapter. No model or timing benchmark."""

from array import array
from hashlib import sha256
import os
from pathlib import Path
import unittest

from vox.live import EOS, STREAM_PAD, WORD, Session

if __package__:
    from .capture import capture
else:  # absolute script with the pinned Voxtral export on PYTHONPATH
    from capture import capture


class Backend:
    def __init__(self, *, eos=False):
        self.windows = []
        self.eos = eos

    def step(self, window, i):
        self.windows.append(sha256(window).digest())
        return EOS if self.eos else (100, WORD, STREAM_PAD)[i % 3]

    def piece(self, token):
        return b"x"

    def close(self):
        pass


class Reader:
    """Clock-free source; optionally return only a fraction of each request."""

    def __init__(self, data, limit=320):
        self.data, self.limit = data, limit
        self.offset, self.calls, self.ended = 0, [], False

    def __call__(self, n):
        if self.ended:
            raise AssertionError("read after EOF")
        start = self.offset
        self.calls.append((start, n))
        part = self.data[start : start + min(n, self.limit)]
        self.offset += len(part)
        self.ended = self.offset == len(self.data)
        return start, part, self.ended


def decode(read, *, aligned):
    backend, events = Backend(), []
    with Session(backend, on_text=events.append, clock=lambda: 0) as s:
        if aligned:
            result = capture(s, read, sample_rate=16000)
        else:
            while True:
                _, part, eof = read(320)
                s.accept_audio(part, 16000)
                s.decode()
                if eof:
                    break
            result = s.finish()
        return result, backend.windows, s.ids, events


class TestCapture(unittest.TestCase):
    def test_request_boundaries_and_short_reads(self):
        for size in (0, 1, 199, 200, 201, 520, 9000, 9159, 9160, 10440, 10441, 22201):
            data = array("f", (i / 32768 for i in range(size)))
            reference = decode(Reader(data), aligned=False)
            for limit in (37, 320):
                with self.subTest(size=size, limit=limit):
                    source = Reader(data, limit)
                    self.assertEqual(decode(source, aligned=True), reference)
                    self.assertEqual(source.offset, size)
                    for start, request in source.calls:
                        self.assertTrue(0 < request <= 320)
                        self.assertEqual((start + request) % 320, 200)

    def test_explicit_empty_tail(self):
        calls = iter([(0, array("f", [1.0]), False), (1, array("f"), True)])
        result, *_ = decode(lambda n: next(calls), aligned=True)
        self.assertEqual((result.samples, result.unconsumed_samples), (1, 0))

    def test_reject_malformed_and_missing_data(self):
        one = array("f", [0])
        for block in (
            (1, one, True),
            (False, one, True),
            (0, one, 1),
            (0, array("f"), False),
            (0, one * 201, True),
            (0, array("d", [1]), True),
            (0, array("f", [float("nan")]), True),
        ):
            with self.subTest(block=block), self.assertRaises(ValueError):
                decode(lambda n: block, aligned=True)
        for offset in (199, 201):
            calls = iter([(0, one * 200, False), (offset, one, True)])
            with self.assertRaisesRegex(ValueError, "samples"):
                decode(lambda n: next(calls), aligned=True)
        with Session(Backend()) as s:
            for rate in (8000, 16000.0, None):
                with self.assertRaises(ValueError):
                    capture(s, self.fail, sample_rate=rate)
        with Session(Backend(), delay_ms=400) as s, self.assertRaises(ValueError):
            capture(s, self.fail, sample_rate=16000)

    def test_short_fragment_is_handed_off_before_next_read(self):
        with Session(Backend()) as s:

            def read(n):
                if n == 200:
                    return 0, array("f", [1]) * 17, False
                self.assertEqual((s.received, n), (17, 183))
                raise BufferError("source overrun")

            with self.assertRaisesRegex(BufferError, "source overrun"):
                capture(s, read, sample_rate=16000)
            self.assertFalse(s.get_result().final)

    def test_no_pull_past_backpressure_cancel_or_early_eos(self):
        data = array("f", [0]) * 12000
        source = Reader(data)
        with Session(Backend(), capacity=9000) as s:
            with self.assertRaises(BufferError):
                capture(s, source, sample_rate=16000)
            self.assertEqual((source.offset, s.received), (8840, 8840))
            with self.assertRaises(RuntimeError):
                capture(s, self.fail, sample_rate=16000)
        for eos in (True, False):
            source = Reader(data)
            with Session(Backend(eos=eos), on_tick=None if eos else lambda _: s.cancel()) as s:
                with self.assertRaisesRegex(RuntimeError, "eos" if eos else "cancelled"):
                    capture(s, source, sample_rate=16000)
                self.assertEqual(source.offset, 9160)
        with Session(Backend(eos=True)) as s, self.assertRaisesRegex(RuntimeError, "incomplete"):
            capture(s, Reader(data[:9160]), sample_rate=16000)  # EOS at 9000 leaves 160 unread

    @unittest.skipUnless(os.environ.get("VOX_DATA"), "optional verified public debug FLAC")
    def test_public_debug(self):
        import soundfile as sf

        path = Path(os.environ["VOX_DATA"]) / "audio/1673-143396-0006.flac"
        self.assertEqual(
            sha256(path.read_bytes()).hexdigest(),
            "c505126094ba9bfc874b2a34994cf7426ff926e33681046a0eeaa27567dfad72",
        )

        def run(aligned):
            with sf.SoundFile(path) as f:
                self.assertEqual((f.samplerate, f.channels), (16000, 1))

                def read(n):
                    start = f.tell()
                    part = f.read(n, dtype="float32")
                    return start, part, f.tell() == f.frames

                return decode(read, aligned=aligned)

        reference = run(False)
        self.assertEqual((reference[0].samples, len(reference[1])), (254720, 209))
        self.assertEqual(run(True), reference)


if __name__ == "__main__":
    unittest.main()
