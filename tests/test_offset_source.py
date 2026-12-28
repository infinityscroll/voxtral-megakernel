"""CPU-only packet timing contracts; no model or external audio."""

from array import array
from hashlib import sha256
from importlib.util import find_spec
import multiprocessing as mp
from pathlib import Path
import queue
import struct
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
import wave

from experiments.live_next.source import _sender, ends, source
from vox.live import DELAYS, Layout


class PacketPlan(unittest.TestCase):
    def test_every_residue_and_short_eof(self):
        for delay in DELAYS:
            for aligned in (True, False):
                first = 200 if aligned else 320
                for n in range(1281):
                    offsets = list(ends(n, delay_ms=delay, aligned=aligned))
                    self.assertEqual(offsets, list(range(first, n, 320)) + ([n] if n else []))

    def test_quantization_only(self):
        for delay in DELAYS:
            layout = Layout(delay)
            for aligned in (True, False):
                offsets = iter(ends(160000, delay_ms=delay, aligned=aligned))
                for i in range(100):
                    required = layout.bounds(i)[1]
                    release = next(x for x in offsets if x >= required)
                    self.assertEqual(release - required, (160 if aligned else 280) if i == 0
                                     else (0 if aligned else 120))

    def test_reject_invalid_before_spawn(self):
        for kw in (dict(depth=257), dict(depth=0), dict(depth=True), dict(packet_size=0),
                   dict(packet_size=16001), dict(delay_ms=160), dict(aligned=1), dict(start_ns=1.5)):
            with self.assertRaises(ValueError), source('unused', **kw):
                self.fail('invalid configuration accepted')
        for n in (-1, True, 0.5):
            with self.assertRaises(ValueError):
                list(ends(n))

    def test_timeout_and_forced_cleanup(self):
        with patch('experiments.live_next.source.mp.get_context') as context:
            ctx = context.return_value
            q, proc = ctx.Queue.return_value, ctx.Process.return_value
            q.get.side_effect = queue.Empty
            proc.is_alive.return_value = True
            with self.assertRaisesRegex(TimeoutError, 'sender lost'), source('unused') as stream:
                next(stream)
            context.assert_called_once_with('spawn')
            ctx.Queue.assert_called_once_with(256)
            q.get.assert_called_once_with(timeout=30)
            ctx.Event.return_value.set.assert_called_once_with()
            proc.terminate.assert_called_once_with()
            proc.join.assert_called_with()
            q.close.assert_called_once_with()
            q.join_thread.assert_called_once_with()


@unittest.skipUnless(find_spec('soundfile') and find_spec('numpy'), 'replay needs soundfile and numpy')
class Replay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'synth.wav'
        samples = [-32768, 32767, 0, -1, 1] * 201
        self.raw = array('f', (s / 32768 for s in samples)).tobytes()
        with wave.open(str(self.path), 'wb') as f:
            f.setparams((1, 2, 16000, 0, 'NONE', ''))
            f.writeframes(struct.pack(f'<{len(samples)}h', *samples))

    def test_spawn_wire_format_and_deadlines(self):
        for delay in DELAYS:
            for aligned in (True, False):
                with source(self.path, delay_ms=delay, aligned=aligned) as stream:
                    start, *chunks, end = list(stream)
                origin = start[1]
                self.assertEqual(start, ('start', origin, 1005))
                self.assertEqual(end, ('end', 1005, 1005, 0, sha256(self.raw).hexdigest()))
                expected = list(ends(1005, delay_ms=delay, aligned=aligned))
                self.assertEqual(len(chunks), len(expected))
                offset = 0
                for (kind, begin, due, sent, data), boundary in zip(chunks, expected):
                    self.assertEqual((kind, begin, due), ('pcm', offset, origin + boundary * 62500))
                    self.assertGreaterEqual(sent, due)
                    self.assertEqual(data.dtype.name, 'float32')
                    self.assertEqual(data.shape, (boundary - offset,))
                    self.assertEqual(data.tobytes(), self.raw[4 * offset:4 * boundary])
                    offset = boundary

    def test_early_wake_late_wake_and_drop(self):
        import soundfile as sf

        now = 0
        waits, reads = [], []
        original = sf.SoundFile.read

        def read(f, count, **kwargs):
            reads.append((now, count))
            return original(f, count, **kwargs)

        def wait(seconds):
            nonlocal now
            waits.append(round(seconds * 1e9))
            # Early once, then late enough to miss a whole following packet.
            now += waits[-1] + {1: -500, 2: 21_000_000}.get(len(waits), 0)
            return False

        packets = Mock()
        packets.put_nowait.side_effect = [None, queue.Full, None, None]
        stop = Mock()
        stop.wait.side_effect = wait
        stop.is_set.return_value = False
        with patch.object(sf.SoundFile, 'read', read), patch('experiments.live_next.source.time') as clock:
            clock.monotonic_ns.side_effect = lambda: now
            _sender(self.path, packets, 320, 200, stop, 0)
        self.assertEqual(waits, [12_500_000, 500, 19_000_000, 10_312_500])
        self.assertEqual(reads, [(33_500_000, 200), (33_500_000, 320),
                                 (52_500_000, 320), (62_812_500, 165)])
        messages = [c.args[0] for c in packets.put_nowait.call_args_list]
        self.assertEqual([m[1] for m in messages], [0, 200, 520, 840])
        self.assertEqual([m[2] for m in messages], [n * 62500 for n in ends(1005)])
        packets.put.assert_called_with(('end', 1005, 685, 320, sha256(self.raw).hexdigest()))

    def test_nonfinite_at_packet_boundary(self):
        import soundfile as sf

        for bad in (float('nan'), float('inf'), float('-inf')):
            sf.write(self.path, [0.] * 200 + [bad], 16000, subtype='FLOAT')
            with source(self.path, start_ns=0) as stream:
                self.assertEqual(next(stream), ('start', 0, 201))
                self.assertEqual(len(next(stream)[4]), 200)
                with self.assertRaisesRegex(RuntimeError, 'nonfinite'):
                    next(stream)

    def test_early_close_reaps_sleeping_sender(self):
        before = set(mp.active_children())
        origin = time.monotonic_ns() + 60_000_000_000
        with source(self.path, depth=1, start_ns=origin) as stream:
            self.assertEqual(next(stream), ('start', origin, 1005))
            self.assertTrue(set(mp.active_children()) - before)
        self.assertFalse(set(mp.active_children()) - before)
