"""Experimental replay clock. Only packet phase differs between its two arms."""

from contextlib import contextmanager
from hashlib import sha256
import math
import multiprocessing as mp
import queue
import time

from vox.live import Layout, RATE

_NS_PER_SAMPLE = 1_000_000_000 // RATE


def _first(delay_ms, aligned, size):
    layout = Layout(delay_ms)
    if type(aligned) is not bool:
        raise ValueError("aligned must be a boolean")
    phase = layout.bounds(1)[1] % size if aligned else 0
    return phase or size


def _ends(samples, first, size):
    yield from range(first, samples, size)
    if samples:
        yield samples


def ends(samples, *, delay_ms=480, aligned=True):
    """Exclusive packet ends for the 320-sample experiment, including a short EOF."""
    if type(samples) is not int or samples < 0:
        raise ValueError("expected nonnegative sample count")
    return _ends(samples, _first(delay_ms, aligned, 320), 320)


def _sender(path, packets, size, first, stop, start):
    try:
        import soundfile as sf

        with sf.SoundFile(path) as f:
            if f.samplerate != RATE or f.channels != 1 or not f.frames:
                raise ValueError("expected nonempty mono 16 kHz recording")
            origin = start if start is not None else time.monotonic_ns() + 100_000_000
            packets.put(("start", origin, f.frames))
            digest = sha256()
            offset = sent = dropped = 0
            for end in _ends(f.frames, first, size):
                due = origin + end * _NS_PER_SAMPLE
                # Absolute deadlines: recheck early wakes and never rebase late ones.
                while (left := due - time.monotonic_ns()) > 0:
                    if stop.wait(left / 1e9):
                        return
                if stop.is_set():
                    return
                count = end - offset
                data = f.read(count, dtype="float32")
                if data.size != count:
                    raise IOError("short read")
                if not all(map(math.isfinite, memoryview(data))):
                    raise ValueError("nonfinite audio")
                digest.update(data.tobytes())
                try:
                    packets.put_nowait(("pcm", offset, due, time.monotonic_ns(), data))
                    sent += count
                except queue.Full:
                    dropped += count
                offset = end
            packets.put(("end", offset, sent, dropped, digest.hexdigest()))
    except BaseException as exc:
        packets.put(("error", repr(exc)))


@contextmanager
def source(path, *, packet_size=320, depth=256, start_ns=None, delay_ms=480, aligned=True):
    """Spawn a producer independent of consumer progress, with bounded PCM buffering."""
    if (type(packet_size) is not int or not 1 <= packet_size <= RATE
            or type(depth) is not int or not 1 <= depth <= 256):
        raise ValueError("invalid sender capacity")
    if start_ns is not None and type(start_ns) is not int:
        raise ValueError("expected integer monotonic start_ns")
    first = _first(delay_ms, aligned, packet_size)
    ctx = mp.get_context("spawn")
    q = ctx.Queue(depth)
    stop = ctx.Event()
    p = ctx.Process(target=_sender, args=(str(path), q, packet_size, first, stop, start_ns))
    p.start()

    def receive():
        while True:
            try:
                msg = q.get(timeout=30)
            except queue.Empty as exc:
                raise TimeoutError(f"sender lost (exit {p.exitcode})") from exc
            if msg[0] == "error":
                raise RuntimeError(msg[1])
            yield msg
            if msg[0] == "end":
                return

    try:
        yield receive()
    finally:
        stop.set()
        p.join(2)
        if p.is_alive():
            p.terminate()
            p.join()
        q.close()
        q.join_thread()
