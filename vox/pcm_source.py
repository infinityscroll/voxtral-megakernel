"""One independent monotonic PCM producer shared by the local client and WebSocket control."""

from contextlib import contextmanager
from hashlib import sha256
import multiprocessing as mp
import queue
import time

from .live import RATE


def _sender(path, packets, packet_size, stop, start):
    """Read *only* released PCM. Never wait for consumer acknowledgements."""
    import soundfile as sf

    try:
        with sf.SoundFile(path) as f:
            if f.samplerate != RATE or f.channels != 1 or not f.frames:
                raise ValueError("expected nonempty mono 16 kHz recording")
            origin = start if start is not None else time.monotonic_ns() + 100_000_000
            packets.put(("start", origin, f.frames))
            dropped = sent = offset = 0
            h = sha256()
            while offset < len(f):
                if stop.is_set():
                    return
                count = min(packet_size, len(f) - offset)
                due = origin + (offset + count) * 62500
                left = due - time.monotonic_ns()
                if left > 0:
                    time.sleep(left / 1e9)
                data = f.read(count, dtype="float32")
                if data.size != count:
                    raise IOError("short read")
                h.update(data.tobytes())
                try:
                    packets.put_nowait(("pcm", offset, due, time.monotonic_ns(), data))
                    sent += count
                except queue.Full:
                    dropped += count
                offset += count
            packets.put(("end", offset, sent, dropped, h.hexdigest()))
    except BaseException as exc:
        packets.put(("error", repr(exc)))


@contextmanager
def source(path, *, packet_size=320, depth=256, start_ns=None):
    if type(packet_size) is not int or not 1 <= packet_size <= 16000 or not 1 <= depth <= 4096:
        raise ValueError("invalid sender capacity")
    ctx = mp.get_context("spawn")
    q = ctx.Queue(depth)
    stop = ctx.Event()
    p = ctx.Process(target=_sender, args=(str(path), q, packet_size, stop, start_ns))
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
