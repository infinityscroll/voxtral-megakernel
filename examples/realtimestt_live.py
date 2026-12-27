"""Optional RealtimeSTT streaming lane. Run from a separate recorder environment."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from threading import Lock
import time

from RealtimeSTT.transcription_engines import StreamingTranscriptionSession, TranscriptionResult
from vox.live_worker import MAX_SAMPLES, Worker


class VoxtralExecutor:
    """Own a resident worker, not a shared stream. Use as realtime_transcription_executor."""

    supports_streaming = True

    def __init__(self, root, *, on_text=None, timeout=30):
        self._lock = Lock()
        self._active = None
        self.worker = Worker(root, on_text, timeout=timeout)

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Voxtral worker already in use")
        try:
            yield
        finally:
            self._lock.release()

    def create_streaming_session(self, language=None, use_prompt=True):
        if language not in (None, ""):
            raise ValueError("Voxtral does not accept a language hint")
        with self._exclusive():
            if self._active is not None:
                raise RuntimeError("close the previous Voxtral session first")
            self.worker.request(b"open")
            self._active = VoxtralSession(self)
            return self._active

    def close(self):
        with self._exclusive():
            self._active = None
            self.worker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class VoxtralSession(StreamingTranscriptionSession):
    def __init__(self, executor):
        self.executor = executor

    def _call(self, packet):
        with self.executor._exclusive():
            if self.executor._active is not self:
                raise RuntimeError("closed Voxtral session")
            return self.executor.worker.request(packet)

    def accept_audio(self, audio, sample_rate=None):
        try:
            view = memoryview(audio)
        except TypeError as exc:
            raise ValueError("expected mono float32 PCM") from exc
        if (sample_rate not in (None, 16000) or view.ndim != 1 or view.itemsize != 4
                or view.format not in ("f", "=f", "<f") or sys.byteorder != "little"):
            raise ValueError("expected mono float32 PCM at 16000 Hz on a little-endian host")
        if len(view) > MAX_SAMPLES:
            raise BufferError("split this chunk and decode between writes")
        return self._call(b"+" + view.tobytes())

    def decode(self):
        return self._call(b"decode")

    def _result(self, operation):
        fields = self._call(operation)
        return TranscriptionResult(text=fields.pop("text"), metadata=fields)

    def get_result(self):
        return self._result(b"result")

    def finish(self):
        return self._result(b"finish")

    def cancel(self):
        self._call(b"cancel")

    def reset(self):
        self._call(b"reset")

    def close(self):
        with self.executor._exclusive():
            if self.executor._active is self:
                self.executor._active = None
                worker = self.executor.worker
                if not worker.closed:
                    worker.request(b"close")


def replay(root, path, *, burst=False, require_commit=False, warmup=False):
    import soundfile as sf

    if sf.__version__ != "0.13.1":
        raise RuntimeError("use the RealtimeSTT host interpreter (SoundFile 0.13.1)")
    first_commit = origin = None
    fed = 0
    digest = sha256()

    def emit(**data):
        print(json.dumps(data, ensure_ascii=False), flush=True)

    def receive(event):
        nonlocal first_commit
        if origin is None:
            return  # never expose synthetic warmup text
        if (event["kind"] == "commit" and event["text"].strip() and not event["draining"]
                and fed < total and first_commit is None
                and (burst or event["received_ns"] < origin + total * 62500)):
            first_commit = fed
        emit(**event, fed=fed, elapsed_ms=(event["received_ns"] - origin) / 1e6)

    with sf.SoundFile(path) as source:
        total = len(source)
        if not total or source.channels != 1 or source.samplerate != 16000:
            raise ValueError("expected nonempty mono 16 kHz audio")
        with VoxtralExecutor(root, on_text=receive) as engine:
            session = engine.create_streaming_session()
            begin = time.monotonic_ns()
            if warmup:
                import numpy as np
                session.accept_audio(np.zeros(16000, dtype=np.float32), 16000)
                session.decode()
                session.finish()
                session.reset()
            emit(kind="ready", host_soundfile=sf.__version__, worker=engine.worker.info,
                 warmup_ms=(time.monotonic_ns()-begin)/1e6 if warmup else None,
                 clock="burst" if burst else "paced", input_samples=total)
            origin = time.monotonic_ns()
            try:
                while fed < total:
                    n = min(320, total - fed)
                    if not burst:
                        due = origin + (fed + n) * 62500
                        time.sleep(max(0, due - time.monotonic_ns()) / 1e9)
                    pcm = source.read(n, dtype="float32")
                    if len(pcm) != n or session.accept_audio(pcm, 16000) != n:
                        raise RuntimeError("incomplete PCM delivery")
                    digest.update(pcm.tobytes())
                    fed += n
                    session.decode()
                    if session.get_result().metadata["final"]:
                        break
                result = session.finish()
            finally:
                session.close()
    m = result.metadata
    complete = (m["final"] and m["stop_reason"] in ("audio-cap", "eos")
                and not m["unconsumed_samples"] and m["samples"] == fed == total)
    emit(kind="summary", text=result.text, **m, complete=complete,
         first_commit_at_fed_samples=first_commit, pcm_f32le_sha256=digest.hexdigest())
    if not complete:
        raise RuntimeError("early termination or unread input")
    if require_commit and first_commit is None:
        raise RuntimeError("no committed text before the last input chunk")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="prepared Voxtral checkout with scripts/dist-python.sh")
    parser.add_argument("--burst", action="store_true", help="feed without 20 ms pacing")
    parser.add_argument("--require-commit", action="store_true", help="fail unless a word arrives before EOF")
    parser.add_argument('--cold', action='store_true', help='omit silence warmup and session reset')
    args = parser.parse_args()
    replay(args.root, args.file, burst=args.burst, require_commit=args.require_commit, warmup=not args.cold)
