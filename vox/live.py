"""Bounded, synchronous 16 kHz live session. No model or torch import at discovery."""

from __future__ import annotations

from array import array
import codecs
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import math
from threading import Event, Lock
import time

from .contract import EOS, REAL, STREAM_PAD, prompt

RATE = 16000
HOP = 1280
WORD = 33
DELAYS = (480, 400, 320, 240)


@dataclass(frozen=True)
class Layout:
    delay_ms: int = 480

    def __post_init__(self):
        if type(self.delay_ms) is not int or self.delay_ms not in DELAYS:
            raise ValueError("delay_ms must be 480, 400, 320 or 240")

    @property
    def delay(self):
        return self.delay_ms // 80

    @property
    def prefix(self):
        return len(prompt(self.delay))

    @property
    def first(self):
        # HF prefill: center=True, 32 left ticks added by the processor itself.
        return (self.delay + 1) * HOP + 40

    def bounds(self, i):
        # Half of a 400-sample analysis window on each side of 8 mel hops.
        if i == 0:
            return 0, self.first
        start = (self.delay + i) * HOP - 200
        return start, start + HOP + 400

    def padded(self, n):
        # Mistral Common streaming padding, applied only after the caller signals EOF.
        return ((n + HOP - 1) // HOP + self.delay + 1 + 10) * HOP if n else 0

    def decisions(self, n):
        return self.padded(n) // HOP - self.delay - 1 if n else 0


@dataclass(frozen=True)
class Update:
    kind: str  # partial = current uncommitted tail; commit = append-only delta
    text: str
    index: int  # 0 is the decision from prefill
    audio_samples: int  # real PCM required so far, never counts virtual silence
    id_ns: int  # host availability of the decision triggering this update
    draining: bool


@dataclass(frozen=True)
class Result:
    text: str
    committed: str
    partial: str
    final: bool
    stop_reason: str | None
    samples: int
    decisions: int
    unconsumed_samples: int


class Words:
    """Decode Tekken bytes incrementally. Never expose half a UTF-8 character."""

    def __init__(self):
        self.decoder = codecs.getincrementaldecoder("utf-8")("strict")
        self.parts = []
        self.tail = ""

    def _commit(self, value):
        if value:
            self.parts.append(value)
            yield "commit", value

    def push(self, token, piece):
        if token in (EOS, STREAM_PAD):
            return
        if token == WORD:
            # A word marker is not a literal space or a text token.
            if not self.decoder.getstate()[0]:
                value, self.tail = self.tail, ""
                yield from self._commit(value)
            return
        text = self.decoder.decode(piece(token))
        if not text:
            return
        # One BPE piece may contain multiple words, and not every word has a marker.
        for i in range(len(text) - 1, -1, -1):
            if text[i].isspace():
                yield from self._commit(self.tail + text[:i])
                self.tail = text[i:]
                break
        else:
            self.tail += text
        if self.tail.strip():
            yield "partial", self.tail

    def finish(self):
        self.tail += self.decoder.decode(b"", final=True)
        value, self.tail = self.tail, ""
        yield from self._commit(value)

    def snapshot(self):
        head = "".join(self.parts)
        return (head + self.tail).strip(), head.strip(), self.tail


class Session:
    """One exclusive backend and a synchronous client sink. Never queues unbounded work.

    The backend is called with precisely the required PCM window and decision index.
    It owns all model caches. No callback runs while waiting for future input. A slow
    callback applies backpressure; other callers cannot race a decode or a reset.
    """

    def __init__(
        self,
        backend,
        *,
        delay_ms=480,
        on_text=None,
        on_tick=None,
        capacity=2 * RATE,
        clock=time.monotonic_ns,
        max_position=REAL.max_position,
    ):
        self.layout = Layout(delay_ms)
        if type(capacity) is not int or capacity < self.layout.first:
            raise ValueError("input queue must hold prefill")
        if (
            type(max_position) is not int
            or not self.layout.prefix + 11 <= max_position <= REAL.max_position
        ):
            raise ValueError("invalid position limit")
        self.capacity = capacity
        self.max_position = max_position
        self.backend = backend
        self.on_text = on_text
        self.on_tick = on_tick
        self._clock = clock
        self._busy = Lock()
        self._cancel = Event()
        self._closed = False
        self._initialize()

    def _initialize(self):
        self._cancel.clear()
        self._pcm = array("f")
        self._words = Words()
        self.ids = []
        self.received = self.consumed = self._origin = 0
        self.high_water = 0
        self.stop_reason = None
        self._last_id_ns = 0

    @contextmanager
    def _exclusive(self):
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("session already in use")
        try:
            if self._closed:
                raise RuntimeError("closed session")
            yield
        finally:
            self._busy.release()

    @property
    def available(self):
        return self.capacity - len(self._pcm)

    @property
    def next_sample(self):
        return self.layout.bounds(len(self.ids))[1]

    def accept_audio(self, audio, sample_rate=None):
        """Copy one chunk atomically; on BufferError decode first or split and retry."""
        with self._exclusive():
            if self.stop_reason or self._cancel.is_set():
                raise RuntimeError("stream ended; reset before accepting new audio")
            if sample_rate not in (None, RATE):
                raise ValueError("expected 16000 Hz")
            try:
                view = memoryview(audio)
            except TypeError as exc:
                raise ValueError("expected mono float32 PCM") from exc
            if view.ndim != 1 or view.format not in ("f", "=f", "<f") or view.itemsize != 4:
                raise ValueError("expected mono float32 PCM")
            n = len(view)
            if self.layout.prefix + self.layout.decisions(self.received + n) > self.max_position:
                raise OverflowError("absolute text positions exhausted including drain")
            if n > self.available:
                raise BufferError("queue full; split or decode and retry this entire chunk")
            if isinstance(audio, array):
                valid = all(map(math.isfinite, audio))
            else:
                import numpy as np

                valid = np.isfinite(audio).all()
            if not valid:
                raise ValueError("nonfinite audio")
            self._pcm.frombytes(view.cast("B") if view.c_contiguous else view.tobytes())
            self.received += n
            self.high_water = max(self.high_water, len(self._pcm))
            return n

    def _deliver(self, kind, text, draining):
        if self.on_text is not None:
            self.on_text(
                Update(kind, text, len(self.ids) - 1, self.consumed, self._last_id_ns, draining)
            )

    def _stop(self, reason, draining):
        self.stop_reason = reason
        if reason == "cancelled":
            self._words.tail = ""
        else:
            for kind, text in self._words.finish():
                self._deliver(kind, text, draining)
        self._pcm = array("f")
        self._deliver("final", self._words.snapshot()[0], draining)

    def _advance(self, end):
        before = len(self.ids)
        limit = self.layout.padded(self.received) if end else self.received
        while self.stop_reason is None:
            if self._cancel.is_set():
                self._stop("cancelled", end)
                break
            i = len(self.ids)
            left, right = self.layout.bounds(i)
            if right > limit:
                if end:
                    if i != self.layout.decisions(self.received):
                        raise RuntimeError("wrong number of drain decisions")
                    self._stop("audio-cap" if i else "empty", True)
                break
            begin = self._clock()
            draining = right > self.received
            if self.layout.prefix + i >= self.max_position:
                raise OverflowError("text position limit")
            window = self._pcm[: right - left]
            if len(window) < right - left:
                if not draining:
                    raise RuntimeError("missing live audio")
                window.extend(array("f", [0]) * (right - left - len(window)))
            token = self.backend.step(window, i)
            self._last_id_ns = self._clock()
            if type(token) is not int or not 0 <= token < REAL.vocab:
                raise ValueError("decoder produced an invalid token")
            self.ids.append(token)
            self.consumed = min(right, self.received)
            new_left = self.layout.bounds(i + 1)[0]
            del self._pcm[: new_left - self._origin]
            self._origin = new_left
            if self._cancel.is_set():
                self._stop("cancelled", end)
                break
            span = getattr(self.backend, "delivery", None)
            with span(i) if span else nullcontext():
                for kind, text in self._words.push(token, self.backend.piece):
                    self._deliver(kind, text, draining)
                if token == EOS:
                    self._stop("eos", draining)
            if self.on_tick:
                self.on_tick(
                    dict(
                        index=i,
                        position=self.layout.prefix + i - 1,
                        token=token,
                        required=right,
                        samples=self.consumed,
                        draining=draining,
                        begin_ns=begin,
                        id_ns=self._last_id_ns,
                        delivered_ns=self._clock(),
                    )
                )
        return len(self.ids) - before

    def _process(self, end):
        with self._exclusive():
            if self.stop_reason == "failed":
                raise RuntimeError("failed stream; reset or close")
            try:
                count = self._advance(end)
                # Snapshot finish while we still own the lease; reset must not
                # be able to change the result between drain and inspection.
                return self._result() if end else count
            except BaseException:
                self.stop_reason = "failed"
                raise

    def decode(self):
        return self._process(False)

    def _result(self):
        return Result(
            *self._words.snapshot(),
            self.stop_reason is not None,
            self.stop_reason,
            self.received,
            len(self.ids),
            self.received - self.consumed,
        )

    def get_result(self):
        with self._exclusive():
            return self._result()

    def finish(self):
        return self._process(True)

    def cancel(self):
        # A decode already in progress observes this before or after its GPU
        # step. Never race a busy check against a separate decode() call.
        self._cancel.set()
        if not self._busy.acquire(blocking=False):
            return
        try:
            if not self._closed and self.stop_reason is None and self._cancel.is_set():
                self._stop("cancelled", False)
        except BaseException:
            self.stop_reason = "failed"
            raise
        finally:
            self._busy.release()

    def reset(self):
        with self._exclusive():
            self.backend.reset()
            self._initialize()

    def close(self):
        if not self._closed:
            with self._exclusive():
                self.backend.close()
                self._pcm = array("f")
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
