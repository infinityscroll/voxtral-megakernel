"""CUDA backend for vox.live. No hidden switch of decoder, precision or clock."""

from contextlib import contextmanager, nullcontext
from threading import Lock
import time

import numpy as np
import torch

from .contract import prompt
from .incremental import encoded, process_window
from .live import Layout, Session, WORD, STREAM_PAD
from .runtime import Native, load_model, pack, prefill, processor, reference, time_vector

DECODERS = (
    "stock",
    "full",
    "graph-layer",
    "layerwise",
    "graph",
    "graph-compact",
    "layer-pair",
    "graph-pair",
)


def configured_processor(delay_ms):
    """Change the private in-memory processor, never the checkpoint files."""
    layout = Layout(delay_ms)
    p = processor()
    cfg = p.mistral_common_audio_config
    cfg.transcription_delay_ms = delay_ms
    t = p.tokenizer.tokenizer.instruct_tokenizer
    left, right = t.audio_encoder.get_padding_audio()
    if (
        p.num_delay_tokens != layout.delay
        or p.num_right_pad_tokens != layout.delay + 11
        or p.num_samples_first_audio_chunk != layout.first
        or p.num_samples_per_audio_chunk != 1680
        or p.num_mel_frames_first_audio_chunk != 8 * (layout.delay + 1)
        or len(left.audio_array) != 32 * 1280
        or len(right.audio_array) != (layout.delay + 11) * 1280
        or t.start() + t.audio_encoder.encode_streaming_tokens() != prompt(layout.delay)
    ):
        raise RuntimeError("processor padding, clock or prompt changed")
    return p


class LiveTranscriber:
    """Keep weights resident. Each open stream owns *all* mutable cache storage."""

    @torch.inference_mode()
    def __init__(
        self,
        *,
        delay_ms=480,
        decoder="full",
        audio="eager",
        factor=3,
        profile="none",
        experimental_sessions=1,
        frontend="processor",
        diagnostic_features=False,
    ):
        if audio == "padded":
            raise ValueError("fixed-width padding failed BF16 parity; use 'exact' or 'graph'")
        if decoder not in DECODERS or audio not in ("eager", "graph", "exact", "fused"):
            raise ValueError("unrecognized audio or decoder backend")
        if frontend not in ("processor", "cached", "cuda") or profile not in ("none", "events", "trace"):
            raise ValueError("unsupported frontend or instrumentation")
        if frontend == "cuda" and diagnostic_features is not True:
            raise ValueError("CUDA STFT changed BF16 inputs; use processor or cached")
        if type(experimental_sessions) is not int or not 1 <= experimental_sessions <= 32:
            raise ValueError("invalid stream capacity")
        self.layout = Layout(delay_ms)
        self.mode, self.audio, self.factor, self.profile = decoder, audio, factor, profile
        self.frontend = frontend
        self._limit = experimental_sessions
        self._count = 0
        self.lock = Lock()
        self.model = load_model("sdpa")
        self.proc = configured_processor(delay_ms)
        self.t_cond = time_vector(self.model, self.layout.delay)
        self.weights = None if decoder == "stock" else pack(self.model, self.layout.delay)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def create_streaming_session(
        self, language=None, use_prompt=False, *, on_text=None, on_tick=None, capacity=32000
    ):
        if language not in (None, ""):
            raise ValueError("Voxtral cannot force an output language")
        with self.lock:
            if self._count >= self._limit:
                raise RuntimeError("stream capacity in use; close the previous session")
            backend = _Stream(self)
            session = Session(
                backend,
                delay_ms=self.layout.delay_ms,
                on_text=on_text,
                on_tick=on_tick,
                capacity=capacity,
            )
            self._count += 1
            return session


class _Stream:
    def __init__(self, owner):
        self.owner = owner
        self.stream = torch.cuda.current_stream()
        self.piece = owner.proc.tokenizer.tokenizer.instruct_tokenizer.tokenizer.id_to_byte_piece
        if self.piece(STREAM_PAD) or self.piece(WORD):
            raise RuntimeError("stream controls must not emit bytes")
        self.native = None
        self.plan = None
        self.capture_ms = 0.0
        if owner.mode != "stock":
            self.native = Native(owner.weights, owner.factor)
            self.plan = self.native.plan.info()
            if self.plan["phases"] or self.plan["grid"] != self.plan["sm_count"] * owner.factor:
                raise RuntimeError("instrumented or unexpected decoder grid")
            if owner.mode.startswith("graph"):
                start = time.monotonic_ns()
                self.native.capture(owner.mode)
                torch.cuda.synchronize()
                self.capture_ms = (time.monotonic_ns() - start) / 1e6
        self.events = {}
        self.frontend = None
        if owner.frontend != "processor":
            from .live_features import Features

            self.frontend = Features(owner.proc, owner.frontend)
        self.reset()

    @torch.inference_mode()
    def reset(self):
        self.enc = self.text = self.last = None
        self.expected = 0
        self.phases = {}
        if self.native is not None:
            self.native.position = None
        if getattr(self, "audio_graph", None) is not None:
            self.audio_graph.reset()
        elif self.owner.audio == "eager":
            self.audio_graph = None
        else:
            from .fill_graph import create

            self.audio_graph = create(self.owner.audio, self.owner.model, self.owner.layout.prefix)

    def close(self):
        with self.owner.lock:
            self.stream.synchronize()
            self.enc = self.text = self.native = self.last = self.audio_graph = None
            self.owner._count -= 1
        self.owner = None

    def delivery(self, i):
        return (
            torch.cuda.nvtx.range(f"vox.live.{i}.delivery")
            if self.owner.profile == "trace"
            else nullcontext()
        )

    @contextmanager
    def _phase(self, name):
        if self.owner.profile == "trace":
            with torch.cuda.nvtx.range(f"vox.live.{self.expected}.{name}"):
                yield
        elif self.owner.profile == "events":
            if name not in self.events:
                self.events[name] = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
            a, b = self.events[name]
            a.record()
            start = time.monotonic_ns()
            yield
            self.phases[name] = {"host_ms": (time.monotonic_ns() - start) / 1e6}
            b.record()
        else:
            yield

    def audio_stats(self):
        if self.audio_graph is None:
            return {"kind": "eager"}
        return self.audio_graph.stats()

    @torch.inference_mode()
    def step(self, window, i):
        o = self.owner
        if i != self.expected:
            raise ValueError("out-of-order audio")
        with o.lock, torch.cuda.stream(self.stream):
            self.phases = {}
            with self._phase("frontend"):
                raw = np.frombuffer(window, dtype=np.float32)
                if self.frontend is None:
                    batch = process_window(o.proc, raw, i == 0)
                else:
                    batch = self.frontend(raw, i == 0)
                if i == 0 and (
                    batch.input_ids.tolist() != [prompt(o.layout.delay)]
                    or int(batch.num_delay_tokens) != o.layout.delay
                ):
                    raise ValueError("runtime prompt or delay differs")
            with self._phase("encoder"):
                self.enc = (
                    self.audio_graph(batch, self.enc)
                    if self.audio_graph is not None
                    else encoded(o.model, batch, self.enc)
                )
                rows = self.enc.pooler_output
                if rows.shape != (1, o.layout.prefix if i == 0 else 1, 3072):
                    raise RuntimeError("audio time axis changed")
            p = o.layout.prefix + i - 1
            if i == 0:
                with self._phase("prefill"):
                    self.text = prefill(o.model, rows, o.t_cond, o.layout.delay)
                    self.last = self.text.logits.argmax()
                with self._phase("readback"):
                    token = int(self.last.item())
                if self.native is not None:
                    with self._phase("stage"):
                        self.native.start(self.text.cache, token, o.layout.prefix)
                        self.text = None
            else:
                if self.native is not None:
                    with self._phase("stage"):
                        self.native.stage(rows[0, 0])
                with self._phase("decoder"):
                    if self.native is None:
                        self.text = reference(
                            o.model, self.last.view(1, 1), rows, o.t_cond, self.text.cache
                        )
                        self.last = self.text.logits.argmax()
                    else:
                        self.native.step(o.mode, p)
                        self.last = self.native.ctrl[0]
                with self._phase("readback"):
                    token = int(self.last.item())
            self.expected += 1
            if o.profile == "events":
                self.stream.synchronize()
                for name, stats in self.phases.items():
                    a, b = self.events[name]
                    stats["stream_ms"] = a.elapsed_time(b)
            return token
