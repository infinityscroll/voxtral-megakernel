"""Opt-in, one-stream CUDA graph for the pinned Voxtral SDPA audio continuation.

No decoder or processor changes. Fill uses the same fixed buffers as replay but
runs eagerly: changing SDPA lengths must not be padded to a different reduction.
"""

from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns
from types import SimpleNamespace

from .contract import REAL


@dataclass(frozen=True)
class _Output:
    # Borrowed tensors; consume on the owning stream before the next call.
    pooler_output: object
    last_hidden_state: object
    cache: object
    padding_cache: object


class _Chain:
    """One ordered chain, including nonprinting and drain ticks. No implicit reset."""

    def __init__(self, config):
        self.bins = config.num_mel_bins
        self.history = config.sliding_window - 1
        self.last = None
        self.prefix = self.fill = self.replays = 0
        self.failed = False
        self.lock = Lock()

    @property
    def seen(self):
        return self.prefix + 4 * (self.fill + self.replays)

    def advance(self, x, previous, submit):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("concurrent audio graph use")
        try:
            if self.failed:
                raise RuntimeError("discard the failed audio graph session")
            if previous is not self.last:
                raise ValueError("expected this session's most recent audio output")
            if len(x.shape) != 3 or x.shape[:2] != (1, self.bins):
                raise ValueError("expected one batch of streaming mel features")
            frames = x.shape[-1]
            if previous is None:
                if frames <= 8 or frames % 8 or frames // 2 > self.history:
                    raise ValueError("expected the processor's first audio chunk")
                mode = "prefix"
            else:
                if frames != 8:
                    raise ValueError("one continuation requires eight mel frames")
                mode = "fill" if self.seen < self.history else "replay"
            expected = self.seen + frames // 2
            if expected > 4 * REAL.max_position:
                raise ValueError("audio graph position exhausted")
            # A failed enqueue may have mutated a subset of the layers.
            self.failed = True
            out = submit(mode, x)
            if out.cache.get_seq_length() != expected:
                raise RuntimeError("audio position did not advance")
            if mode == "prefix":
                self.prefix = expected
            elif mode == "fill":
                self.fill += 1
            else:
                self.replays += 1
            self.last = out
            self.failed = False
            return out
        finally:
            self.lock.release()


class _Padding:
    """The final p inputs of each padded convolution buffer are its next tail."""

    def __init__(self, embedder, features):
        self.buffers = {}
        self.layers = {}
        for conv in (embedder.conv1, embedder.conv2):
            p = conv.left_pad
            if not 0 < p <= 8:
                raise ValueError("unsupported causal convolution padding")
            buf = features.new_zeros((1, conv.in_channels, p + 8))
            self.buffers[conv.cache_key] = buf
            self.layers[conv.cache_key] = SimpleNamespace(cache=buf[..., -p:])

    def update(self, hidden_states, cache_key, conv_module):
        buf = self.buffers[cache_key]
        p = conv_module.left_pad
        buf[..., :p].copy_(self.layers[cache_key].cache)
        buf[..., p:].copy_(hidden_states)
        return buf


class _State:
    """Fixed ring plus a single layer's chronological SDPA workspace.

    HF retains W-1 previous rows but attends over W-1+4. Slots are *not*
    rotary positions. Never present a circularly permuted sequence to SDPA.
    """

    def __init__(self, model):
        import torch

        self.core = model.model
        tower = self.core.audio_tower
        cfg = tower.config
        self.history = cfg.sliding_window - 1
        self.capacity = self.history + 4
        self.features = torch.zeros(1, cfg.num_mel_bins, 8, device=model.device, dtype=torch.bfloat16)
        self.padding = _Padding(tower.embedder, self.features)
        shape = (2, 1, cfg.num_key_value_heads, self.capacity, cfg.head_dim)
        self.kv = self.features.new_zeros((len(tower.layers), *shape))
        self.work = self.features.new_empty(shape)
        self.slots = torch.arange(self.capacity, device=model.device)
        q = torch.arange(4, device=model.device)[:, None]
        self.mask = ((q <= self.slots) & (self.slots <= q + self.history))[None, None]
        self.fill_mask = torch.empty_like(self.mask)
        # Setup operates on synthetic full-window state. prefix() replaces it.
        self.seen = self.history
        self.positions = q.T + self.seen

    def get_seq_length(self):
        return self.seen  # host mirror; the graph reads only self.positions

    def ordered(self, layer):
        """Diagnostic only. Materialize retained K and V in the HF order."""
        idx = self.slots[: min(self.seen, self.history)]
        return self.kv[layer].index_select(-2, idx).unbind(0)

    def prefix(self, x):
        import torch

        out = self.core.get_audio_features(
            input_features=x.to(self.features), use_cache=True, return_dict=True
        )
        self.seen = out.cache.get_seq_length()
        if self.seen > self.history or len(out.cache.layers) != len(self.kv):
            raise ValueError("unexpected audio prefix cache")
        for dst, layer in zip(self.kv, out.cache.layers):
            for plane, src in zip(dst, (layer.keys, layer.values)):
                if plane[..., : self.seen, :].shape != src.shape:
                    raise ValueError("unexpected audio prefix KV shape")
                plane[..., : self.seen, :].copy_(src)
        for name, layer in self.padding.layers.items():
            layer.cache.copy_(out.padding_cache.layers[name].cache)
        torch.arange(self.capacity, out=self.slots)
        torch.arange(self.seen, self.seen + 4, out=self.positions.view(-1))
        return out

    def update(self, key_states, value_states, layer_idx, **kwargs):
        # Called once per layer by VoxtralRealtimeAttention, after RoPE.
        import torch

        dst = self.kv[layer_idx]
        dst[0].index_copy_(-2, self.read[-4:], key_states)
        dst[1].index_copy_(-2, self.read[-4:], value_states)
        torch.index_select(dst, -2, self.read, out=self.packed)
        return self.packed.unbind(0)

    def forward(self):
        cols = min(self.seen, self.history) + 4
        self.read = self.slots[:cols]
        # Match HF's contiguous torch.cat layout, including while filling.
        _, _, heads, _, dim = self.work.shape
        self.packed = self.work.view(-1)[: 2 * heads * cols * dim].view(2, 1, heads, cols, dim)
        out = self.encode(cols)
        # These operations must execute on *every* replay, never in host code.
        self.positions.add_(4)
        if cols > self.history:
            self.slots.add_(cols - self.history).remainder_(self.capacity)
        return out

    def encode(self, cols):
        mask = self.mask
        if cols < self.capacity:
            mask = self.fill_mask.view(-1)[: 4 * cols].view(1, 1, 4, cols)
            mask.copy_(self.mask[..., -cols:])
        return self.core.get_audio_features(
            input_features=self.features,
            position_ids=self.positions,
            attention_mask=mask,
            cache=self,
            padding_cache=self.padding,
            use_cache=True,
            return_dict=True,
        )


class AudioGraph:
    """Own one captured audio session. Construct before accepting PCM, on an idle GPU.

    Use the pinned Study.model with SDPA audio. Each call requires the preceding
    output by identity; tensors are borrowed until the next call. Never hand this
    cache to another encoder. Reset only after the preceding work completes.
    """

    state_type = _State

    def __init__(self, model):
        import torch

        if model.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("audio graph requires the pinned CUDA model; no CPU fallback")
        tower = model.model.audio_tower
        cfg = tower.config
        device = model.device
        if (
            cfg._attn_implementation != "sdpa"
            or not getattr(cfg, "is_causal", True)
            or tower.rotary_emb.rope_type != "default"
            or (cfg.sliding_window, cfg.num_mel_bins, model.config.downsample_factor) != (750, 128, 4)
            or (len(tower.layers), cfg.hidden_size, cfg.num_key_value_heads, cfg.head_dim)
            != (32, 1280, 32, 64)
            or any(m.training for m in model.modules())
            or any(p.dtype != torch.bfloat16 or p.device != device for p in model.parameters())
        ):
            raise ValueError("audio graph requires the pinned eval BF16 model with SDPA audio")
        self._stream = torch.cuda.current_stream(device)
        self._chain = _Chain(cfg)
        self._host_ticks = self._device_ticks = 0
        with torch.inference_mode():
            start = perf_counter_ns()
            self._state = self.state_type(model)
            self._host = torch.empty_like(self._state.features, device="cpu", pin_memory=True)
            self._capture()
            self._setup_ms = (perf_counter_ns() - start) / 1e6

    def _capture(self):
        import torch

        side = torch.cuda.Stream(device=self._stream.device)
        side.wait_stream(self._stream)
        with torch.cuda.stream(side):
            for _ in range(3):
                self._state.forward()
        side.synchronize()
        start = perf_counter_ns()
        self._graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(self._graph, stream=side):
                self._captured = self._state.forward()
        except Exception as exc:
            raise RuntimeError(f"SDPA audio graph capture failed; no fallback: {exc}") from exc
        self._capture_ms = (perf_counter_ns() - start) / 1e6
        # A distinct setup replay both pays first-launch cost and checks that
        # capture didn't freeze the two device cursors. It is not a live tick.
        state = self._state
        positions = state.positions + 4
        slots = (state.slots + 4) % state.capacity
        self._graph.replay()
        if not torch.equal(state.positions, positions) or not torch.equal(state.slots, slots):
            raise RuntimeError("audio graph setup replay did not advance both cursors")

    def _submit(self, mode, x):
        state = self._state
        if mode == "prefix":
            result = state.prefix(x)
        else:
            if x.is_cuda:
                # The optional CUDA frontend produces FP32 on this stream.
                state.features.copy_(x)
                self._device_ticks += 1
            else:
                # As in the control, complete H2D before reusing the host buffer.
                self._host.copy_(x)
                state.features.copy_(self._host)
                self._host_ticks += 1
            if mode == "fill":
                result = state.forward()
            else:
                self._graph.replay()
                result = self._captured
            state.seen += 4
        return _Output(result.pooler_output, result.last_hidden_state, state, state.padding)

    def reset(self):
        # Prefix copies the valid KV rows, both convolution tails and absolute
        # positions before any continuation. No captured graph owns those values.
        self._stream.synchronize()
        self._chain = _Chain(self._state.core.audio_tower.config)
        self._host_ticks = self._device_ticks = 0

    def __call__(self, batch, previous=None):
        import torch

        if torch.cuda.current_stream() != self._stream:
            raise RuntimeError("audio graph stream changed")
        x = batch.input_features
        if x.dtype != torch.float32 or not (
            x.device.type == "cpu" or (previous is not None and x.device == self._state.features.device)
        ):
            raise ValueError("expected float32 mel on CPU, or same-device CUDA for continuations")
        with torch.inference_mode():
            return self._chain.advance(x, previous, self._submit)

    def stats(self):
        chain = self._chain
        return dict(
            kind="graph",
            region="full-window SDPA encoder + adapter, one 8-mel-frame tick",
            captures=1,
            setup_ms=self._setup_ms,
            capture_ms=self._capture_ms,
            warmup_forwards=3,
            setup_replays=1,
            setup_device_cursor_check=True,
            replays=chain.replays,
            eager_prefills=int(bool(chain.prefix)),
            prefix_positions=chain.prefix,
            eager_fill_ticks=chain.fill,
            encoder_positions=chain.seen,
            staged_continuations=chain.fill + chain.replays,
            blocking_h2d_continuations=self._host_ticks,
            cuda_cast_continuations=self._device_ticks,
            ring_bytes=self._state.kv.nbytes,
            chronological_scratch_bytes=self._state.work.nbytes,
            failed=chain.failed,
            uncaptured=[
                "frontend, first H2D, HF prefix and KV/conv seed",
                "per tick: BF16 host staging + blocking H2D or same-device CUDA cast",
                "variable-length mask slice, HF encoder + adapter during fill",
                "host accounting, decoder staging, decoder and delivery",
            ],
            unverified=["live numerical parity", "independent graph node and copy counts", "speed"],
        )
