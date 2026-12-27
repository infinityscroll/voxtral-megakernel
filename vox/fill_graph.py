"""Experimental alternatives to eager audio fill; never use a silent replay fallback."""

from time import perf_counter_ns

from .audio_graph import AudioGraph, _Chain, _State


class PaddedState(_State):
    """Right-align the history on device, advancing physical slots even during fill."""

    right_aligned = True

    def __init__(self, model):
        super().__init__(model)
        self.axis = self.slots.clone()
        self.causal = self.mask.clone()

    def ordered(self, layer):
        first = max(0, self.history - self.seen)
        return self.kv[layer].index_select(-2, self.slots[first : self.history]).unbind(0)

    def prefix(self, x):
        self.kv.zero_()
        result = super().prefix(x)
        self.slots.add_(self.seen - self.history).remainder_(self.capacity)
        return result

    def forward(self):
        self.mask.copy_(self.causal & (self.axis + self.positions[0, 0] >= self.history))
        # The number of presented columns is fixed. Only positions and mask
        # entries change. Save and restore the host mirror, never the device clock.
        actual = self.seen
        self.seen = self.history
        try:
            return super().forward()
        finally:
            self.seen = actual


class PaddedGraph(AudioGraph):
    state_type = PaddedState

    def _submit(self, mode, x):
        return super()._submit("replay" if mode == "fill" else mode, x)

    def stats(self):
        s = super().stats()
        s.update(
            kind="padded",
            eager_fill_ticks=0,
            fill_replays=self._chain.fill,
            replays=self._chain.replays + self._chain.fill,
            region="fixed 753 columns, right-aligned valid keys + per-query causal mask",
        )
        s["uncaptured"] = [x for x in s["uncaptured"] if "during fill" not in x]
        return s


class ExactGraph(AudioGraph):
    """One private, fixed-address graph per exact fill length, plus steady replay.

    A bank is expensive to construct. It never pads a short matrix, re-records
    mid-stream or aliases another stream's allocator pool. Capture all reachable
    fill lengths once; repeat utterances on the same bank via reset().
    """

    def __init__(self, model, *, prefix):
        self._initial = prefix * 4
        self._bank = {}
        super().__init__(model)

    def _capture(self):
        import torch

        super()._capture()
        start = perf_counter_ns()
        s = self._state
        prev = s.seen
        # Only scratch *within* a captured forward may be reused. Mutable KV,
        # conv tails, mask, input, cursors and output staging are allocations
        # outside capture. No graph consumes another graph's temporary output:
        # the decoder stages the borrowed row on this stream before reuse.
        # This private handle is never shared with a second open session.
        self._pool = torch.cuda.graph_pool_handle()
        side = torch.cuda.Stream(device=self._stream.device)
        side.wait_stream(self._stream)
        with torch.cuda.stream(side):
            for seen in range(self._initial, s.history, 4):
                s.seen = seen
                # Eager warmup resolves shape-dependent library choices first.
                s.forward()
                side.synchronize()
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=self._pool)
                try:
                    value = s.forward()
                finally:
                    graph.capture_end()
                graph.replay()
                side.synchronize()
                self._bank[seen] = (graph, value)
                free, total = torch.cuda.mem_get_info()
                if total - free > 30 * (1 << 30):
                    raise MemoryError("branch exceeds the 30 GiB development ceiling")
        s.seen = prev
        self._capture_ms += (perf_counter_ns() - start) / 1e6

    def _submit(self, mode, x):
        if mode != "fill":
            return super()._submit(mode, x)
        # Use the same staging as full-window replay. Swap only the current
        # executable and its output storage, neither contains a Python cursor.
        old = self._graph, self._captured
        self._graph, self._captured = self._bank[self._state.seen]
        try:
            return super()._submit("replay", x)
        finally:
            self._graph, self._captured = old

    def stats(self):
        s = super().stats()
        n = len(self._bank)
        s.update(
            kind="exact",
            region="one graph per exact fill shape plus full-window graph",
            private_fill_pool=True,
            captures=1 + n,
            setup_replays=n + 1,
            warmup_forwards=n + 3,
            eager_fill_ticks=0,
            fill_replays=self._chain.fill,
            replays=self._chain.fill + self._chain.replays,
        )
        s["uncaptured"] = [x for x in s["uncaptured"] if "during fill" not in x]
        return s


def create(kind, model, prefix):
    if kind == "graph":
        return AudioGraph(model)
    if kind == "padded":
        return PaddedGraph(model)
    if kind == "exact":
        return ExactGraph(model, prefix=prefix)
    if kind == "fused":
        from .fused_graph import FusedGraph

        return FusedGraph(model, prefix=prefix)
    raise ValueError(f"unknown audio graph {kind}")
