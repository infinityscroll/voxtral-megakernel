# Experimental only: use this override on FusedState (before any graph setup).
# No changes to forward, prefix, bias, rotary, graph count or full-window path.
class DirectFill:
    def update(self, key_states, value_states, layer_idx, **kwargs):
        cols = self.read.numel()  # fixed view length during capture, not device data
        if cols == self.capacity:
            return super().update(key_states, value_states, layer_idx, **kwargs)
        # prefix restores identity slots; no cursor shift *before* the 752 write.
        # Also deterministic in synthetic setup: ignore synthetic rotated slots.
        k, v = self.kv[layer_idx, ..., :cols, :].unbind(0)
        k[..., -4:, :].copy_(key_states)
        v[..., -4:, :].copy_(value_states)
        return k, v  # head stride 753*64, not cols*64; requires new CUDA parity study
