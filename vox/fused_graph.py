"""Opt-in exact-shape audio bank. Only four-row continuations use custom ops.

No global patch, decoder changes, head padding or attention approximation.
The pinned model provides projections, SDPA, convolution and the adapter.
"""

from types import SimpleNamespace

from .audio_graph import _State
from .fill_graph import ExactGraph


def bias_for(mask, cols, features):
    """Match ATen's additive SDPA bias, including the aligned *row stride*.

    The valid SDPA shape is [1,1,4,cols]. The padding is outside this view;
    it must never shift the keys or extend the physical attention problem.
    """
    if not 4 <= cols <= mask.shape[-1]:
        raise ValueError("invalid causal width")
    buf = features.new_zeros((1, 1, 4, ((cols + 7) // 8) * 8))
    view = buf[..., :cols]
    return view.masked_fill_(~mask[..., -cols:], float("-inf"))


class FusedState(_State):
    def __init__(self, model):
        from .audio_ops import Ops

        super().__init__(model)
        tower = self.core.audio_tower
        cfg = tower.config
        if (
            cfg.hidden_act,
            cfg.num_attention_heads,
            cfg.intermediate_size,
            cfg.rms_norm_eps,
            cfg.head_dim,
            cfg.hidden_size,
        ) != ("silu", 32, 5120, 1e-5, 64, 1280):
            raise ValueError("wrong audio MLP, head or normalization configuration")
        self.ops = Ops()
        # The held views keep every graph input alive, independent of HF's cache.
        self.gains = [
            (l.self_attn_layer_norm.weight.detach(), l.final_layer_norm.weight.detach())
            for l in tower.layers
        ]
        self.final = tower.norm.weight.detach()
        self.bias = {
            n: bias_for(self.mask, n, self.features)
            for n in [*range(4, self.capacity, 4), self.capacity]
        }

    def encode(self, cols):
        from torch.nn.functional import scaled_dot_product_attention

        tower = self.core.audio_tower
        op = self.ops
        x = tower.embedder(self.features, padding_cache=self.padding)
        cos, sin = tower.rotary_emb(x, position_ids=self.positions)
        bias = self.bias[cols]
        for i, (layer, (g1, g2)) in enumerate(zip(tower.layers, self.gains, strict=True)):
            a = layer.self_attn
            y = op.rms(x, g1)
            q = a.q_proj(y).view(1, 4, 32, 64).transpose(1, 2)
            k = a.k_proj(y).view(1, 4, 32, 64).transpose(1, 2)
            v = a.v_proj(y).view(1, 4, 32, 64).transpose(1, 2)
            q, k = op.rope(q, k, cos, sin)
            k, v = self.update(k, v, i)
            z = scaled_dot_product_attention(
                q, k, v, attn_mask=bias, dropout_p=0.0, is_causal=False, scale=a.scaling
            )
            x = x + a.o_proj(z.transpose(1, 2).contiguous().view(1, 4, -1))
            y = op.rms(x, g2)
            f = layer.mlp
            x = x + f.down_proj(op.gate(f.gate_proj(y), f.up_proj(y)))
        hidden = op.rms(x, self.final)
        projected = self.core.multi_modal_projector(hidden.reshape(1, 1, -1))
        return SimpleNamespace(last_hidden_state=hidden, pooler_output=projected)


class FusedGraph(ExactGraph):
    state_type = FusedState

    def stats(self):
        s = super().stats()
        s.update(
            kind="fused",
            region="all exact shapes, BF16 RMS / RoPE / SiLU and prealigned SDPA bias",
            audio_binary_sha256=self._state.ops.digest,
        )
        return s
