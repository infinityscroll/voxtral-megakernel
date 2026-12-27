"""Tiny deterministic eager-style BF16 step. Does not transcribe or load model weights."""

import argparse
import math
import random
import struct
from dataclasses import dataclass
from pathlib import Path

from .contract import BOS, DELAY, TINY, Shape, prompt

Vec = tuple[float, ...]
Mat = tuple[Vec, ...]
_F32, _U32 = struct.Struct("<f"), struct.Struct("<I")


def f32(x):
    return _F32.unpack(_F32.pack(x))[0]


def bf16_bits(x):
    bits = _U32.unpack(_F32.pack(x))[0]
    if bits & 0x7f800000 == 0x7f800000:
        raise ValueError("nonfinite activation")
    # Bias by one less than half a unit, plus the low bit of the retained half.
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16


def bf(x):
    return _F32.unpack(_U32.pack(bf16_bits(x) << 16))[0]


def dot(x, y):
    acc = 0.0
    for a, b in zip(x, y, strict=True):
        acc = f32(acc + a * b)
    return acc


def mv(w, x):
    return tuple(bf(dot(row, x)) for row in w)


def add(x, y):
    return tuple(bf(a + b) for a, b in zip(x, y, strict=True))


def rms(x, weight):
    inv = f32(1 / math.sqrt(f32(f32(dot(x, x) / len(x)) + 1e-5)))
    return tuple(bf(bf(a * inv) * g) for a, g in zip(x, weight, strict=True))


def delay_embedding(delay, width):
    phases = [bf(delay * bf(math.exp(-math.log(10000) * i / (width // 2))))
              for i in range(width // 2)]
    return tuple(bf(fn(t)) for fn in (math.cos, math.sin) for t in phases)


def split_rope(x, pos, dim):
    """HF-converted row order, never raw interleaved Mistral projections."""
    y = list(x)
    for j in range(dim // 2):
        angle = f32(pos * f32(1_000_000 ** (-2 * j / dim)))
        c, s = bf(math.cos(angle)), bf(math.sin(angle))
        for i in range(j, len(x), dim):
            k = i + dim // 2
            y[i] = bf(bf(x[i] * c) - bf(x[k] * s))
            y[k] = bf(bf(x[k] * c) + bf(x[i] * s))
    return tuple(y)


@dataclass(frozen=True)
class Block:
    pre: Vec
    post: Vec
    ada_in: Mat
    ada_out: Mat
    qkv: Mat
    out: Mat
    gate_up: Mat
    down: Mat

    def scale(self, time):
        # Exact GELU, not the tanh approximation. This computation is session-constant.
        hidden = tuple(bf(x * 0.5 * (1 + math.erf(x / math.sqrt(2))))
                       for x in mv(self.ada_in, time))
        return tuple(bf(1 + x) for x in mv(self.ada_out, hidden))


@dataclass(frozen=True)
class Model:
    shape: Shape
    embed: Mat
    final: Vec
    blocks: tuple[Block, ...]


def tiny(seed=343, s=TINY):
    """Synthetic BF16 values, deliberately bounded to prevent building the 4B model."""
    if max(s.width, s.ffn, s.q, s.vocab, s.window, s.ada) > 256 or s.layers > 4:
        raise ValueError("only tiny shapes supported")
    rand = random.Random(seed)
    def matrix(rows, cols):
        return tuple(tuple(bf(rand.uniform(-0.35, 0.35)) for _ in range(cols)) for _ in range(rows))
    def gain():
        return tuple(bf(rand.uniform(0.8, 1.2)) for _ in range(s.width))
    def block():
        return Block(gain(), gain(), matrix(s.ada, s.width), matrix(s.width, s.ada),
                     matrix(s.q + 2*s.kv, s.width), matrix(s.width, s.q),
                     matrix(2*s.ffn, s.width), matrix(s.width, s.ffn))
    return Model(s, matrix(s.vocab, s.width), gain(), tuple(block() for _ in range(s.layers)))


@dataclass(frozen=True)
class Entry:
    pos: int
    k: Vec
    v: Vec


def project(block, s, pos, x):
    qkv = mv(block.qkv, rms(x, block.pre))
    q = split_rope(qkv[:s.q], pos, s.head_dim)
    k = split_rope(qkv[s.q:s.q+s.kv], pos, s.head_dim)
    return q, Entry(pos, k, qkv[-s.kv:])


def attend(s, q, rows):
    result = []
    d = s.head_dim
    for head in range(s.heads):
        kv = (head // (s.heads // s.kv_heads)) * d
        query = q[head*d:(head+1)*d]
        scores = [bf(bf(dot(query, r.k[kv:kv+d])) * f32(d ** -0.5)) for r in rows]
        peak = max(scores)
        exp = [f32(math.exp(f32(x - peak))) for x in scores]
        total = f32(sum(exp))
        probs = [bf(x / total) for x in exp]
        for j in range(d):
            result.append(bf(dot(probs, (r.v[kv+j] for r in rows))))
    return tuple(result)


def residual(block, scale, x, attn):
    x = add(x, mv(block.out, attn))
    h = tuple(bf(a * g) for a, g in zip(rms(x, block.post), scale, strict=True))
    gu = mv(block.gate_up, h)
    f = len(gu) // 2
    act = tuple(bf(bf(g / (1 + math.exp(-g))) * u) for g, u in zip(gu[:f], gu[f:], strict=True))
    return add(x, mv(block.down, act))


@dataclass(frozen=True)
class Result:
    pos: int
    logits: Vec

    @property
    def token(self):
        return max(range(len(self.logits)), key=self.logits.__getitem__)


class Cached:
    def __init__(self, model, delay=DELAY):
        self.model = model
        self.pos = 0
        self.rings = [[None] * model.shape.window for _ in model.blocks]
        time = delay_embedding(delay, model.shape.width)
        self.scales = [b.scale(time) for b in model.blocks]

    def step(self, token, audio):
        s, pos = self.model.shape, self.pos
        if not 0 <= token < s.vocab or len(audio) != s.width or pos >= s.max_position:
            raise ValueError("bad token, audio width or absolute position")
        x = add(self.model.embed[token], map(bf, audio))
        for i, block in enumerate(self.model.blocks):
            ring = self.rings[i]
            q, ring[pos % s.window] = project(block, s, pos, x)
            first = max(0, pos + 1 - s.window)
            rows = [ring[t % s.window] for t in range(first, pos + 1)]
            if any(r is None or r.pos != t for t, r in enumerate(rows, first)):
                raise ValueError("stale KV slot; discard this session")
            x = residual(block, self.scales[i], x, attend(s, q, rows))
        self.pos += 1
        return Result(pos, mv(self.model.embed, rms(x, self.model.final)))


def full_prefix(model, pairs, delay=DELAY):
    """Layer-major causal recomputation, no ring or incremental state. Shares math helpers."""
    s = model.shape
    xs = [add(model.embed[token], map(bf, a)) for token, a in pairs]
    for block in model.blocks:
        scale = block.scale(delay_embedding(delay, s.width))
        queries, entries = zip(*(project(block, s, p, x) for p, x in enumerate(xs)))
        xs = [residual(block, scale, x, attend(s, queries[p], entries[:p+1][-s.window:]))
              for p, x in enumerate(xs)]
    return [Result(p, mv(model.embed, rms(x, model.final))) for p, x in enumerate(xs)]


def inputs(n, width=TINY.width):
    rng = random.Random(19)
    return [tuple(bf(rng.uniform(-0.4, 0.4)) for _ in range(width)) for _ in range(n)]


def smoke(path=None):
    """Teacher-forced tiny stream; optional little-endian input/output for cuda/check.cu."""
    model = tiny()
    run = Cached(model)
    frames = inputs(11)
    tokens = [BOS, 32, 32, 3, 8, 16, 23, 4, 9, 32, 12]
    pairs = list(zip(tokens, frames, strict=True))
    expected = full_prefix(model, pairs)
    packed = bytearray()
    def row(vec):
        packed.extend(struct.pack(f"<{len(vec)}H", *(bf16_bits(v) for v in vec)))
    for v in model.embed:
        row(v)
    row(model.final)
    for block, scale in zip(model.blocks, run.scales, strict=True):
        for v in (block.pre, block.post, scale):
            row(v)
        for w in (block.qkv, block.out, block.gate_up, block.down):
            for v in w:
                row(v)
    header = struct.pack("<4sII", b"VXT1", len(packed)//2, len(pairs))
    for p, (token, frame) in enumerate(pairs):
        out = run.step(token, frame)
        if out != expected[p]:
            raise AssertionError(f"cache vs recomputation at {p}")
        packed.extend(struct.pack("<II", token, out.token))
        row(frame)
        row(out.logits)
        for ring in run.rings:
            item = ring[p % model.shape.window]
            row(item.k)
            row(item.v)
    if path:
        path.write_bytes(header + packed)
    return [x.token for x in expected]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, help="write only generated miniature data")
    args = parser.parse_args()
    print("CPU, synthetic: ring agrees with layer-major recomputation; greedy IDs:", smoke(args.fixture))
