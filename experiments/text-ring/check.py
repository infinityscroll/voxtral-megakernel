"""Run with python3 -BS from voxtral-megakernel. CPU symbolic checks, NOT CUDA."""

import ast, hashlib, math, sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path.cwd()))
from vox.contract import REAL, prompt, traffic

assert __debug__
L, W, H, G, R, K, Q, V, P = (
    REAL.layers,
    REAL.window,
    REAL.heads,
    REAL.kv_heads,
    REAL.head_dim,
    REAL.kv,
    REAL.q,
    REAL.vocab,
    REAL.max_position,
)
assert (L, W, H, G, R, K, Q, V, P, len(prompt())) == (
    26,
    8192,
    32,
    8,
    128,
    1024,
    4096,
    131072,
    131072,
    39,
)
for f in (
    "cuda/decoder.h",
    "cuda/decoder.cu",
    "cuda/bindings.cpp",
    "cuda/attention.cuh",
    "cuda/packet.cuh",
    "vox/runtime.py",
    "vox/stream.py",
    "vox/contract.py",
):
    print(f, hashlib.sha256(Path(f).read_bytes()).hexdigest())
a = Path("cuda/attention.cuh").read_text()
d = Path("cuda/decoder.cu").read_text()
for x in [
    "g = i % G",
    "col = (h / 4) * R + d % R",
    "groups == 32 && cols == 8",
    "(first + u) & (W - 1)",
    "t += 1024",
    "t += 4 * groups",
]:
    assert x in a
for x in [
    "p & 131071",
    "a.control[1] += 1",
    "((col / 8) * W + time) * 8 + (col % 8)",
    "mode == 4 ? 2 : L",
    "values = keys + W * K",
]:
    assert x in d
# Execute selected real host methods; never import native, torch or HF. Fake tensors
# carry time slices, not values. Test the actual slice arithmetic independently of CUDA.
c = next(
    x
    for x in ast.parse(Path("vox/runtime.py").read_text()).body
    if isinstance(x, ast.ClassDef) and x.name == "Native"
)
c.body = [
    x
    for x in c.body
    if isinstance(x, ast.FunctionDef)
    and x.name in ("start", "slot", "set_cursor", "step", "capture", "extra")
]
exec(compile(ast.Module(body=[c], type_ignores=[]), "native-host", "exec"))


class Source:
    def __init__(self, time):
        self.time = time
        self.shape = (1, G, len(time), R)

    def __getitem__(self, i):
        return self if i == 0 else Source(self.time[i])

    def transpose(self, *_):
        return self

    def unflatten(self, *_):
        return self

    def size(self, i):
        return len(self.time)


class Plane:
    def __init__(self, j):
        self.j = j
        self.rows = {}

    def __getitem__(self, idx):
        self.idx = idx
        return self

    def view(self, *_):
        return self

    def copy_(self, chunk):
        layer, sl = self.idx
        assert sl.stop <= W and sl.stop - sl.start == len(chunk.time)
        self.rows.setdefault(layer, []).append((sl, chunk.time))


class Cell:
    def fill_(self, v):
        self.v = v


host = Native()
host.ctrl = [Cell(), Cell()]
host.logits = None
host.args = ()
host.plan = NS(info=lambda: dict(stripe=1, file_policy=0, short_limit=128))


def restore(p):
    src = Source(range(max(0, p - W + 1), p))
    planes = [Plane(j) for j in range(2)]
    host.planes = lambda: planes
    host.start(NS(get_seq_length=lambda: p, layers=[NS(keys=src, values=src)] * L), 11, p)
    assert [v.v for v in host.ctrl] == [11, p]
    rings = []
    for plane in planes:
        if not p:
            assert not plane.rows
            rings.append([P + 1] * W)
            continue
        assert set(plane.rows) == set(range(L))
        assert all(v == plane.rows[0] for v in plane.rows.values())
        ring = [P + 1] * W
        for sl, times in plane.rows[0]:
            ring[sl] = times
        assert len(ring) == W and sum(t <= p for t in ring) == len(src.time)
        assert all(ring[t % W] == t for t in src.time)
        rings.append(ring)
    return rings


# A malformed cache with missing layers still advertises correct length.
short = Source(range(39))
badplanes = [Plane(0), Plane(1)]
host.planes = lambda: badplanes
host.start(NS(get_seq_length=lambda: 39, layers=[NS(keys=short, values=short)] * (L - 1)), 11, 39)
assert host.position == 39 and all(set(b.rows) == set(range(L - 1)) for b in badplanes)
print("gap: Native.start accepted synthetic 25-layer prefix; layer 25 untouched")
# Dispatch spy only: synthesize selection; compare expected device cursor independently.
seen = []
host.graphs = {}


def launch(code):
    seen.append(code)
    host.ctrl[1].v += 1


host.plan.launch = lambda args, code, p: launch(code)


def record(name, code):
    host.graphs[name] = NS(replay=lambda: launch(code))


host._record = record
for mode in ("graph-compact", "graph-layer", "graph-pair", "graph"):
    host.capture(mode)


def reject(label, fn, err=AssertionError):
    try:
        fn()
    except err:
        print("rejected", label)
        return
    raise RuntimeError("missed " + label)


def step(mode, p):
    assert host.ctrl[1].v == p
    host.step(mode, p)
    assert host.position == p + 1 == host.ctrl[1].v


points = [
    0,
    38,
    39,
    127,
    128,
    2047,
    2048,
    8190,
    8191,
    8192,
    8193,
    16383,
    16384,
    16385,
    65537,
    131070,
    131071,
]
for name, code in [
    ("full", 0),
    ("layerwise", 1),
    ("layer-pair", 4),
    ("graph-layer", 1),
    ("graph-pair", 4),
    ("graph", 2),
    ("graph-compact", 3),
]:
    for p in points:
        host.set_cursor(11, p)
        step(name, p)
        assert seen.pop() == (2 if code == 3 and p >= 128 else code)
    try:
        host.step(name, P)
    except ValueError:
        pass
    else:
        raise RuntimeError("past end")
    assert not seen
    print(name, "host dispatch and exhaustion OK")
host.set_cursor(11, 8192)
reject("host stale", lambda: host.step("full", 8191), ValueError)
reject("host future", lambda: host.step("graph", 8193), ValueError)
host.ctrl[1].v = 0
reject("device stale (external invariant, not host guard)", lambda: step("graph", 8192))
# project pair assignments; contract factorization: layer, plane, time, column.
pairs = (Q + K) // 2
qk = [r // 64 * 128 + r % 64 + delta for r in range(pairs) for delta in (0, 64)]
vc = [2 * (r - pairs) + delta for r in range(pairs, pairs + K // 2) for delta in (0, 1)]
assert sorted(qk) == list(range(Q + K)) and vc == list(range(K))
assert [l * 2 * W * K + j * W * K for l in range(L) for j in range(2)] == list(
    range(0, L * 2 * W * K, W * K)
)
for h in range(H):
    for col in range(R):
        idx = h * R + col
        tile, lane = divmod(idx, 8)
        x = 8 * tile + lane
        assert (x // R // 4) * R + x % R == (h // 4) * R + col
# MMA row ownership (full window is a multiple of 16), one warp per KV group/tile.
for g in range(G):
    owners = [
        (4 * g + 2 * (lane % 4) + j % 2, lane // 4 + 8 * (j // 2))
        for lane in range(32)
        if 2 * (lane % 4) < 4
        for j in range(4)
    ]
    assert sorted(owners) == [(h, t) for h in range(4 * g, 4 * g + 4) for t in range(16)]
    assert [4 * g + (i & 3) for i in range(8)] == list(range(4 * g, 4 * g + 4)) * 2


# For lengths in points only. Model denominator chains, not a production LSE merge.
def chains(n):
    if n <= 2048:
        return [range(i, n, 32) for i in range(32)]
    return [range(i + u, n, 1024) for u in range(0, 1024, 256) for i in range(256)]


def split(n):
    if n in (1, 40):
        return 2, (n + 1) // 2
    if n == 128:
        return 0, 0
    if n == 2048:
        return 16, 64
    if n == 2049:
        return 16, 64
    if n == 8191:
        return 16, 1
    assert n in (39, 129, 8192)
    return 0, 0


def value_groups(n):
    x, y = split(n)
    x, y = (x, y) if x else (32, 4)
    return [[u for t in range(g * y, n, x * y) for u in range(t, min(t + y, n))] for g in range(x)]


def coverage(n, parts):
    assert sorted(i for part in parts for i in part) == list(range(n))


def lse(n, parts):
    coverage(n, parts)
    coverage(n, value_groups(n))
    logits = [((i * 43) % 127 - 63) * 0.125 + 900 for i in range(n)]
    peak = max(logits)
    ref = peak + math.log(math.fsum(math.exp(z - peak) for z in logits))
    sums = [sum(math.exp(logits[i] - peak) for i in part) for part in parts]
    assert abs(peak + math.log(sum(sums)) - ref) < 1e-10
    # Independent hypothetical split-LSE identity, not a deployed kernel.
    subtotal = 0
    for part in parts:
        if not part:
            continue
        m = max(logits[i] for i in part)
        subtotal += math.exp(m - peak) * sum(math.exp(logits[i] - m) for i in part)
    assert abs(peak + math.log(subtotal) - ref) < 1e-10


def verify(p, ring, rope):
    assert rope == p
    n = min(W, p + 1)
    first = p + 1 - n
    assert all(ring[(first + i) & (W - 1)] == t for i, t in enumerate(range(max(0, p - W + 1), p + 1)))


# Sequential append with two planes across all 16 revolutions. Compare with
# independent host imports at probes; unused sequential cells stay poisoned.
rings = [[P + 2] * W for _ in range(2)]
for p in range(P):
    slot = p & (W - 1)
    for ring in rings:
        ring[slot] = p
    if p not in points:
        continue
    cold = restore(p)
    n = min(p + 1, W)
    lse(n, chains(n))
    for j in range(2):
        assert cold[j][slot] > P
        cold[j][slot] = p
        for ring in (rings[j], cold[j]):
            verify(p, ring, p & 131071)
    for col in range(K):
        key = slot * K + col
        val = (col // 8 * W + slot) * 8 + col % 8
        assert divmod(key, K) == (slot, col)
        o, b = divmod(val, 8)
        tile, time = divmod(o, W)
        assert (time, 8 * tile + b) == (slot, col)
    print(
        "p",
        p,
        "slot",
        slot,
        "visible",
        p + 1 - n,
        p,
        "den workers",
        len(chains(n)),
        "PV groups",
        len(value_groups(n)),
    )
    if p == 8192:
        for j in (0, 1):
            for label, slot2, bad in [("stale", 0, 0), ("future", 1, p + 1)]:
                broken = rings[j].copy()
                broken[slot2] = bad
                reject("KV"[j] + " " + label, lambda: verify(p, broken, p))
        reject("RoPE modulo W", lambda: verify(p, rings[0], slot))
        reject("missing denominator split", lambda: coverage(n, chains(n)[1:]))
        reject("duplicated PV split", lambda: coverage(n, value_groups(n) + value_groups(n)[:1]))
unit = 2 * L * K * W
assert traffic(W)["kv_read"] == 2 * unit and traffic(W)["kv_write"] == 2 * unit // W
print(
    "full ring BF16 bytes: useful KV",
    2 * unit,
    "append",
    2 * unit // W,
    "source KV",
    5 * unit,
    "pair-sharing KV",
    3 * unit,
)
print("PASS CPU model only")
