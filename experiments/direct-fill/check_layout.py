# Compare actual _State.update/forward (not model, attention or graph execution).
import ast, os, hashlib
from pathlib import Path
import torch
from sketch import DirectFill

torch.set_num_threads(1)
path = Path(__file__).resolve().parents[2] / "vox/audio_graph.py"
src = path.read_bytes()
print("audio_graph.py SHA256", hashlib.sha256(src).hexdigest())
base = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "_State")
base.body = [m for m in base.body if getattr(m, "name", None) in ("update", "forward", "ordered")]
exec(compile(ast.Module(body=[base], type_ignores=[]), str(path), "exec"))


class Probe(_State):
    history, capacity = 749, 753

    def __init__(self):
        self.work = torch.empty((2, 1, 32, 753, 64), dtype=torch.bfloat16)
        self.kv = torch.zeros_like(self.work).unsqueeze(0)

    def seed(self, values):
        self.seen = 156
        self.positions = torch.arange(156, 160)
        self.slots = torch.arange(753)
        self.kv[0, ..., :156, :].copy_(values)

    def encode(self, cols):
        return self.update(*self.data, 0)


class Trial(DirectFill, Probe):
    pass


ref, trial = Probe(), Trial()
g = torch.Generator().manual_seed(100)


def bits(n):
    return (
        torch.randint(-32768, 32768, (2, 1, n, 32, 64), generator=g, dtype=torch.int16)
        .view(torch.bfloat16)
        .transpose(2, 3)
    )


def eq(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


for ticks in (200, 217):
    stream = bits(156 + 4 * ticks)
    for s in (ref, trial):
        s.seed(stream[..., :156, :])
    for i in range(ticks):
        n = 156 + 4 * i
        for s in (ref, trial):
            s.data = stream[..., n : n + 4, :].unbind(0)
        original, actual = ref.forward(), trial.forward()
        for a, b, c in zip(original, actual, stream[..., max(0, n - 749) : n + 4, :].unbind(0)):
            assert eq(a, b) and eq(b, c) and a.is_contiguous()
            assert b.stride(-3) == 753 * 64 and b.is_contiguous() == (n >= 749)
        for s in (ref, trial):
            s.seen += 4
        assert torch.equal(ref.slots, trial.slots) and torch.equal(ref.positions, trial.positions)
        assert eq(ref.kv, trial.kv)
        if i in (148, 149, ticks - 1):
            assert trial.slots[0].item() == n + 4 - 749
            assert all(
                eq(x, y) for x, y in zip(trial.ordered(0), stream[..., n + 4 - 749 : n + 4, :].unbind(0))
            )
    print(
        "PASS CPU BF16 raw bits; one layer; prefix 156; ticks",
        ticks,
        "including 149 fills and wrapped full windows",
    )
