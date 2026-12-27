"""Untimed synthetic CUDA check of three four-position audio primitives, not ASR."""

import argparse
from pathlib import Path
import struct

from vox.assets import RUN, digest, revision, save
from vox.audio_ops import Ops

SEED = 26020000
TRIALS = 4096


def scheduled_mean(row):
    """Independent scalar diagnostic for the traced FP32 reduction, not a backend."""
    if len(row) != 1280:
        raise ValueError("one encoder position required")

    def f32(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    partial = []
    for w in range(128):
        sums = [0.0] * 4
        for i, x in enumerate(row[w::128]):
            sums[i % 4] = f32(sums[i % 4] + f32(x * x))
        a, b, c, d = sums
        partial.append(f32(f32(f32(a + b) + c) + d))
    for step in (64, 32, 16, 8, 4, 2, 1):
        partial = [f32(partial[i] + partial[i + step]) for i in range(step)]
    return f32(partial[0] * f32(1 / 1280))


def sample(i, device):
    """One reproducible BF16 test, with the real physical layouts (no batching)."""
    import torch

    gen = torch.Generator(device=device).manual_seed(SEED + i)
    bf = torch.bfloat16

    def rnd(*shape, scale=1):
        return (torch.randn(shape, generator=gen, device=device) * scale).to(bf)

    x = rnd(1, 1280, 4, scale=(1, 0.003, 2**-15, 32, 1024)[i % 5]).transpose(1, 2)
    q, k = (rnd(1, 4, 32, 64).transpose(1, 2) for _ in range(2))
    angle = rnd(1, 4, 32 if i % 2 else 64, scale=4).float()
    if i % 2:  # Also exercise deliberately different halves on the other trials.
        angle = torch.cat((angle, angle), -1)
    if i == 0:
        x[0, 0].zero_()
        x[0, 1].fill_(1)
        x[0, 1, 0] = 4096
        q[0, 0, 0].zero_()
        k[0, 0, 0].fill_(-0.0)
        angle[0, 0].zero_()
    if i < 8 and i % 2 == 0:
        # Enumerate all 65,280 finite BF16 bit patterns with unit multiplier.
        code = (torch.arange(20480, device=device, dtype=torch.int32) + i // 2 * 20480) % 65280
        bits = torch.where(code < 32640, code, code - 32640 - 32768).to(torch.int16)
        gate = bits.view(bf).view(1, 4, 5120)
        up = torch.ones_like(gate)
    else:
        gate = rnd(1, 4, 5120, scale=(1, 4, 32)[i % 3])
        up = rnd(1, 4, 5120)
    return dict(x=x, gain=torch.nn.Parameter(rnd(1280)), q=q, k=k,
                cos=angle.cos().to(bf), sin=angle.sin().to(bf), gate=gate, up=up)


def reference(data):
    """Pinned HF eager equations; let torch choose its real-shaped CUDA mean."""
    import torch

    x = data["x"].float()
    mean = x.pow(2).mean(-1, keepdim=True)
    inv = torch.rsqrt(mean + 1.0e-5)
    rms = data["gain"] * (x * inv).to(torch.bfloat16)

    def rotate(v):
        other = torch.cat((-v[..., 32:], v[..., :32]), -1)
        return (v * data["cos"][:, None]) + (other * data["sin"][:, None])

    gate = torch.nn.functional.silu(data["gate"]) * data["up"]
    return dict(rms=rms, q=rotate(data["q"]), k=rotate(data["k"]), gate=gate), torch.stack(
        (mean.flatten(), inv.flatten())
    )


def apply(op, data):
    y = op.rms(data["x"], data["gain"])
    q, k = op.rope(data["q"], data["k"], data["cos"], data["sin"])
    return dict(rms=y, q=q, k=k, gate=op.gate(data["gate"], data["up"]))


def bits(t):
    import torch

    return t.view({torch.bfloat16: torch.int16, torch.float32: torch.int32}[t.dtype])


def exact(name, got, ref):
    import torch

    def layout(t):
        return t.device, t.dtype, tuple(t.shape), t.stride()

    if layout(got) != layout(ref):
        raise AssertionError(f"{name}: {layout(got)} != {layout(ref)}")
    bad = (bits(got) != bits(ref)) | ~torch.isfinite(got)
    if bad.any().item():
        idx = tuple(bad.nonzero()[0].tolist())
        mask = (1 << (8 * got.element_size())) - 1
        a, b = (int(bits(t)[idx]) & mask for t in (got, ref))
        raise AssertionError(f"{name}: {bad.sum().item()} bad; first {idx} got {a:#x}, expected {b:#x}")


def outputs(phase, got, ref, inputs):
    occupied = {t.untyped_storage().data_ptr() for t in inputs.values()}
    for name, want in ref.items():
        t = got[name]
        p = t.untyped_storage().data_ptr()
        if p in occupied:
            raise AssertionError(f"{phase} {name}: output storage alias")
        occupied.add(p)
        exact(f"{phase} {name}", t, want)


def rejected(op, data):
    import torch

    bad = {
        "contiguous x": lambda: op.rms(data["x"].contiguous(), data["gain"]),
        "CPU gain": lambda: op.rms(data["x"], torch.empty(1280, dtype=torch.bfloat16)),
        "contiguous q": lambda: op.rope(data["q"].contiguous(), data["k"], data["cos"], data["sin"]),
        "half table": lambda: op.rope(data["q"], data["k"], data["cos"][..., :32], data["sin"]),
        "FP32 up": lambda: op.gate(data["gate"], data["up"].float()),
        "wrong rank": lambda: op.gate(data["gate"][0], data["up"]),
    }
    for label, call in bad.items():
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("accepted " + label)
    with torch.inference_mode(False):
        try:
            op.rms(data["x"], data["gain"])
        except ValueError:
            return [*bad, "outside inference_mode"]
    raise AssertionError("accepted an autograd-enabled call")


def diagnose(path, doc, **groups):
    """Only synthetic tensors. Keep raw signed integer views, not pickled objects."""
    import numpy as np

    raw = {f"{g}_{k}": bits(t).cpu().numpy() for g, tensors in groups.items() for k, t in tensors.items()}
    with path.open("xb") as f:
        np.savez(f, **raw)
    doc["diagnostic"] = dict(file=path.name, sha256=digest(path),
                             scheduled_means=[scheduled_mean(row) for row in groups["input"]["x"][0].tolist()])


def run(doc):
    import torch

    op = Ops()
    doc.update(build=op.info(), revision=revision(), verifier_sha256=digest(Path(__file__)))
    static = sample(9, "cuda")
    doc["negative_controls"] = rejected(op, static)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            apply(op, static)
    side.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        captured = apply(op, static)

    # Replaying poisoned destinations with changing inputs checks more than a
    # successful capture. The direct calls also run on a non-default stream.
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in range(doc["trials"]):
            data = sample(i, "cuda")
            expected, stats = reference(data)
            for name, t in data.items():
                static[name].copy_(t)
            actual = apply(op, data)
            probe, observed = op._native._rms_stats(data["x"], data["gain"])
            # Check the direct inputs before replay gets a chance to make the
            # same erroneous write to the second copy.
            changed = [k for k in data if not torch.equal(bits(data[k]), bits(static[k]))]
            for t in captured.values():
                t.fill_(float("nan"))
            graph.replay()
            try:
                if changed:
                    raise AssertionError(f"direct input mutation: {changed}")
                outputs("direct", actual, expected, data)
                exact("RMS diagnostic", probe, expected["rms"])
                exact("FP32 mean and rsqrt", observed, stats)
                outputs("replay", captured, expected, static)
                for name, t in data.items():
                    exact("replay input " + name, static[name], t)
            except AssertionError:
                try:
                    diagnose(RUN / "audio-ops-failure.npz", doc, input=data, static=static,
                             direct=actual, replay=captured, expected=expected,
                             rms=dict(probe=probe, observed=observed, reference=stats))
                except Exception as exc:
                    doc["diagnostic_error"] = str(exc)
                raise
            doc["checked"] += 1
    torch.cuda.synchronize()
    doc.update(graph_replays=doc["checked"], finite_gate_codes=65280,
               bf16_per_direct_or_replay={name: t.numel() for name, t in expected.items()},
               peak_allocated_bytes=torch.cuda.max_memory_allocated())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=TRIALS)
    args = parser.parse_args()
    if args.trials < 8:
        parser.error("need at least 8 trials for the finite SiLU sweep and varied replays")
    path = RUN / "audio-ops.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=False)
    doc = dict(status="INCOMPLETE", trials=args.trials, checked=0, seed_start=SEED,
               scope="synthetic 4-row BF16 exact direct + graph; direct FP32 RMS probes; no timing or model")
    save(path, doc)
    try:
        import torch

        with torch.inference_mode():
            run(doc)
    except Exception as exc:
        save(path, dict(doc, status="FAIL", error=f"{type(exc).__name__}: {exc}"))
        raise
    save(path, dict(doc, status="PASS"))
    print(path, doc["checked"], "exact direct + replay trials", doc["build"]["binary_sha256"])


if __name__ == "__main__":
    main()
