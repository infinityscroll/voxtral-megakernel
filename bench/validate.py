"""Real-checkpoint qualification. An unmatched ID or a missed numerical bound fails closed."""

import argparse
import math
import torch

from vox.contract import REAL, DELAY, prompt
from vox.assets import RUN, ROOT, identity, save, cases, load, digest
from vox.runtime import (
    Study,
    Native,
    MODES,
    W,
    K,
    L,
    V,
    D,
    R,
    CACHED,
    B,
    encode,
    prefill,
    reference,
    time_vector,
    pack,
    details,
    permute_matrix,
    permute_head,
)

NATIVE = MODES[1:]


def error(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or b.dtype != B:
        raise ValueError("unexpected dtype/shape")
    delta = a.float() - b.float()
    if not bool(torch.isfinite(delta).all()):
        raise FloatingPointError("nonfinite")
    rows = 1 if b.ndim == 1 else b.shape[0]
    rel = torch.linalg.vector_norm(delta.view(rows, -1), dim=-1) / torch.linalg.vector_norm(
        b.float().reshape(rows, -1), dim=-1
    ).clamp_min(1.0e-6)
    return dict(
        max_abs=delta.abs().max().item(),
        worst_flat=int(delta.abs().argmax()),
        rel_l2=rel.max().item(),
        worst_row=int(rel.argmax()),
        rmse=delta.square().mean().sqrt().item(),
    )


def bitwise(x, y):
    return x.shape == y.shape and torch.equal(x.view(torch.int16), y.view(torch.int16))


def last_rows(cache):
    return torch.stack(
        [v[0, :, -1, :].reshape(-1) for layer in cache.layers for v in (layer.keys, layer.values)]
    ).view(L, 2, K)


def tapped(model, audio, token, tc, cache):
    saved = []

    def observe(_, inputs, out):
        saved.append(out[0, -1].clone())

    hooks = [layer.register_forward_hook(observe) for layer in model.model.language_model.layers]
    try:
        result = reference(model, torch.tensor([[token]], device="cuda"), audio[None, None], tc, cache)
        return result, torch.stack(saved), last_rows(result.cache)
    finally:
        for handle in hooks:
            handle.remove()


def measure(p, ref, tap, kv, engine, mode):
    if int(engine.ctrl[1]) != p + 1:
        raise AssertionError("device position failed to advance")
    top = ref.logits.float().topk(2).values
    row = engine.kv_row(p % W)
    stats = dict(
        p=p,
        mode=mode,
        logits=error(engine.logits, ref.logits),
        hidden=error(engine.tap, tap),
        kv=error(row, kv),
        key=error(row[:, 0], kv[:, 0]),
        value=error(row[:, 1], kv[:, 1]),
        selected=int(engine.ctrl[0]),
        teacher=int(ref.logits.argmax()),
        margin=(top[0] - top[1]).item(),
    )
    if stats["selected"] != int(engine.logits.argmax()):
        raise AssertionError("wrong device greedy ID")
    failures = [k for k in ["hidden", "kv", "key", "value", "logits"] if stats[k]["rel_l2"] > 0.02]
    if stats["logits"]["max_abs"] > 0.5:
        failures.append("logit max")
    if stats["selected"] != stats["teacher"]:
        failures.append("argmax")
    stats["failed"] = failures
    return stats


def check_state(p, token, audio, stock, tc, tapped_engine, release, weights, out):
    # Snapshot the teacher inputs before its append operation.
    tap = tapped_engine
    tap.kv.fill_(torch.nan)
    if p:
        tap.start(stock.cache, token, p)
    else:
        tap.set_cursor(token, 0)
    saved = tap.kv.clone()
    expected, hidden, kv = tapped(out["model"], audio, token, tc, stock.cache if p else None)
    tap.stage(audio)
    baseline = None
    for mode in ("full", "layerwise", "graph-layer", "graph") + tap.extra:
        tap.kv.copy_(saved)
        tap.set_cursor(token, p)
        tap.step(mode, p)
        slot = p % W
        for plane, (actual, wanted) in enumerate(zip(tap.planes(), tap.planes(saved))):
            pos = tap.slot(plane, slot)
            for sl in (slice(None, pos), slice(pos + 1, None)):
                if not bitwise(actual[:, sl], wanted[:, sl]):
                    raise AssertionError(f"changed an old/future row: {mode} {p}")
        stats = measure(p, expected, hidden, kv, tap, mode)
        current = (tap.logits, tap.tap, tap.kv_row(slot))
        if baseline is None:
            baseline = [v.clone() for v in current]
        elif not all(bitwise(a, b) for a, b in zip(baseline, current)):
            raise AssertionError(f"partition mismatch {p} {mode}")
        release.kv.copy_(saved)
        release.set_cursor(token, p)
        release.stage(audio)
        release.step(mode, p)
        if not (
            bitwise(release.logits, tap.logits)
            and bitwise(release.kv, tap.kv)
            and torch.equal(release.ctrl, tap.ctrl)
        ):
            raise AssertionError(f"debug/release mismatch {p} {mode}")
        out["records"].append(stats)
    return expected


def cyclic_source(clip, ids, start, count, delay=DELAY):
    # Synthetic continuation: ordinary speech-conditioned rows and teacher IDs,
    # repeated after the recording runs out. Absolute positions never cycle.
    prefix = prompt(delay)
    usable = ids[:-1] if ids and ids[-1] == 2 else ids
    if not usable:
        raise ValueError("need at least one nonterminal decision")
    tokens = [
        prefix[p] if p < len(prefix) else usable[(p - len(prefix)) % len(usable)]
        for p in range(start, start + count)
    ]
    index = torch.arange(start, start + count, device=clip.device) % clip.size(1)
    return torch.tensor([tokens], device=clip.device, dtype=torch.long), clip.index_select(1, index)


def fill(model, clip, ids, stop, tc, delay=DELAY, begin=0, state=None):
    while begin < stop:
        n = min(256, stop - begin)
        tokens, rows = cyclic_source(clip, ids, begin, n, delay)
        state = reference(model, tokens, rows, tc, None if state is None else state.cache)
        begin += n
    return state


def pack_check(study):
    model = study.model
    table, mat, gain, rope = study.weights
    if study.native.plan.info().get("partial_head") == 2:
        table = permute_head(table, inverse=True)
    if not bitwise(table, model.lm_head.weight):
        raise AssertionError("tied table layout")
    for i, layer in enumerate(model.model.language_model.layers):
        a, f = layer.self_attn, layer.mlp
        blocks = (a.q_proj, a.k_proj, a.v_proj, a.o_proj, f.gate_proj, f.up_proj, f.down_proj)
        idx = 0
        for proj in blocks:
            size = proj.weight.numel()
            back = mat[i, idx : idx + size].view_as(proj.weight)
            if study.native.plan.info().get("matrix_packets"):
                back = permute_matrix(back, inverse=True)
            if not bitwise(back, proj.weight):
                raise AssertionError("matrix packing")
            idx += size
        if not bitwise(gain[3 * i + 2], (1 + layer.ada_rms_norm(study.t_cond))[0]):
            raise AssertionError("delay packing")
    positions = torch.tensor([[39, 8191, 8192, 16384, 131071]], device="cuda")
    c, s = model.model.language_model.rotary_emb(gain, positions)
    if not bitwise(rope[positions[0]], torch.cat([c[0, :, :64], s[0, :, :64]], -1)):
        raise AssertionError("rotary packing")


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--factor", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    file = RUN / ("smoke.json" if args.smoke else "correctness.json")
    if file.exists():
        raise FileExistsError(file)
    study = Study(args.factor)
    if study.native.plan.info().get("phases"):
        raise RuntimeError("diagnostic binary is not eligible")
    pack_check(study)
    study.capture()
    details(study)
    out = dict(
        **identity(),
        factor=args.factor,
        status="INCOMPLETE",
        records=[],
        chain=[],
        greedy={},
        failures=[],
        audio_manifest=digest(ROOT / "manifests/audio.json"),
        gates={"max_rel_l2": 0.02, "max_logit_abs": 0.5, "ids_exact": True},
    )
    save(file, out)
    tap = Native(study.weights, args.factor, True)
    for m in ("graph", "graph-layer") + tap.extra:
        tap.capture(m)
    tuning = list(cases("debug"))
    row, path = tuning[0]
    x = encode(study.model, study.processor, path)
    state = prefill(study.model, x, study.t_cond)
    arg = int(state.logits.argmax())
    check_state(
        39,
        arg,
        x[0, 39],
        state,
        study.t_cond,
        tap,
        study.native,
        study.weights,
        dict(model=study.model, records=out["records"]),
    )
    for r in out["records"]:
        if r["failed"]:
            out["failures"].append([r["p"], r["mode"], r["failed"]])
    print("first real step", out["records"][0], flush=True)
    save(file, out)
    for row, path in tuning[: 1 if args.smoke else 2]:
        x = encode(study.model, study.processor, path)
        audio = []
        for mode in MODES + study.native.extra:
            text = study.run(mode, projected=x)
            audio.append(text)
            print(row["id"], mode, text["cached_steps"], text["text"][:180], flush=True)
            if text["ids"] != audio[0]["ids"]:
                a, b = audio[0]["ids"], text["ids"]
                idx = next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), min(len(a), len(b)))
                out["failures"].append([row["id"], mode, "greedy ID", idx])
        out["greedy"][row["id"]] = audio
        save(file, out)
    if not args.smoke:
        row, path = tuning[-1]
        x = encode(study.model, study.processor, path)
        ids = out["greedy"][row["id"]][0]["ids"]
        # Each arm carries its own updated caches, not a teacher reset per tick.
        state = prefill(study.model, x, study.t_cond)
        tap.start(state.cache, int(state.logits.argmax()), CACHED)
        for p in range(CACHED, CACHED + 32):
            token = int(state.logits.argmax())
            if token == 2:
                raise AssertionError("insufficient nonterminal debug prefix")
            audio = x[0, p]
            tap.ctrl[0].fill_(token)
            tap.stage(audio)
            tap.step("full", p)
            state, h, kv = tapped(study.model, audio, token, study.t_cond, state.cache)
            stats = measure(p, state, h, kv, tap, "full")
            out["chain"].append(stats)
            if stats["failed"]:
                out["failures"].append(["chain", p, stats["failed"]])
        save(file, out)
        # Absolute-time regression at the ring boundary. All arms share the same
        # chronological BF16 prefix, including rows not produced by natural ASR.
        for delay in (6, 30):
            tc = time_vector(study.model, delay)
            if delay != 6:
                _, _, gain, _ = pack(study.model, delay)
                study.weights[2].copy_(gain)
            start = 0
            state = None
            for p in sorted(
                {
                    0,
                    len(prompt(delay)) - 1,
                    len(prompt(delay)),
                    127,
                    1023,
                    4095,
                    8190,
                    8191,
                    8192,
                    8193,
                    16383,
                    16384,
                    16385,
                    REAL.max_position - 2,
                    REAL.max_position - 1,
                }
            ):
                state = fill(study.model, x, ids, p, tc, delay, start, state)
                tokens, features = cyclic_source(x, ids, p, 1, delay)
                records = []
                state = check_state(
                    p,
                    int(tokens.item()),
                    features[0, 0],
                    state,
                    tc,
                    tap,
                    study.native,
                    study.weights,
                    dict(model=study.model, records=records),
                )
                for r in records:
                    r.update(delay=delay, forced=True)
                    if r["failed"]:
                        out["failures"].append(["ring", delay, p, r["mode"], r["failed"]])
                out["records"].extend(records)
                start = p + 1
                save(file, out)
                print("forced", delay, p, records[0]["failed"], flush=True)
        for mode in NATIVE + study.native.extra:
            for p in (-1, REAL.max_position, 0):
                try:
                    study.native.step(mode, p)
                except ValueError:
                    pass
                else:
                    raise AssertionError("accepted out-of-order or exhausted position")
        out["position_guard"] = "PASS"
    out["status"] = "FAIL" if out["failures"] else "PASS"
    save(file, out)
    if out["failures"]:
        raise SystemExit(f"{len(out['failures'])} real checks failed; see {file}")


if __name__ == "__main__":
    main()
