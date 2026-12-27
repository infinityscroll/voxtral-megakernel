"""Production-shape memory and graph dynamic-state smoke. No real-model claim."""

import torch
from vox.runtime import B, D, Q, K, F, L, V, R, MODES, Native, configure
from vox.assets import identity, save, RUN


@torch.inference_mode()
def main():
    configure()
    torch.manual_seed(2602)

    def random(*shape):
        return torch.empty(shape, device="cuda", dtype=B).normal_(0, 0.003)

    weights = (
        random(V, D),
        random(L, D * (2 * Q + 2 * K + 3 * F)),
        torch.ones(3 * L + 1, D, device="cuda", dtype=B),
        random(131072, R),
    )
    base = Native(weights)
    info = base.plan.info()
    report = dict(
        **identity(),
        scope="synthetic BF16 dynamic-state test; not model latency",
        hardware=info,
        runs=[]
    )
    audio = random(4, D)
    truth = None
    for factor in sorted({1, info["active_per_sm"]}):
        engine = Native(weights, factor)
        for graph in ("graph", "graph-layer") + engine.extra:
            engine.capture(graph)
        for name in ("full", "layerwise", "graph", "graph-layer") + engine.extra:
            engine.kv.fill_(torch.nan)
            engine.set_cursor(1, 0)
            raw = []
            for pos in range(4):
                engine.stage(audio[pos])
                engine.step(name, pos)
                if int(engine.ctrl[1]) != pos + 1 or int(engine.ctrl[0]) != int(engine.logits.argmax()):
                    raise ValueError("stale graph inputs or wrong greedy result")
                raw.append(engine.logits.clone())
            if (
                any(not engine.kv_row(j).isfinite().all() for j in range(4))
                or int(engine.kv.isnan().sum()) != engine.kv.numel() - 4 * L * 2 * K
            ):
                raise ValueError("invalid KV writes")
            got = torch.stack(raw)
            if not got.isfinite().all() or torch.equal(got[0], got[1]):
                raise ValueError("degenerate logits")
            rows = torch.stack([engine.kv_row(j) for j in range(4)])
            if truth is None:
                truth = (got, rows)
            if not torch.equal(got, truth[0]) or not torch.equal(rows, truth[1]):
                raise ValueError("full/partial/graph mismatch")
            # p wraps; only the current physical slot may change. Synthetic prefix.
            engine.kv.zero_()
            engine.set_cursor(11, 8193)
            engine.step(name, 8193)
            if int(engine.ctrl[1]) != 8194 or any(
                v.count_nonzero() != v[:, engine.slot(j, 1)].count_nonzero()
                or not v[:, engine.slot(j, 1)].count_nonzero()
                for j, v in enumerate(engine.planes())
            ):
                raise ValueError("ring mismatch")
            print(factor, name, "PASS", flush=True)
            report["runs"].append(dict(factor=factor, mode=name, positions=[0, 1, 2, 3, 8193]))
    # Two request-owned workspaces on independent non-default streams. Only
    # read results after both have finished. The device may serialize the grids.
    a, b = base, engine
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    torch.cuda.synchronize()
    for inst, stream, k in ((a, s1, 0), (b, s2, 1)):
        with torch.cuda.stream(stream):
            inst.set_cursor(1, 0)
            inst.stage(audio[k])
            inst.step("full", 0)
    s1.synchronize()
    s2.synchronize()
    if (
        not torch.equal(a.logits, truth[0][0])
        or torch.equal(a.logits, b.logits)
        or not torch.equal(a.kv_row(0), truth[1][0])
    ):
        raise ValueError("independent stream data")
    a.set_cursor(1, 0)
    a.stage(audio[1])
    a.step("layerwise", 0)
    if not torch.equal(a.logits, b.logits) or not torch.equal(a.kv_row(0), b.kv_row(0)):
        raise ValueError("request reset")
    rejected = []
    for name, wrong in [
        ("host", torch.empty(D, dtype=B)),
        ("dtype", audio[0].float()),
        ("stride", random(D, 2)[:, 0]),
        ("alias", weights[0][0]),
        ("bytes", random(D + 1)[1:]),
        ("width", random(D - 1)),
    ]:
        args = list(a.args)
        args[4] = wrong
        try:
            a.plan.launch(tuple(args), 0, 1)
        except ValueError:
            rejected.append(name)
        else:
            raise ValueError("invalid binding input accepted: " + name)
    for p in (-1, 131072):
        try:
            a.plan.launch(a.args, 0, p)
        except ValueError:
            rejected.append("position " + str(p))
        else:
            raise ValueError("invalid position accepted")
    # Synthetic weights only. All zero activations give a 131072-way tie.
    weights[0].zero_()
    a.audio.zero_()
    a.set_cursor(5, 0)
    a.step("full", 0)
    if a.logits.count_nonzero() or int(a.ctrl[0]) != 0:
        raise ValueError("tie-breaking")
    save(
        RUN / "device-smoke.json",
        dict(**report, status="PASS", two_streams=True, reset=True, tied_id=0, rejections=rejected),
    )


if __name__ == "__main__":
    main()
