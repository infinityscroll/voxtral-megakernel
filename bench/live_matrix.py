"""Paired 2x2 development bursts. No reported time comes from a profiler."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import mean, median
import time

from vox.assets import ROOT, digest, identity, load, save
from vox.stream import quantiles
from bench.evidence import qualification, require, lines

SPEC = ROOT / "manifests/live-study.json"
STUDY = load(SPEC)
CELLS = STUDY["cells"]


def balance(arms, rows, seed=STUDY["seed"]):
    """Williams rows. Each full cycle balances first-order carry-over."""
    n = len(arms)
    if len(set(arms)) != n or n < 2 or rows < 1:
        raise ValueError("distinct arms and nonempty rows required")
    rng = random.Random(seed)
    shape = [0] + [(i + 1) // 2 if i % 2 else n - i // 2 for i in range(1, n)]
    result = []
    while len(result) < rows:
        order = list(arms)
        rng.shuffle(order)
        block = [[order[(j + i) % n] for j in shape] for i in range(n)]
        if n % 2:
            block += [row[::-1] for row in block]
        rng.shuffle(block)
        result += block
    result = result[:rows]
    # Also balance the 11 real transitions *between* the 12 four-cell rows.
    # The search depends only on the seed and labels, never on measured values.
    if n == 4 and rows == 12:

        def arrange(tail, edges, todo):
            if not todo:
                return []
            seen = set()
            for j, row in enumerate(todo):
                if tuple(row) in seen:
                    continue
                seen.add(tuple(row))
                edge = (tail, row[0])
                if tail == row[0] or edge in edges:
                    continue
                suffix = arrange(row[-1], edges | {edge}, todo[:j] + todo[j + 1 :])
                if suffix is not None:
                    return [row] + suffix

        result = arrange(None, set(), result)
        if result is None:
            raise ValueError("no balanced cross-block order for this seed")
    return result


def effects(ms, a, b, draws=STUDY["draws"]):
    """a is baseline. Preserve paired blocks, not pseudoreplicated ticks."""
    pairs = list(zip(ms[a], ms[b], strict=True))
    rng = random.Random(STUDY["seed"])

    def ratio(rows):
        x, y = zip(*rows)
        return median(y) / median(x)

    intervals = sorted(1 - ratio(rng.choices(pairs, k=len(pairs))) for _ in range(draws))
    point = ratio(pairs)
    return dict(
        baseline=a,
        candidate=b,
        reduction=1 - point,
        speedup=1 / point,
        paired_95=[intervals[math.ceil(draws * q) - 1] for q in (0.025, 0.975)],
        blocks_faster=sum(y < x for x, y in pairs),
    )


def summary(folder):
    m = load(folder / "plan.json")
    rows = lines(folder / "bursts.jsonl")
    require(m["protocol"] == digest(SPEC), "protocol changed")
    n = STUDY["burst_ticks"]
    arms = m["arms"]
    if m["plan"] == "cells":
        require(arms == CELLS, "different 2x2 cells")
    order = balance(arms, m["blocks"])
    require(order == m["order"] and len(rows) == len(order) * len(arms), "missing blocks")
    ms = {a: [] for a in arms}
    pooled = {a: [] for a in arms}
    fill = {a: [] for a in arms}
    steady = {a: [] for a in arms}
    carrier = Counter()
    for i, r in enumerate(rows):
        b, j = divmod(i, len(arms))
        a = order[b][j]
        name = r["arm"]
        require((b, j, a) == (r["block"], r["order"], name), "wrong predecessor order")
        if i:
            carrier[rows[i - 1]["arm"] + " -> " + name] += 1
        require(
            r["sha256"] == m["sha256"]
            and r["ids"] == m["ids"]
            and r["final_text"] == m["final_text"]
            and r["stop"] == m["stop"]
            and r["complete"],
            "input or generation changed",
        )
        times = r["service_ms"]
        require(len(times) == n and all(0 < x < math.inf for x in times), "bad event sample")
        if a.startswith("graph/"):
            require(
                r["audio"]["eager_fill_ticks"] == 149 and r["audio"]["replays"] == len(r["ids"]) - 150,
                "wrong steady graph replay coverage",
            )
        ms[a].append(mean(times))
        pooled[a] += times
        fill[a].append(mean(times[:149]))
        steady[a].append(mean(times[149:]))
    table = {
        a: dict(
            mean_ms=mean(pooled[a]),
            median_block_mean_ms=median(ms[a]),
            median_first149_ms=median(fill[a]),
            median_last51_ms=median(steady[a]),
            **quantiles(pooled[a]),
            block_mean_ms=ms[a],
        )
        for a in arms
    }
    edges = [(arms[0], a) for a in arms[1:]]
    if m["plan"] == "cells":
        a, b, c, d = CELLS
        edges = [(a, b), (c, d), (a, c), (b, d), (a, d)]
    return dict(
        **m,
        rows_sha256=digest(folder / "bursts.jsonl"),
        status="MEASURED" if m["blocks"] == STUDY["dev_blocks"] else "PILOT",
        timings=table,
        predecessors=carrier,
        effects=[effects(ms, a, b) for a, b in edges],
    )


def gate(proof, audio):
    meta, c = qualification(proof)
    require(dict(**identity(), factor=3) == meta, "different decoder build")
    require(c["capacity"]["file_policy"] == 3 and not c["capacity"]["phases"], "wrong preset")
    check = load(audio / "audio-graph.json")
    trace = load(audio / "audio-graph-trace.json")
    require(
        check["device"] == meta["device"]
        and check["revision"] == meta["revision"]
        and check["protocol_sha256"] == digest(SPEC)
        and check["status"] == trace["status"] == "PASS"
        and check["checked_continuations"] >= 352
        and check["encoder"]["replays"] >= 203
        and trace["graph_launches"] == 2
        and trace["kernel_nodes_per_replay"] > 1,
        "audio not qualified",
    )
    for ext, key in (("sqlite", "sqlite_sha256"), ("nsys-rep", "raw_sha256"), ("json", "log_sha256")):
        require(digest(audio / ("audio-graph-profiled." + ext)) == trace[key], "changed audio proof")
    return meta


def run(opts):
    import torch
    from vox.online import LiveTranscriber
    from bench.live_replay import Client, tape
    from bench.compare import telemetry

    meta = gate(opts.proof, opts.audio_proof)
    opts.out.mkdir(exist_ok=False, parents=True)
    arms = CELLS if opts.plan == "cells" else opts.arms
    order = balance(arms, opts.blocks)
    engine = LiveTranscriber(audio="eager", decoder="full", factor=3)
    data = tape(STUDY["burst_ticks"], engine.layout)

    def execute(arm):
        fields = arm.split("/")
        engine.audio, engine.mode = fields[:2]
        engine.frontend = fields[2] if len(fields) > 2 else "processor"
        require(engine._count == 0 and len(fields) in (2, 3), "invalid session lease or arm")
        c = Client(engine, "burst")
        s = c.session
        try:
            torch.cuda.synchronize()
            r = c.burst(data)
            torch.cuda.synchronize()
            if c.session.backend.native is not None:
                require(
                    s.backend.native.position == engine.layout.prefix + len(s.ids) - 1,
                    "stale text cursor",
                )
            keep = [
                (t["delivered_ns"] - t["begin_ns"]) / 1e6
                for t in r["ticks"]
                if t["index"] and not t["draining"]
            ]
            require(len(keep) == 200, "burst not complete")
            return dict(
                arm=arm,
                service_ms=keep,
                complete=r["complete"],
                ids=r["ids"],
                sha256=r["pcm_f32le_sha256"],
                stop=r["stop_reason"],
                final_text=r["final_text"],
                setup_ms=r["session_setup_ms"],
                prefill_ms=(r["ticks"][0]["delivered_ns"] - r["ticks"][0]["begin_ns"]) / 1e6,
                audio=r["audio"],
                decoder_capture_ms=r["decoder_capture_ms"],
                first_commit_ms=r["summary"]["first_commit_ms"],
                entire_feed_ms=(r["final_ns"] - r["origin_ns"]) / 1e6,
                peak_reserved=torch.cuda.max_memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(),
            )
        finally:
            c.close()

    ref = execute("eager/stock")
    m = dict(
        **meta,
        plan=opts.plan,
        arms=arms,
        order=order,
        blocks=opts.blocks,
        protocol=digest(SPEC),
        driver=digest(Path(__file__)),
        date=time.strftime("%Y-%m-%d", time.gmtime()),
        scope="cyclic development PCM. Tick service = available processor window to local callback including host ID. Separate setup, prefill and drain. No acoustic or paced inference.",
        **{k: ref[k] for k in ["sha256", "ids", "final_text", "stop"]},
    )
    save(opts.out / "plan.json", m)

    def checked(a):
        r = execute(a)
        if any(r[k] != ref[k] for k in ("ids", "final_text", "sha256", "stop")):
            save(opts.out / "failed.json", r)
            raise RuntimeError(f"{a}: failed exact stock comparison")
        return r

    for a in arms:
        checked(a)
    with (opts.out / "bursts.jsonl").open("x") as log:
        for b, row in enumerate(order):
            sample = telemetry()
            for j, a in enumerate(row):
                x = dict(block=b, order=j, telemetry=sample, **checked(a))
                log.write(json.dumps(x, allow_nan=False) + "\n")
                log.flush()
                print(b, j, a, round(mean(x["service_ms"]), 4), flush=True)
    result = summary(opts.out)
    save(opts.out / "summary.json", result)
    print("verified", {k: round(v["median_block_mean_ms"], 4) for k, v in result["timings"].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proof", type=Path)
    p.add_argument("--audio-proof", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=STUDY["dev_blocks"])
    p.add_argument("--plan", choices=["cells", "screen"], default="cells")
    p.add_argument("--arms", nargs="+")
    p.add_argument("--check", action="store_true")
    o = p.parse_args()
    if o.check:
        require(summary(o.out) == load(o.out / "summary.json"), "published summary changed")
        print("verified", o.out)
    else:
        if not o.proof or not o.audio_proof or (o.plan == "screen" and not o.arms):
            p.error("both proofs and any screen arms required")
        run(o)


if __name__ == "__main__":
    main()
