"""Descriptive follow-up: did the short-tape sum and alternating delays change?"""

import argparse
import math
from statistics import median

from vox.assets import ROOT, load
from vox.stream import quantiles
from . import figures, positions
from .evidence import decoder, lines, qualification, require
from .retest_metrics import selection


def host(folder, source):
    """Check a derived NVTX table against its published capture identity."""
    p = load(folder / "control-inventory.json")
    for key in ("device", "revision", "clip", "binary_sha256"):
        require(source[key] == p[key], "different submission trace")
    require(set(source["modes"]) == set(p["modes"]), "incomplete host records")
    for mode, record in source["modes"].items():
        v = record["samples_us"]
        require(record["trace_sha256"] == p["modes"][mode]["sqlite_sha256"], "changed SQL input")
        require(len(v) == len(p["positions"]) and all(0 < x < math.inf for x in v), "bad span")
        require(
            median(v) == record["median_us"] and quantiles(v) == record["nearest_rank_us"],
            "bad quantiles",
        )
    return {k: r["median_us"] for k, r in source["modes"].items()}


def compare():
    root = ROOT / "results"
    result = []
    inputs = []
    for directory, name in [("pro", "original"), ("retest", "retest")]:
        folder = root / directory
        meta, _ = qualification(folder)
        # Validate controls, seeds, coverage and raw event pairs before aggregation.
        decoder(folder, meta)
        rows = lines(folder / "decoder/events.jsonl")
        inputs.append(
            [
                (x["block"], x["order"], x["mode"], x["start"], x["controlled_ids"])
                for x in rows
                if x["bucket"] == "short"
            ]
        )
        timings = positions.summarize(folder)
        timings["host"] = host(folder, load(root / "diagnostic" / (name + "-host.json")))
        timings["binary"] = meta["binary_sha256"]
        result.append(timings)
    chosen = selection(root / "retest")
    require(
        chosen["selected"] == "vector" and result[1]["binary"] == chosen["binaries"]["vector"]["sha256"],
        "wrong tested policy",
    )
    require(inputs[0] == inputs[1], "different short replay")
    return result


def figure(result):
    g = figures
    title = "Where did the short decoder lose time?"
    s = g.SVG(
        1120,
        735,
        title,
        "Each point is the difference between two median GPU event durations at one fixed text position. Both panels use the same axes and inputs.",
    )
    s.text(
        42,
        36,
        "VOXTRAL MINI 4B REALTIME 2602    /    BF16    /    BATCH ONE    /    RTX PRO 6000 BLACKWELL SERVER EDITION",
        16,
        colour=g.GREY,
        weight=600,
    )
    s.text(42, 83, title, 36, serif=True)
    s.text(
        42,
        118,
        "159-node CUDA Graph minus one launch, µs per cached step. Positive means one launch was faster.",
        19,
    )
    s.line(42, 143, 1078, 143, g.INK, 1.3)
    values = [v for r in result for v in r["saving_us"]]
    step = max(25, 25 * math.ceil((max(0, max(values)) - min(0, min(values))) / 100))
    top = step * max(1, math.ceil(max(values) / step))
    bottom = step * min(-1, math.floor(min(values) / step))
    x = lambda p: 97 + (p - 39) * 9.84
    for i, r in enumerate(result):
        dy = 225 * i
        s.text(43, 178 + dy, ("First binary", "Retest: transpose + vector reads")[i], 20, weight=600)
        s.text(
            1077,
            178 + dy,
            f"One launch faster at {r['positions_won']}/100 positions  ·  {r['blocks_won_on_total']}/20 block sums",
            17,
            align="end",
            colour=g.GREY,
        )
        y = lambda v: 201 + dy + 152 * (top - v) / (top - bottom)
        for v in range(bottom, top + 1, step):
            s.line(91, y(v), 1077, y(v), g.INK if not v else g.RULE, 1.4 if not v else 1)
            s.text(78, y(v) + 6, v, 16, align="end", colour=g.GREY)
        s.line(x(127.5), y(top), x(127.5), y(bottom), g.GREY, 1.5, "5 4")
        for p, v in enumerate(r["saving_us"], 39):
            colour = g.TEAL if v > 0 else g.RUST
            s.line(x(p), y(0), x(p), y(v), colour, 1.5)
            s.dot(x(p), y(v), 3, colour)
    for p in [39, 48, 64, 80, 96, 112, 128, 138]:
        s.text(x(p), 608, p, 16, align="middle", colour=g.GREY)
    s.text(
        565,
        638,
        "Absolute position of the consumed token (key count = position + 1)",
        18,
        weight=600,
        align="middle",
    )
    s.line(42, 656, 1078, 656)
    s.text(
        42,
        686,
        "Difference of medians from 20 timed replays per engine and position, no smoothing. The dashed line ends local scoring.",
        16,
        colour=g.GREY,
    )
    s.text(
        42,
        711,
        "Each panel compares engines within one run of the same teacher-forced tape. No audio encoder, staging or ID readback.",
        16,
        colour=g.GREY,
    )
    return s.output()


def text(result):
    out = [
        """# Short attention: test the sum, not just the median

The [first study](report.md) found a timing reversal at short contexts. The [file retest](file-retest.md) changed the kernel and host binding together. The diagnostic below asks whether a specific symptom persisted. Both panels use the same advancing teacher tape on one RTX PRO 6000 Blackwell Server Edition. They are **not** times from the two different file cohorts. The five-arm decoder replay did not include the compact graph or old binary alongside the new one; both appear in the seven-arm file comparison.

![Per-position time saved against the 159-node graph](short-attention.svg)

## How costly were consecutive steps?

Each run paired the two schedules in 20 blocks of 100 advancing steps, starting at 39. A block win uses a strict inequality. The sum is the sum of 100 GPU event durations, not the wall time to process a file. The final column is the median of the per-position differences at the 42 strided positions with odd key counts 45, 47, …, 127. Positive means one launch was faster. These are exploratory summaries, not new selection criteria.

| Run | Median wins | Sum wins | Median 100-step sum: one launch | 159-node graph | Strided position saving |
|---|---:|---:|---:|---:|---:|"""
    ]
    for label, r in zip(["Original", "Retest"], result):
        odd = [v for p, v in enumerate(r["saving_us"], r["start"]) if 44 < p + 1 <= 128 and (p + 1) % 2]
        require(len(odd) == 42, "wrong short interval")
        sums = r["median_total_ms"]
        out.append(
            f"| {label} | {r['blocks_won_on_median']}/20 | {r['blocks_won_on_total']}/20 | {sums['full']:.3f} ms | {sums['graph']:.3f} ms | {median(odd):+.2f} µs |"
        )
    out.append(
        """
For those keys, the original schedule passed 16 partials through 16 ordered shuffles per score. The retest writes partials to **17-float shared rows** and assigns one thread per key to read and add the 16 terms in the same order. The padding separates bank addresses. This uses spare space above the live scores and one CTA barrier, not a second launch. Contiguous dots request eight BF16 elements per 128-bit vector load. The [CUDA source](../cuda/attention.cuh) preserves the observed association and rounding. The two runs had different binaries and were not interleaved. These data cannot separate the effects of compiler code generation, frequency, the transpose or the packed reads.

## What about CPU submission?

Median duration of 48 **instrumented CPU** `vox.step.p` ranges per arm, positions 39–86 on one speech clip. Units: microseconds. Nsight instrumentation can affect this interval. It includes dispatch and checks for a direct call, not completion of the GPU work. Do **not** add it to the CUDA event times or subtract it from file latency.

| Run | One launch | 26 calls | 26-node graph | 159-node graph | 133-node graph |
|---|---:|---:|---:|---:|---:|"""
    )
    for label, r in zip(["Original", "Retest"], result):
        v = r["host"]
        row = " | ".join(
            f"{v[k]:.3f}" if k in v else "not run"
            for k in ("full", "layerwise", "graph-layer", "graph", "graph-compact")
        )
        out.append(f"| {label} | {row} |")
    out.append(
        """
The retest kept the tensor validation but performed it through the native PyTorch metadata interface. Graphs still replay already-validated, fixed storage. [Per-range data](../results/diagnostic/) are bound to the corresponding [trace inventories](trace.md). To reproduce from the private profiles, use `python3 -B -m bench.submit <trace-directory> <matching-results-directory>` for each binary. To rebuild these diagnostics from the shipped summaries and event records, run `python3 -B -m bench.short_replay --check`."""
    )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    records = compare()
    for ext, value in [("md", text(records)), ("svg", figure(records))]:
        path = ROOT / "docs" / ("short-attention." + ext)
        if args.check:
            require(path.read_text() == value, "stale " + path.name)
        else:
            path.write_text(value)
    print("short-tape block sum wins vs 159-node graph:", [r["blocks_won_on_total"] for r in records])
