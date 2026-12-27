"""Post-hoc position analysis. Never select the evaluated configuration here."""

from statistics import mean, median

from .evidence import ARMS, STUDY, lines, require
from .figures import SVG, RUST, TEAL, INK, GREY


def summarize(folder):
    events = [x for x in lines(folder / "decoder/events.jsonl") if x["bucket"] == "short"]
    samples = {name: [r["ms"] for r in events if r["mode"] == name] for name in ARMS}
    require(
        all(len(v) == 20 and all(len(row) == 100 for row in v) for v in samples.values()),
        "incomplete short blocks",
    )
    sums = {name: list(map(sum, group)) for name, group in samples.items()}
    ticks = {name: [median(values) for values in zip(*group)] for name, group in samples.items()}
    gains = [1000 * (y - x) for x, y in zip(ticks["full"], ticks["graph"])]
    return dict(
        start=STUDY["buckets"]["short"],
        tick_medians=ticks,
        saving_us=gains,
        positions_won=sum(x > 0 for x in gains),
        blocks_won_on_median=sum(
            median(a) < median(b) for a, b in zip(samples["full"], samples["graph"])
        ),
        blocks_won_on_total=sum(a < b for a, b in zip(sums["full"], sums["graph"])),
        median_total_ms={k: median(v) for k, v in sums.items()},
        mean_total_ms={k: mean(v) for k, v in sums.items()},
    )


def render(data):
    title = "The median step and the sum of 100 steps disagree"
    subtitle = "Each point subtracts single-launch time from the ordinary 159-node CUDA Graph time. Median of 20 paired runs at each position."
    s = SVG(1120, 577, title, subtitle)
    s.text(
        42,
        36,
        "VOXTRAL MINI 4B REALTIME 2602    /    BF16    /    BATCH ONE    /    RTX PRO 6000 BLACKWELL SERVER EDITION",
        16,
        colour=GREY,
        weight=600,
    )
    s.text(42, 82, title, 36, serif=True)
    s.text(
        42,
        116,
        "Short-context replay: difference of per-position medians, 20 event timings per engine and position. No smoothing.",
        18,
        colour=GREY,
    )
    s.line(42, 139, 1078, 139, INK, 1.3)
    s.text(42, 173, "159-node graph minus single launch (µs per cached step)", 18, weight=600)
    x = lambda p: 103 + (p - 39) * 9.73
    y = lambda d: 293 - 0.59 * d
    for d in (-200, -100, 0, 100):
        s.line(97, y(d), 1078, y(d), INK if d == 0 else "#ccd4d0", 1.6 if not d else 1)
        s.text(85, y(d) + 6, d, 16, align="end", colour=GREY)
    s.text(953, 218, "One launch faster", 16, align="end", colour=TEAL, weight=600)
    s.text(120, 412, "Graph faster", 16, colour=RUST, weight=600)
    s.line(x(127.5), 195, x(127.5), 438, GREY, 1.3, "4 5")
    for i, val in enumerate(data["saving_us"]):
        px = x(i + data["start"])
        colour = TEAL if val > 0 else RUST
        s.line(px, y(0), px, y(val), colour, 1.3)
        s.dot(px, y(val), 3.1, colour)
    for p in [39, 48, 64, 80, 96, 112, 128, 138]:
        s.text(x(p), 463, p, 16, align="middle", colour=GREY)
    s.text(566, 492, "Absolute text position consumed (39–138)", 18, align="middle", weight=600)
    s.line(42, 508, 1078, 508)
    s.text(
        42,
        536,
        "The dashed line marks the switch from local to separate attention scores. The alternating cost depends on key length (position + 1).",
        16,
        colour=GREY,
    )
    s.text(
        42,
        559,
        "Each 100-tick sum excludes restoration, the encoder and stop readback. This is a post-hoc diagnostic, not the primary decision rule.",
        16,
        colour=GREY,
    )
    return s.output()


def note(r):
    return f"""### Why the file result need not follow the median

![All short-context positions, including losses](positions.svg)

A post-hoc check of the same recorded short tape shows a reversal even **without** file I/O. `full` won the block median {r['blocks_won_on_median']}/20 times against the 159-node graph, but the sum of the 100 event spans **{r['blocks_won_on_total']}/20** times. The median of those sums was {r['median_total_ms']['full']:.3f} ms for `full` vs {r['median_total_ms']['graph']:.3f} ms for the graph. Only {r['positions_won']}/100 individual positions had a lower median for `full`. Some losses were larger than the usual win.

In the recorded PRO 6000 experiment the expensive alternating positions coincide with a strided dot-product order for odd key counts and the repeated short-attention calculation in each output tile. At position 128 the cooperative kernel changes from local to shared global scores. These observations suggest where to test a different schedule. They do **not** partition the end-to-end difference into causes. The per-file controller also does real host checks and transfers that are absent from the isolated timer. The first evaluation was frozen before this analysis; a new speed claim would require new speakers."""
