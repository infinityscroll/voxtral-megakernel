"""Self-contained SVGs. Numeric inputs are reconstructed from raw results first."""

from html import escape
import math
from statistics import median

from .evidence import STUDY, lines

INK = "#202922"
GREY = "#485650"
RULE = "#d2d8d3"
PAPER = "#fcfbf7"
TEAL = "#006d63"
RUST = "#a44122"
BLUE = "#415da1"


class SVG:
    def __init__(self, w, h, title, desc):
        self.body = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title caption">',
            f'<title id="title">{escape(title)}</title><desc id="caption">{escape(desc)}</desc>',
            f'<rect height="{h}" width="{w}" fill="{PAPER}"/>',
            '<g font-family="Helvetica Neue,Arial,sans-serif" style="font-variant-numeric:tabular-nums">',
        ]

    def text(self, x, y, value, size=17, *, colour=INK, weight=400, align="start", serif=False):
        family = ' font-family="Georgia,serif"' if serif else ""
        self.body.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{colour}" font-weight="{weight}" text-anchor="{align}"{family}>{escape(str(value))}</text>'
        )

    def line(self, x1, y1, x2, y2, colour=RULE, width=1, dash=""):
        dashes = f' stroke-dasharray="{dash}"' if dash else ""
        self.body.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{colour}" stroke-width="{width}"{dashes}/>'
        )

    def dot(self, x, y, r, colour=TEAL):
        self.body.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{colour}"/>')

    def output(self):
        return "\n".join(self.body + ["</g>", "</svg>", ""])


def decoder_svg(folder, data):
    d = data["decoder"]
    comp = d["paired"][d["selected"]]
    base = {"graph-layer": "26-kernel graph", "graph": "159-kernel graph"}[d["selected"]]
    fraction = 100 * (1 - comp["full_over_graph_median"])
    lo, hi = [100 * (1 - x) for x in comp["paired_percentile_95"][::-1]]
    title = (
        f"One launch vs the {base}: {fraction:.2f}% less time per step"
        if fraction > 0
        else f"One launch vs the {base}: {-fraction:.2f}% more time per step"
    )
    s = SVG(
        1120,
        540,
        title,
        "Paired medians of 100 CUDA-event times in each of twenty blocks per context. A point above zero favors the single cooperative launch.",
    )
    s.text(
        42,
        34,
        "VOXTRAL MINI 4B REALTIME 2602     /     BF16     /     BATCH ONE     /     RTX PRO 6000 BLACKWELL SERVER EDITION",
        16,
        weight=600,
        colour=GREY,
    )
    s.text(42, 83, title, 34, serif=True)
    s.text(
        42,
        116,
        f"Paired reduction 95% interval: {lo:.2f}% to {hi:.2f}%. Each dot compares the same 100 inputs; no smoothing.",
        19,
        colour=GREY,
    )
    s.line(42, 137, 1078, 137, INK, 1.3)
    s.text(42, 171, "Graph minus single-launch block median (µs per decoder step)", 18, weight=600)
    rows = lines(folder / "decoder/pairs.jsonl")
    diffs = {
        k: [1000 * (median(r["graph_ms"]) - median(r["full_ms"])) for r in rows if r["bucket"] == k]
        for k in STUDY["buckets"]
    }
    all_diffs = [v for values in diffs.values() for v in values]
    top = 10 * math.ceil(max(max(all_diffs) + 3, 1) / 10)
    low = 10 * math.floor(min(min(all_diffs) - 2, 0) / 10)

    def y(v):
        return 400 - 146 * (v - low) / (top - low)

    gap = max(10, math.ceil((top - low) / 60) * 10)
    for j, (k, values) in enumerate(diffs.items()):
        left = 78 + 345 * j
        first = STUDY["buckets"][k]
        label = ("Short", "Medium", "Full window")[j]
        s.text(left, 205, label, 19, weight=600)
        s.text(left, 231, f"Positions {first:,}–{first+99:,}", 17, colour=GREY)
        s.text(left + 304, 205, f"{median(values):+.1f} µs", 20, colour=TEAL, align="end", weight=600)
        for v in range(low, top + 1, gap):
            s.line(left, y(v), left + 304, y(v), GREY if v == 0 else RULE, 1.6 if v == 0 else 1)
            if j == 0:
                s.text(left - 12, y(v) + 6, str(v), 16, colour=GREY, align="end")
        for i, v in enumerate(values):
            x = left + 8 + 15.15 * i
            s.line(x, y(0), x, y(v), "#a1bcb3" if v >= 0 else "#dcae96", 1.4)
            s.dot(x, y(v), 4.5, TEAL if v >= 0 else RUST)
            if i in (0, 4, 9, 14, 19):
                s.text(x, 424, i + 1, 16, align="middle", colour=GREY)
    s.text(560, 453, "Randomized paired block within context", 18, align="middle", weight=600)
    s.line(42, 470, 1078, 470)
    s.text(
        42,
        496,
        "One cooperative grid computes 26 layers, cache updates, all 131,072 logits and greedy ID. Positive values favor one launch.",
        16,
        colour=GREY,
    )
    s.text(
        42,
        520,
        "60 paired blocks. Ratio statistic: median of paired latency ratios, with 10,000 within-context bootstrap resamples. No audio encoder.",
        16,
        colour=GREY,
    )
    return s.output()


def stream_svg(data):
    r = data["streams"]["arms"]
    selected = data["decoder"]["selected"]
    graph = {"graph": "159-node graph", "graph-layer": "26-node graph"}[selected]
    names = {
        "stock": "Stock eager",
        selected: graph,
        "layerwise": "26 launches",
        "full": "Single launch",
    }
    colours = {"stock": RUST, selected: BLUE, "layerwise": "#7b6a42", "full": TEAL}
    title = "Continuous audio: service latency and the 80 ms deadline"
    s = SVG(
        1120,
        627,
        title,
        "Per-minute p99 scheduled tick to greedy ID, including the streaming frontend and encoder. One continuous replay per arm. No smoothing.",
    )
    s.text(
        42,
        36,
        "VOXTRAL MINI 4B REALTIME 2602     /     BF16     /     BATCH ONE     /     RTX PRO 6000 BLACKWELL SERVER EDITION",
        16,
        weight=600,
        colour=GREY,
    )
    s.text(42, 85, title, 34, serif=True)
    s.text(
        42,
        119,
        "One 15-minute replay per arm. Each minute contains 750 consecutive speech ticks. The x-axis follows audio, not GPU time.",
        17,
        colour=GREY,
    )
    s.line(42, 139, 1078, 139, INK, 1.3)
    s.text(42, 173, "Scheduled tick to greedy ID, p99 (ms)", 19, weight=600)
    all_points = [x["tick_to_emit_ms"]["p99"] for n in names for x in r[n]["by_audio_minute"]]
    top = 20 * math.ceil(max(85, max(all_points) + 4) / 20)
    ymax = 460
    x = lambda minute: 86 + (minute - 1) * 47
    y = lambda v: ymax - 244 * v / top
    for v in range(0, top + 1, 20 if top <= 140 else 40):
        s.line(86, y(v), 746, y(v), GREY if v == 80 else RULE, 1.5, "5 4" if v == 80 else "")
        s.text(70, y(v) + 6, v, 16, colour=GREY, align="end")
    s.text(742, y(80) - 9, "80 ms deadline", 16, align="end", colour=GREY)
    for v in range(1, 16, 2):
        s.text(x(v), 485, v, 17, align="middle", colour=GREY)
    s.text(420, 516, "Audio minute (no smoothing)", 17, align="middle", weight=600)
    s.text(790, 208, "Engine", 17, weight=600)
    s.text(1075, 208, "Missed ticks", 17, weight=600, align="end")
    for j, n in enumerate(names):
        samples = r[n]["by_audio_minute"]
        col = colours[n]
        prev = None
        for a in samples:
            point = (x(a["minute"]), y(a["tick_to_emit_ms"]["p99"]))
            if prev:
                s.line(*prev, *point, col, 2.5, "7 3" if n == "layerwise" else "")
            s.dot(*point, 4.2, col)
            prev = point
        yy = 247 + 55 * j
        s.line(790, yy + 12, 1077, yy + 12)
        s.dot(798, yy - 6, 5, col)
        s.text(812, yy, names[n], 17, colour=col, weight=600)
        s.text(1075, yy, f"{r[n]['missed']:,} / 11,250", 16, align="end")
    s.line(42, 544, 1078, 544)
    s.text(
        42,
        572,
        "A miss means an ID arrived more than 80 ms after scheduled audio availability, including any queue delay. No reset at repeats.",
        16,
        colour=GREY,
    )
    s.text(
        42,
        601,
        "Live encoder state, looped public speech, local serial process. Excludes the configured 480 ms model delay and network transport.",
        16,
        colour=GREY,
    )
    return s.output()
