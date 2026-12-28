"""Paired uncertainty for the closed blocks; no estimate for the failed block."""

import argparse
from html import escape
from math import ceil, floor
from pathlib import Path

from .speaker_audit import CHOSEN, audit
from .evidence import require


def width(values, step):
    lo = floor(min(values) / step) * step
    hi = ceil(max(values) / step) * step
    return lo, hi + (step if lo == hi else 0)


def figure(master):
    reports = master["closed_blocks"]
    require(
        set(reports) == {"480", "400", "320"}
        and master["status"] == "INCOMPLETE"
        and master["failed_block"]["status"] == "UNSCORED"
        and master["failed_block"]["delay_ms"] == 240,
        "wrong or missing failure",
    )
    label = "fused/full/cached"
    baseline = reports["480"]["arms"][label]["words"]
    require(
        reports["480"]["speakers"] == 27
        and reports["480"]["passes"] == 4
        and baseline["reference_words"] == 1004,
        "unexpected corpus",
    )
    contrasts = [reports[str(i)]["vs_480"][label] for i in (400, 320)]
    require(
        all(
            v["baseline"] == baseline
            and v["candidate"] == reports[str(k)]["arms"][label]["words"]
            and v["draws"] == 10_000
            and v["units"] == 27
            for k, v in zip((400, 320), contrasts)
        ),
        "unmatched contrast",
    )
    x = [(c["p95_saving_ms"], *c["paired_95"]["p95_saving_ms"]) for c in contrasts]
    y = [tuple(v * 100 for v in (c["wer_delta"], *c["paired_95"]["wer_delta"])) for c in contrasts]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 526" width="1180" height="526" role="img" aria-labelledby="name about">',
        '<title id="name">Voxtral: shorter delay versus 480 ms on one RTX PRO 6000 Blackwell Server Edition</title>',
        '<desc id="about">Word p95 savings and WER change. Dots are point estimates and lines are 95% paired speaker intervals; an upper WER change above half a percentage point fails.</desc>',
        '<rect width="1180" height="526" fill="#f9faf6"/>',
        '<g font-family="Arial, sans-serif" font-size="17" fill="#203636">',
    ]

    def text(xpos, ypos, value, size=17, bold=False, anchor="start", color="#203636"):
        out.append(
            f'<text x="{xpos}" y="{ypos}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{color}">{escape(str(value))}</text>'
        )

    def line(x1, y1, x2, y2, color="#cedbd7", weight=1, dash="none"):
        out.append(
            f'<line x1="{x1:.2f}" x2="{x2:.2f}" y1="{y1}" y2="{y2}" stroke="{color}" stroke-width="{weight}" stroke-dasharray="{dash}"/>'
        )

    teal = "#02624c"
    rust = "#9b431e"
    line(28, 22, 1152, 22, teal, 4)
    text(30, 63, "Voxtral Realtime: less lookahead versus the 480 ms default", 29, True)
    text(
        30,
        94,
        "RTX PRO 6000 Blackwell Server Edition  /  BF16  /  fused encoder + direct decoder  /  16 kHz local audio, 20 ms packets",
        16,
    )
    text(
        30,
        119,
        "27 English speakers × 4 visits per delay, 1,004 normalized reference words. Dots: estimates. Lines: 95% paired speaker intervals.",
        16,
    )
    text(
        30,
        154,
        f"480 ms reference: {baseline['latency_ms']['p95']:,.1f} ms p95 acoustic word end to committed receipt; {baseline['wer']*100:.2f}% word error rate (WER).",
        17,
        True,
    )
    for left, title in (
        (30, "Delay"),
        (142, "p95 reduction (ms), higher is better"),
        (620, "WER change (pp), lower is better"),
        (1050, "Admitted"),
    ):
        text(left, 200, title, 17, True)
    for i, ms in enumerate((400, 320)):
        cy = 244 + i * 60
        text(30, cy + 4, f"{ms} ms", 18, True)
        yes = contrasts[i]["delay_gate"]
        text(1087, cy + 4, "Yes" if yes else "No", 18, True, "middle", teal if yes else rust)

    def axis(left, right, data, step, unit, margin=None):
        values = [0, *[v for point in data for v in point]]
        if margin:
            values.append(margin)
        lo, hi = width(values, step)

        def pos(v):
            return left + (right - left) * (v - lo) / (hi - lo)

        stride = max(step, ceil((hi - lo) / step / 6) * step)
        for v in range(lo, hi + 1, stride):
            px = pos(v)
            line(px, 218, px, 330, "#b6c9c3")
            text(round(px, 1), 350, v, 15, anchor="middle")
        line(pos(0), 218, pos(0), 330, "#52726b", 1.7)
        line(left, 330, right, 330, "#52726b")
        if margin:
            line(pos(margin), 216, pos(margin), 331, rust, 2, "5 4")
        for i, (v, a, b) in enumerate(data):
            cy = 244 + i * 60
            col = teal if not margin or b <= margin else rust
            line(pos(a), cy, pos(b), cy, col, 3)
            for t in (a, b):
                line(pos(t), cy - 6, pos(t), cy + 6, col, 2)
            out.append(
                f'<circle cx="{pos(v):.2f}" cy="{cy}" r="6.5" fill="{col}" stroke="#f9faf6" stroke-width="1.5"/>'
            )
            text(
                right + 65, cy + 5, (f"{v:+.2f}" if unit == "pp" else f"{v:+.1f}"), 16, True, "end", col
            )

    axis(145, 495, x, 50, "ms")
    axis(622, 945, y, 1, "pp", 0.5)
    failed = master["failed_block"]["arms"][label]
    out.append('<rect x="24" y="368" width="1132" height="46" fill="#f3e5da"/>')
    text(35, 397, "240 ms", 18, True, color=rust)
    text(
        145,
        397,
        f"No interval: two speakers had no timed matches. {failed['word_errors']} errors / {failed['reference_words']:,} words ({100*failed['wer']:.2f}% WER).",
        16,
        color=rust,
    )
    text(1087, 397, "Failed", 17, True, "middle", rust)
    text(
        30,
        444,
        "Paired bootstrap: 10,000 draws, resampling speakers; one median per matched word across repeats. No pooling of delay settings.",
        15,
    )
    text(
        30,
        471,
        "Dashed line: +0.50 percentage points (pp), the largest acceptable upper limit for WER increase. Negative changes mean fewer errors.",
        15,
        True,
        color=rust,
    )
    text(
        30,
        497,
        "Admission also requires ≥10 ms word benefit, no extra deletions, matching quality at the same delay, no lost input and zero late ticks.",
        15,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CHOSEN)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path)
    target.add_argument("--check", type=Path)
    args = parser.parse_args()
    svg = figure(audit(args.root))
    if args.out:
        with args.out.open("x") as f:
            f.write(svg)
    else:
        require(args.check.read_text() == svg, "figure drift")
