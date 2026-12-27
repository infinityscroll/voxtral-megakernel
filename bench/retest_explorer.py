"""Independent retest explorer. Render only from a complete verified seven-arm run."""

from statistics import median
import json
from pathlib import Path

from vox.assets import ROOT
from .evidence import lines, require
from .file_report import analyze


def build(folder, data):
    r = data["score"]
    samples = lines(folder / "files/timings.jsonl")
    clips = []
    for row in samples:
        if row["mode"] != "full" or row["rep"] != 0:
            continue
        clips.append(
            dict(
                clip=row["clip_id"],
                duration=row["duration_s"],
                steps=row["cached_steps"],
                text=row["text"],
                ref=row["reference"],
                hyp=row["normalized"],
                ms={
                    m: median(
                        s["latency_ms"]
                        for s in samples
                        if s["mode"] == m and s["clip_id"] == row["clip_id"]
                    )
                    for m in r["arms"]
                },
            )
        )
    require(len(clips) == 32 and r["timed_files"] == 1120, "must have all seven arms")
    payload = dict(
        score=r,
        clips=sorted(clips, key=lambda c: c["steps"]),
        choice=data["choice"],
        labels=data["controls"],
        policies=data["policies"],
        calibration=data["calibration"],
        rejected=data["rejected"],
        evidence=data["checks"]["controls"],
    )
    base = Path(__file__).with_name("explorer.html").read_text()
    css = base[base.index("<style>") + 7 : base.index("</style>")]
    template = Path(__file__).with_name("retest_explorer.html").read_text()
    phrase = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return template.replace("__STYLES__", css).replace(
        "__DATA__", phrase.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    folder = ROOT / "results/retest"
    data = analyze(folder, ROOT / "results/pro")
    text = build(folder, data)
    out = ROOT / "docs/file-retest.html"
    if a.check:
        require(out.read_text() == text, "stale file retest explorer")
    else:
        out.write_text(text)
