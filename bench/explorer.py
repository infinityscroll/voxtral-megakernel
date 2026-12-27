"""Compile a self-contained results explorer; all measurements come from the archived evidence."""

import json
from pathlib import Path
from statistics import median

from vox.assets import ROOT
from vox.stream import word_error_rate
from .evidence import ARMS, STUDY, collect, lines


def content(folder, data):
    d = data["decoder"]
    selected = d["selected"]
    choices = {
        "stock": "Stock eager",
        "graph": "159-node graph",
        "graph-layer": "26-kernel graph",
        "layerwise": "26 direct calls",
        "full": "Single launch",
    }
    events = lines(folder / "decoder/events.jsonl")
    deltas = {}
    for b in STUDY["buckets"]:
        medians = {
            m: [median(v["ms"]) for v in events if v["bucket"] == b and v["mode"] == m] for m in ARMS
        }
        deltas[b] = {
            m: [
                round(1000 * (baseline - test), 3) for baseline, test in zip(medians[m], medians["full"])
            ]
            for m in ARMS
            if m not in ("stock", "full")
        }
    files = data["files"]
    if not files:
        raise ValueError("cannot build the explorer without the protected file data")
    raw = lines(folder / "files/timings.jsonl")
    clips = []
    for row in raw:
        if row["mode"] != "full" or row["rep"] != 0:
            continue
        timing = {
            m: round(
                median(
                    r["latency_ms"] for r in raw if r["mode"] == m and r["clip_id"] == row["clip_id"]
                ),
                2,
            )
            for m in ARMS
        }
        clips.append(
            dict(
                id=row["clip_id"],
                raw=row["text"],
                truth=row["truth"],
                reference=row["reference"],
                normalized=row["normalized"],
                duration=row["duration_s"],
                ms=timing,
                decisions=len(row["ids"]),
                **word_error_rate([(row["reference"], row["normalized"])])
            )
        )
    stream = None
    if data["streams"]:
        stream = {}
        for name, r in data["streams"]["arms"].items():
            stream[name] = dict(
                tick=r["tick_to_emit_ms"],
                gpu=r["decoder_gpu_ms"],
                missed=r["missed"],
                drops=r["dropped"],
                backlog=r["max_backlog_frames"],
                minute=[x["tick_to_emit_ms"] for x in r["by_audio_minute"]],
                parity=data["streams"]["parity"][name],
                perhour=r["decoder_event_s_per_audio_hour"],
            )
    return dict(
        selected=selected,
        names=choices,
        contexts=d["contexts"],
        paired=d["paired"],
        wins=d["block_wins"],
        diffs=deltas,
        files=files,
        clips=clips,
        stream=stream,
        scope=data["identity"],
        checks=data["checks"],
        profile=data["profile"],
        activity=data["active"],
        online=data["online"],
    )


def html(folder, data):
    payload = content(folder, data)
    value = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = (Path(__file__).with_name("explorer.html")).read_text()
    if template.count("__DATA__") != 1:
        raise ValueError("template data slot missing")
    return template.replace(
        "__DATA__", value.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )


if __name__ == "__main__":
    base = ROOT / "results/pro"
    (ROOT / "docs/explorer.html").write_text(html(base, collect(base, partial=True)))
