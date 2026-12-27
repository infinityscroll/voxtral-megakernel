"""Recompute development diagnostics from the frozen build, before any live measurements."""

import argparse
from collections import Counter
import json
from statistics import mean
from vox.assets import ROOT, load, digest
from .evidence import activity, online, qualification, lines, require


def historical():
    p = ROOT / "results/retest"
    identity, _ = qualification(p)
    online(p, identity)
    busy = activity(p, identity)
    paths = ["online-check.json", "active.json", "files/timings.jsonl"]
    wall, cupti = map(lambda name: load(p / name), paths[:2])
    arms = {}
    for mode, r in cupti["modes"].items():
        f = wall["streams"][mode + "-burst-200"]
        require(f["ids"] == r["ids"] and len(f["frames"]) == 200, "not the same burst")
        t = mean(x["emit_ms"] - x["start_ms"] for x in f["frames"])
        d = mean(x["decoder_gpu_ms"] for x in f["frames"])
        arms[mode] = dict(
            mean_service_ms=t,
            mean_decoder_event_ms=d,
            residual_ms=t - d,
            mean_kernels=mean(x["kernels"] for x in r["ticks"]),
            active_union_ms=mean(x["busy_ns"] for x in r["ticks"]) / 1e6,
            active_s_per_audio_hour=busy[mode],
        )
    rows = lines(p / paths[-1])
    before = Counter()
    for row, prev in zip(rows, [None] + rows[:-1]):
        if row["mode"] == "full":
            before["first_in_pass" if not row["order"] else prev["mode"]] += 1
    return dict(
        status="HISTORICAL",
        **identity,
        sha256={name: digest(p / name) for name in paths},
        scope="200-tick unpaced PCM to host ID. Activity is a separate instrumented run. Residual is not encoder compute.",
        arms=arms,
        full_predecessor_within_pass=before
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--check", action="store_true")
    o = a.parse_args()
    d = historical()
    path = ROOT / "results/live/history.json"
    if o.check:
        require(d == load(path), "stale historical table")
    else:
        path.write_text(json.dumps(d, indent=2) + "\n")
    print(d["arms"]["full"], d["full_predecessor_within_pass"])
