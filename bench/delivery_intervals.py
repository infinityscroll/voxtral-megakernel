"""Post-study paired uncertainty for pooled p95 tick delivery, not another eligibility gate.

Rebuild the original word effect as a cross-check. Run only after the corresponding
live_speakers or wire audit: this tool does not verify weights or source audio.
"""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import partial
import gzip
import json
from math import ceil, isfinite
from pathlib import Path
from random import Random

from vox.assets import digest, load
from . import live_speakers as local, wire_pair as wire, word_score
from .evidence import require


class PooledTail:
    """Find a pooled order statistic without allocating every duplicated tick."""

    def __init__(self, units):
        self.groups = [sorted(v) for v in units]
        require(self.groups and all(self.groups), "empty speaker")
        self.values = sorted(x for row in self.groups for x in row)
        require(all(isfinite(x) for x in self.values), "nonfinite clock")

    def percentile(self, counts, pct=95):
        require(
            0 < pct <= 100
            and all(0 <= i < len(self.groups) and type(n) is int and n > 0 for i, n in counts.items()),
            "invalid cluster counts",
        )
        weighted = [(self.groups[i], n) for i, n in counts.items()]
        require(weighted, "no clusters")
        goal = (sum(n * len(g) for g, n in weighted) * pct + 99) // 100
        left, right = 0, len(self.values) - 1
        while left < right:
            mid = (left + right) // 2
            x = self.values[mid]
            if sum(n * bisect_right(g, x) for g, n in weighted) >= goal:
                right = mid
            else:
                left = mid + 1
        return self.values[left]


def paired(baseline, candidate, seed=20261227, draws=10000):
    names = sorted(baseline)
    require(len(names) >= 2 and baseline.keys() == candidate.keys(), "unpaired speakers")
    x, y = (PooledTail(data[n] for n in names) for data in (baseline, candidate))
    ids = range(len(names))
    all_once = Counter(ids)
    a, b = x.percentile(all_once), y.percentile(all_once)
    require(a > 0 and b > 0, "nonpositive p95")
    rng = Random(seed)
    savings, reductions = [], []
    for _ in range(draws):
        multiplicity = Counter(rng.choices(ids, k=len(names)))
        left, right = x.percentile(multiplicity), y.percentile(multiplicity)
        require(left > 0, "invalid bootstrap denominator")
        savings.append(left - right)
        reductions.append(1 - right / left)

    def interval(xs):
        xs.sort()
        return [xs[ceil(p * draws) - 1] for p in (0.025, 0.975)]

    return dict(
        speakers=len(names),
        draws=draws,
        seed=seed,
        baseline_ms=a,
        candidate_ms=b,
        saving_ms=a - b,
        reduction=1 - b / a,
        speedup=a / b,
        saving_ms_95=interval(savings),
        reduction_95=interval(reductions),
    )


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def collect_local(root, delay, group, stats):
    plan = load(root / "plan.json")
    folder = root / str(delay)
    report = load(folder / "report.json")
    require(
        plan["mode"] == report["mode"] == local.FULL
        and plan["passes"] == report["passes"] == 4
        and report["plan_sha256"] == digest(root / "plan.json")
        and report["delay_ms"] == delay,
        "wrong local comparison",
    )
    before, after = plan["arms"]
    require(before == local.STOCK, "missing local stock")
    for job in plan["jobs"]:
        f = folder / f"{job['sequence']:04d}.json.gz"
        require(digest(f) == report["records_sha256"][f.name], "raw receipt changed")
        r = read(f)
        local.timeline(r)
        require(all(r[k] == v for k, v in job.items()) and r["delay_ms"] == delay, "wrong job")
        n, key = job["arm"], job["speaker"]
        group[n][key].extend(
            (t["delivered_ns"] - t["due_ns"]) / 1e6
            for t in r["ticks"]
            if t["index"] and not t["draining"]
        )
        stats[n][key].append(r["score"])
    return (
        before,
        after,
        report["vs_stock"][after],
        {a: report["arms"][a]["scheduled_to_delivery_ms"]["p95"] for a in (before, after)},
    )


def collect_wire(root, group, stats):
    report = load(root / "report.json")
    require(
        report["order"] == wire.visits() and report["eligible_server_id_comparison"] is False,
        "wrong network comparison",
    )
    actors = {
        r["id"]: r["speaker"] for r in local.live_corpus.frozen()["clips"] if r["group"] == "accented"
    }
    for slot, name in enumerate(report["order"]):
        path = root / str(slot) / "wire"
        receipt = load(path / "receipt.json")
        require(
            receipt["status"] == "COMPLETE"
            and receipt["arm"] == name
            and not receipt["short"]
            and len(receipt["records"]) == len(actors),
            "short or incomplete visit",
        )
        for item in receipt["records"]:
            require(item["file"] in {cid + ".json.gz" for cid in actors}, "foreign request")
            f = path / item["file"]
            require(digest(f) == item["sha256"], "raw wire record changed")
            r = read(f)
            require(f.name == r["clip_id"] + ".json.gz", "wrong speaker")
            key = actors[r["clip_id"]]
            group[name][key].extend(wire.ordinal(r))
            stats[name][key].append(r["score"])
    return (
        wire.VLLM,
        wire.NATIVE,
        report["words"],
        {a: report["wire_ordinal_ms"][a]["p95"] for a in (wire.VLLM, wire.NATIVE)},
    )


def summarize(root, delay=480, *, network=False):
    group, scores = (defaultdict(partial(defaultdict, list)) for _ in range(2))
    if network:
        require(delay == 480, "network control is only at 480 ms")
        a, b, original, effect = collect_wire(root, group, scores)
    else:
        a, b, original, effect = collect_local(root, delay, group, scores)
    require(
        len(group[a]) == len(group[b]) == 27
        and all(len(v) == 4 for key in (a, b) for v in scores[key].values()),
        "incomplete roster",
    )
    units = {
        key: {n: list(word_score._unit(rows, 4)[1].values()) for n, rows in scores[key].items()}
        for key in (a, b)
    }
    word = paired(units[a], units[b])
    tick = paired(group[a], group[b])
    require(
        word["saving_ms_95"] == original["paired_95"]["p95_saving_ms"]
        and word["saving_ms"] == original["p95_saving_ms"]
        and tick["baseline_ms"] == effect[a]
        and tick["candidate_ms"] == effect[b],
        "different p95 or word interval",
    )
    return dict(
        scope="Post-study paired speaker bootstrap. Local scheduled-to-delivery or network scheduled-to-delta. No server ACK inference.",
        baseline=a,
        candidate=b,
        model_delay_ms=delay,
        clock="wire ordinal" if network else "local delivery",
        tick_p95=tick,
        word_p95=word,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--delay", type=int, choices=(480, 400, 320, 240), default=480)
    parser.add_argument("--network", action="store_true")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.delay, network=args.network), indent=2, allow_nan=False))
