"""Stratified paired-block bootstrap for the decoder latency comparison only."""

import argparse
import json
import math
import random
import re
from pathlib import Path
from statistics import median


def compare(records, *, buckets, blocks=20, steps=100, seed=1759, draws=10000):
    """Fixed number of paired blocks per context; never resample individual GPU events."""
    if blocks < 2 or steps < 1 or draws < 100 or not buckets or len(set(buckets)) != len(buckets):
        raise ValueError("need distinct contexts, matched blocks, positive steps and >=100 draws")
    groups = {key: {} for key in buckets}
    manifest = None
    for r in records:
        stamp, bucket, block = r["manifest_sha256"], r["bucket"], r["block"]
        if not re.fullmatch("[a-f0-9]{64}", stamp) or manifest not in (None, stamp):
            raise ValueError("bad or mismatched run manifest")
        manifest = stamp
        if bucket not in groups or type(block) is not int or not 0 <= block < blocks:
            raise ValueError("unexpected context or block")
        if block in groups[bucket]:
            raise ValueError("duplicate paired block")
        graph, full = r["graph_ms"], r["full_ms"]
        for events in (graph, full):
            if not isinstance(events, list) or len(events) != steps or not all(
                type(x) in (int, float) and math.isfinite(x) and x > 0 for x in events
            ):
                raise ValueError("need exactly the preregistered count of positive event times")
        groups[bucket][block] = median(full) / median(graph)
    if any(len(group) != blocks for group in groups.values()):
        raise ValueError("missing context or paired block")
    strata = [[group[i] for i in range(blocks)] for group in groups.values()]
    observed = median(v for xs in strata for v in xs)
    rng = random.Random(seed)
    bootstrap = sorted(median(v for xs in strata for v in rng.choices(xs, k=blocks))
                       for _ in range(draws))
    lo, hi = (bootstrap[math.ceil(draws*q)-1] for q in (0.025, 0.975))
    return {"manifest_sha256": manifest, "blocks_per_context": blocks, "events_per_arm_per_block": steps,
            "seed": seed, "draws": draws, "full_over_graph_median": observed,
            "paired_percentile_95": [lo, hi], "per_context_median": dict(zip(buckets, map(median, strata))),
            "interpretation": ("lower latency" if hi < 1 else "higher latency" if lo > 1 else "inconclusive"),
            "scope": "decoder timing only; verify trace, correctness, precision and streaming separately"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="JSONL of paired blocks, one common manifest")
    parser.add_argument("--buckets", nargs="+", required=True)
    parser.add_argument("--blocks", type=int, default=20)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    with args.file.open() as stream:
        result = compare((json.loads(line) for line in stream), buckets=args.buckets,
                         blocks=args.blocks, steps=args.steps)
    print(json.dumps(result, indent=2, allow_nan=False))
