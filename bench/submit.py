"""Diagnostic CPU submission scope in the audited traces, not unprofiled latency."""

import argparse
import json
from pathlib import Path
import sqlite3
from statistics import median

from .control_inventory import inventory
from .evidence import require
from vox.assets import load
from vox.stream import quantiles


def derive(directory, archived):
    proof = inventory(directory)
    require(proof == load(archived / "control-inventory.json"), "not the published trace set")
    data = dict(
        device=proof["device"],
        revision=proof["revision"],
        binary_sha256=proof["binary_sha256"],
        clip=proof["clip"],
        scope="profiled CPU NVTX submission spans, microseconds; not GPU event or service time",
        modes={},
    )
    for mode, meta in proof["modes"].items():
        path = (directory / f"{mode}.sqlite").resolve()
        db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            db.execute("PRAGMA trusted_schema=OFF")
            rows = db.execute(
                """SELECT n.start,n.end,COALESCE(n.text,s.value) FROM NVTX_EVENTS n
                               LEFT JOIN StringIds s ON s.id=n.textId
                               WHERE n.eventType=59 ORDER BY n.start"""
            ).fetchall()
        finally:
            db.close()
        require(
            [label for _, _, label in rows] == [f"vox.step.{i}" for i in proof["positions"]],
            "different host IDs",
        )
        samples = [(stop - start) / 1000 for start, stop, _ in rows]
        data["modes"][mode] = dict(
            trace_sha256=meta["sqlite_sha256"],
            samples_us=samples,
            median_us=median(samples),
            nearest_rank_us=quantiles(samples),
        )
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "traces", type=Path, help="private raw traces/ directory with matching .build/cubin.* siblings"
    )
    ap.add_argument("published", type=Path, help="directory with the matching inventory and logs")
    args = ap.parse_args()
    print(json.dumps(derive(args.traces, args.published), indent=2))
