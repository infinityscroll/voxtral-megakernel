"""Conservative single-direct-launch audit of a dedicated Nsight Systems SQLite export."""

import argparse
import re
import sqlite3
from pathlib import Path

KERNEL = "CUPTI_ACTIVITY_KIND_KERNEL"
RUNTIME = "CUPTI_ACTIVITY_KIND_RUNTIME"


def columns(db, table):
    return {row[1] for row in db.execute(f'PRAGMA table_info("{table}")')}


def audit(db, expected_positions):
    """Inspect synchronized NVTX ranges. An API call or a graph summary alone never passes."""
    positions = list(expected_positions)
    if not positions or any(p < 0 for p in positions) or len(set(positions)) != len(positions):
        raise ValueError("specify unique absolute positions")
    schema = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {KERNEL, RUNTIME, "NVTX_EVENTS", "StringIds"} <= schema:
        raise ValueError("need NVTX, CUDA runtime and kernel-level activities")
    kcols = columns(db, KERNEL)
    graph = sorted(kcols & {"graphNodeId", "graphId"})
    if not graph:
        raise ValueError("missing kernel graph provenance; unsupported export")
    name = "shortName" if "shortName" in kcols else "demangledName"
    tags = ", ".join("k." + col for col in graph)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    textid = "textId" if "textId" in columns(db, "NVTX_EVENTS") else "NULL"
    ranges = []
    for start, end, text, key in db.execute(f"SELECT start, end, text, {textid} FROM NVTX_EVENTS ORDER BY start"):
        label = text or names.get(key, "")
        if not label.startswith("vox.step."):
            continue
        if not re.fullmatch(r"vox\.step\.\d+", label) or start is None or end is None or end <= start:
            raise ValueError("bad or incomplete vox.step range")
        if ranges and start < ranges[-1][1]:
            raise ValueError("overlapping ranges")
        ranges.append((start, end, int(label.split(".")[-1])))
    if [p for _, _, p in ranges] != positions:
        raise ValueError("trace positions do not match the predeclared sequence")
    for lo, hi, pos in ranges:
        def fail(why):
            raise ValueError(f"position {pos}: {why}")
        # Window overlaps, not just start timestamps: catch kernels crossing the range edge.
        overlap = "end > ? AND start < ?"
        kernels = db.execute(f"SELECT k.start, k.end, k.correlationId, k.{name}, {tags} "
                             f"FROM {KERNEL} k WHERE {overlap}", (lo, hi)).fetchall()
        if len(kernels) != 1:
            fail(f"{len(kernels)} device kernels (need exactly one)")
        start, end, corr, sym, *ids = kernels[0]
        if any(ids):
            fail("kernel belongs to a CUDA Graph")
        if not (lo <= start < end <= hi and re.search(r"\bvox_step\b", names.get(sym, ""))):
            fail("wrong kernel or range boundary")
        launches = []
        for kind in (RUNTIME, "CUPTI_ACTIVITY_KIND_DRIVER"):
            if kind not in schema:
                continue
            for t0, t1, cid, key in db.execute(f"SELECT start,end,correlationId,nameId FROM {kind} "
                                                f"WHERE {overlap}", (lo, hi)):
                api = names.get(key)
                if not api:
                    fail("unknown API name")
                if "Graph" in api:
                    fail("graph API in step")
                if kind == RUNTIME and "Launch" in api:
                    if not (lo <= t0 <= start and t0 <= t1 <= hi):
                        fail("launch outside range or after kernel")
                    launches.append((api, cid))
        if not (len(launches) == 1 and re.fullmatch(r"cudaLaunchCooperativeKernel(?:_v\d+)?", launches[0][0])
                and corr and launches[0][1] == corr):
            fail("need one correlated runtime cudaLaunchCooperativeKernel call")
        for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET",
                      "CUPTI_ACTIVITY_KIND_GRAPH_TRACE", "CUPTI_ACTIVITY_KIND_CDP_KERNEL"):
            if table in schema and db.execute(f"SELECT 1 FROM {table} WHERE {overlap} LIMIT 1", (lo, hi)).fetchone():
                fail("extra device activity: " + table)
    return len(ranges)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite_export", type=Path)
    parser.add_argument("positions", type=int, nargs="+", help="absolute positions in capture order")
    args = parser.parse_args()
    try:
        with sqlite3.connect(args.sqlite_export.resolve().as_uri() + "?mode=ro", uri=True) as database:
            count = audit(database, args.positions)
    except (ValueError, sqlite3.Error) as err:
        parser.error(f"no single-launch proof: {err}")
    print(f"Direct cooperative vox_step calls matched to recorded step ranges: {count}. "
          "Check dropped events and correctness separately.")
