"""CPU audit of a dedicated Nsight export. Match by submission, never GPU time bins."""

import argparse
from bisect import bisect_right
import re
import sqlite3
from pathlib import Path

KERNEL = "CUPTI_ACTIVITY_KIND_KERNEL"
RUNTIME = "CUPTI_ACTIVITY_KIND_RUNTIME"
DRIVER = "CUPTI_ACTIVITY_KIND_DRIVER"
TID_BITS = (1 << 24) - 1


def columns(db, table):
    return {row[1] for row in db.execute(f'PRAGMA table_info("{table}")')}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit(db, expected_positions):
    positions = list(expected_positions)
    check(
        positions
        and all(type(p) is int and 0 <= p < 131072 for p in positions)
        and len(set(positions)) == len(positions),
        "specify unique absolute positions",
    )
    tables = {n for n, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    check(
        {KERNEL, RUNTIME, "NVTX_EVENTS", "StringIds"} <= tables,
        "need NVTX, CUDA runtime and kernel-level activities",
    )
    graph = sorted(columns(db, KERNEL) & {"graphNodeId", "graphId"})
    check(graph, "missing kernel graph provenance")
    check({"META_DATA_EXPORT", "ENUM_CUDA_KERNEL_LAUNCH_TYPE"} <= tables, "missing export metadata")
    versions = db.execute(
        "SELECT value FROM META_DATA_EXPORT WHERE name='EXPORT_SCHEMA_VERSION'"
    ).fetchall()
    check(
        len(versions) == 1 and re.fullmatch(r"3\.24\.\d+", str(versions[0][0])),
        "unverified export version",
    )
    types = dict(db.execute("SELECT id,name FROM ENUM_CUDA_KERNEL_LAUNCH_TYPE"))
    check(
        types.get(2) == "CUDA_KERNEL_LAUNCH_TYPE_COOPERATIVE_SINGLE_DEVICE",
        "unknown cooperative enum",
    )
    names = dict(db.execute("SELECT id,value FROM StringIds"))
    if "DIAGNOSTIC_EVENT" in tables:
        for (msg,) in db.execute("SELECT text FROM DIAGNOSTIC_EVENT"):
            check(
                msg and not re.search("lost|dropped|overflow|truncated|incomplete", msg, re.I),
                "possible trace loss",
            )
    textid = "textId" if "textId" in columns(db, "NVTX_EVENTS") else "NULL"
    ranges = []
    for lo, hi, text, key, tid in db.execute(
        f"SELECT start,end,text,{textid},globalTid FROM NVTX_EVENTS ORDER BY start"
    ):
        label = text or names.get(key, "")
        if not label.startswith("vox.step."):
            continue
        check(
            re.fullmatch(r"vox\.step\.\d+", label) and type(lo) is type(hi) is int and lo < hi,
            "bad or incomplete vox.step range",
        )
        check(
            type(tid) is int
            and (tid & TID_BITS)
            and (not ranges or (tid == ranges[-1][3] and lo >= ranges[-1][1])),
            "overlapping ranges or multiple submission threads",
        )
        ranges.append((lo, hi, int(label.split(".")[-1]), tid))
    check(
        [row[2] for row in ranges] == positions,
        "trace positions do not match the predeclared sequence",
    )
    pid = ranges[0][3] & ~TID_BITS
    # The tiny driver is a dedicated process. Outside the boundary it may upload
    # or download a frame, but cannot move decoder kernels to another range.
    calls = [[] for _ in ranges]
    ends = [row[1] for row in ranges]
    outside = set()
    for table in (RUNTIME, DRIVER):
        if table not in tables:
            continue
        query = f"SELECT start,end,correlationId,nameId,globalTid,returnValue FROM {table} ORDER BY start"
        for start, end, cid, name_id, thread, rc in db.execute(query):
            if thread & ~TID_BITS != pid:
                continue
            name = re.sub(r"(?:_(?:v\d+|ptsz|ptds))+$", "", names.get(name_id, ""))
            check(name, "unknown API name")
            check("Graph" not in name, "graph API in step")
            check(type(start) is type(end) is int and start <= end, "invalid API interval")
            i = bisect_right(ends, start)
            if i == len(ranges) or end <= ranges[i][0]:
                check("Launch" not in name, "unscoped launch in dedicated capture")
                if "Memcpy" in name or "Memset" in name:
                    outside.add(cid)
                continue
            lo, hi, pos, tid = ranges[i]
            check(
                thread == tid and lo <= start <= end <= hi and rc == 0,
                f"position {pos}: wrong thread or failed API",
            )
            check(
                "Memcpy" not in name and "Memset" not in name, "extra device activity: memory API"
            )
            if "Launch" in name:
                check(
                    name in ("cudaLaunchCooperativeKernel", "cuLaunchCooperativeKernel"),
                    "not a direct cooperative launch",
                )
                check(type(cid) is int and cid > 0, "missing correlation")
                calls[i].append((name, cid, start, end))
    owners = {}
    for i, group in enumerate(calls):
        outer = [c for c in group if c[0] == "cudaLaunchCooperativeKernel"]
        inner = [c for c in group if c[0] == "cuLaunchCooperativeKernel"]
        check(len(outer) == 1 and len(inner) <= 1, "expected exactly one direct runtime launch")
        if inner:
            check(
                outer[0][2] <= inner[0][2] <= inner[0][3] <= outer[0][3], "ambiguous driver wrapper"
            )
        for _, cid, _, _ in group:
            check(cid not in outside and owners.setdefault(cid, i) == i, "ambiguous correlation")
    counts = [0] * len(ranges)
    streams = set()
    previous_end = None
    last_step = -1
    graph_cols = ",".join(graph)
    for start, end, proc, corr, name, launch, dev, ctx, stream, *ids in db.execute(
        f"SELECT start,end,globalPid,correlationId,shortName,launchType,deviceId,contextId,streamId,{graph_cols} "
        f"FROM {KERNEL} ORDER BY start"
    ):
        if proc != pid:
            continue
        check(not any(ids), "kernel belongs to a CUDA Graph")
        check(corr in owners, "uncorrelated GPU kernel in dedicated process")
        check(
            launch == 2 and names.get(name) in ("vox_step", "vox::vox_step"),
            "wrong kernel or launch type",
        )
        check(
            all(type(v) is int and v >= 0 for v in (dev, ctx, stream)),
            "missing device/context/stream",
        )
        streams.add((dev, ctx, stream))
        i = owners[corr]
        check(
            start < end and (previous_end is None or previous_end <= start),
            "invalid or overlapping GPU kernels",
        )
        previous_end = end
        check(i >= last_step, "out-of-order steps")
        last_step = i
        counts[i] += 1
    for i, n in enumerate(counts):
        check(n == 1, f"position {positions[i]}: {n} device kernels (need exactly one)")
    check(len(streams) == 1, "changed device/context/stream")
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        if table not in tables:
            continue
        for proc, corr in db.execute(f"SELECT globalPid,correlationId FROM {table}"):
            if proc == pid:
                check(corr in outside, "extra device activity: " + table)
    for table in (
        "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
        "CUPTI_ACTIVITY_KIND_CDP_KERNEL",
        "CUPTI_ACTIVITY_KIND_MEMCPY2",
    ):
        if table in tables:
            check(
                not db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone(),
                "extra device activity: " + table,
            )
    return len(ranges)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite_export", type=Path)
    parser.add_argument(
        "positions", type=int, nargs="+", help="absolute positions in capture order"
    )
    args = parser.parse_args()
    try:
        with sqlite3.connect(
            args.sqlite_export.resolve().as_uri() + "?mode=ro", uri=True
        ) as database:
            database.execute("PRAGMA trusted_schema=OFF")
            count = audit(database, args.positions)
    except (ValueError, TypeError, sqlite3.Error) as err:
        parser.error(f"no single-launch proof: {err}")
    print(
        f"Direct cooperative vox_step calls matched: {count}. Check numerical coverage separately."
    )
