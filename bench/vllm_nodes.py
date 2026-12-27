"""Read a dedicated vLLM worker Nsight range. This is not a one-kernel proof."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from vox.assets import digest, load, save
from .evidence import require
from .live_profile import merged, total


PREFIX = "CUPTI_ACTIVITY_KIND_"


def inspect(db):
    db.row_factory = sqlite3.Row
    meta = dict(db.execute("SELECT name,value FROM META_DATA_EXPORT"))
    require(
        meta["EXPORT_SCHEMA_VERSION"] == "3.24.8"
        and not meta["EXPORT_PARAM_TABLES_TO_EXPORT"]
        and not meta["EXPORT_PARAM_TIMES_TO_EXPORT"],
        "need the pinned unfiltered export",
    )
    require(
        dict(db.execute("SELECT name,value FROM META_DATA_CAPTURE")).get("CUDA_GRAPH_TRACE_OPTIONS:MODE")
        == "Node",
        "need CUDA graph node visibility",
    )
    tables = {t for t, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    names = dict(db.execute("SELECT id,value FROM StringIds"))
    owners, other = {}, Counter()
    for kind in ("RUNTIME", "DRIVER"):
        table = PREFIX + kind
        if table not in tables:
            continue
        for r in db.execute(
            f"SELECT start,end,globalTid,correlationId,nameId,returnValue FROM {table} ORDER BY start"
        ):
            api = re.sub(r"(?:_(?:v\d+|ptsz|ptds))+$", "", names[r["nameId"]])
            if api not in ("cudaGraphLaunch", "cuGraphLaunch"):
                continue
            pid = r["globalTid"] & ~((1 << 24) - 1)
            owner = (pid, r["correlationId"])
            require(
                r["returnValue"] == 0 and r["start"] < r["end"] and owner[1] > 0, "failed CUDA graph API"
            )
            owners.setdefault(owner, []).append((r["start"], r["end"], api))
    nodes, intervals = defaultdict(list), []
    devices = set()
    compact_copy_ids = 0
    copy_counts = Counter()
    for kind in ("KERNEL", "MEMCPY", "MEMSET"):
        if PREFIX + kind not in tables:
            continue
        for r in db.execute(f"SELECT * FROM {PREFIX+kind} ORDER BY start"):
            owner = (r["globalPid"], r["correlationId"])
            require(r["start"] < r["end"], "bad activity span")
            devices.add(r["deviceId"])
            intervals.append((r["start"], r["end"]))
            node = r["graphNodeId"]
            if not node:
                require(owner not in owners, "graph requested without node visibility")
                other[kind] += 1
                continue
            require(owner in owners, "unowned graph child")
            gid = node >> 32
            if kind == "MEMCPY":
                copy_counts[f"kind={r['copyKind']},bytes={r['bytes']}"] += 1
                # The 3.24.8 MEMCPY schema has no graphId. Some exports use
                # low node ordinals only. Borrow the high word exclusively
                # from this correlation's unambiguous physical kernel graph.
                if not gid and "graphId" not in r.keys():
                    source = {(d, c, g) for d, c, g, _, t in nodes.get(owner, ()) if t == "KERNEL"}
                    require(len(source) == 1 and 0 < node < 2**32, "ambiguous compact copy node")
                    ((d, c, gid),) = source
                    require(
                        (d, c) == (r["deviceId"], r["contextId"])
                        and r["copyKind"] == 8
                        and r["bytes"] == 6144,
                        "unverified compact copy context or payload",
                    )
                    node = (gid << 32) | node
                    compact_copy_ids += 1
            require(
                gid > 0 and ("graphId" not in r.keys() or r["graphId"] == gid), "mismatched graph ID"
            )
            nodes[owner].append((r["deviceId"], r["contextId"], gid, node, kind))
    require(len(devices) == 1 and nodes, "not one GPU with observed graph execution")
    signatures, visits = {}, Counter()
    for owner, items in nodes.items():
        key = {(owner[0], *item[:3]) for item in items}
        require(len(key) == 1, "one correlation spans multiple graphs or contexts")
        (graph,) = key
        signature = sorted(item[3:] for item in items)
        require(len({node for node, _ in signature}) == len(signature), "duplicate graph child")
        require(
            [n for n, _ in signature] == [(graph[3] << 32) + i for i in range(len(signature))],
            "non-contiguous physical node ordinals",
        )
        require(signatures.setdefault(graph, signature) == signature, "inconsistent replay signature")
        visits[graph] += 1
    groups = []
    for key, count in visits.most_common():
        counts = Counter(kind for _, kind in signatures[key])
        groups.append(dict(graph_id=key[3], context=key[2], replays=count, physical_nodes=dict(counts)))
    require(
        any(row["replays"] > 1 and row["physical_nodes"].get("KERNEL", 0) > 0 for row in groups),
        "no recurring GPU kernel graph",
    )
    # A driver wrapper and its runtime call may have different correlation IDs.
    # Count only launches owning physical nodes, never API totals as kernels.
    return dict(
        schema=meta["EXPORT_SCHEMA_VERSION"],
        nsys=meta["EXPORT_PRODUCT_VERSION"],
        graph_calls_with_children=len(nodes),
        graph_copy_payloads=dict(copy_counts),
        compact_copy_ids=compact_copy_ids,
        diagnostic_warning_rows=(
            db.execute("SELECT count(*) FROM DIAGNOSTIC_EVENT WHERE severity>=2").fetchone()[0]
            if "DIAGNOSTIC_EVENT" in tables
            else None
        ),
        other_graph_correlations=len(owners.keys() - nodes.keys()),
        active_union_ms=total(merged(intervals)) / 1e6,
        graphs=groups,
        outside_graph=dict(other),
        scope="Dedicated profiler interval. Repeated node-level worker activity; not unprofiled timing, per-token coverage, cache identity or a graph for the whole model.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    d = p.parse_args().folder
    sql, raw, wire, server = [
        d / name for name in ("worker.sqlite", "worker.nsys-rep", "trace.json", "vllm-server.json")
    ]
    record = load(wire)
    require(
        record["status"] == "COMPLETE"
        and record["complete"]
        and record["server"] == load(server)
        and record["server"].get("trace")
        and record["server_sha256"] == digest(server)
        and record["usage"]["completion_tokens"] > 1
        and raw.stat().st_size,
        "invalid trace receipt",
    )
    with closing(sqlite3.connect(sql.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        result = inspect(db)
    result.update(
        raw_sha256=digest(raw),
        sqlite_sha256=digest(sql),
        wire_sha256=digest(wire),
        requested=record["server"]["graph_request"],
        tokens=record["usage"],
        device=record["server"]["device"],
    )
    print(json.dumps(result, indent=2))
    save(d / "nodes.json", result)


if __name__ == "__main__":
    main()
