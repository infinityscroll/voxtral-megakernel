"""Offline attribution of one instrumented Voxtral live stream, not a latency benchmark.

An API belongs to a host range. A device record belongs to a process-local
API correlation, *never* to the range in which the GPU happened to run.
"""

import argparse
from bisect import bisect_right
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import NamedTuple

from vox.contract import EOS, REAL, REV, prompt
from .control_inventory import (
    COOPERATIVE,
    COPY,
    DIRECT,
    DRIVER,
    ENUMS,
    KERNEL,
    ORDINARY,
    PREFIX,
    REPLAY,
    RUNTIME,
    STAGE_BYTES,
    SYNC,
    TID_MASK,
    positive,
    require,
    unique,
)

SET = PREFIX + "MEMSET"
PHASES = ("frontend", "encoder", "stage", "decoder", "readback", "delivery")
PREFILL = ("frontend", "encoder", "prefill", "readback", "stage", "delivery")
DECODERS = ("full", "graph-layer")


@dataclass(slots=True)
class Range:
    decision: int
    phase: str
    start: int
    end: int
    tid: int
    calls: list = field(default_factory=list)
    work: list = field(default_factory=list)


@dataclass(slots=True)
class Call:
    start: int
    end: int
    name: str
    kind: str
    owner: Range
    failed: bool
    records: int = 0
    wrapped: bool = False


class Work(NamedTuple):
    start: int
    end: int
    kind: str
    stream: int
    size: int
    direction: int
    graph: int
    node: int
    vox_step: bool
    launch_type: int


def merged(intervals):
    """Disjoint union of half-open intervals, including across streams."""
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            if end > result[-1][1]:
                result[-1] = (result[-1][0], end)
        else:
            result.append((start, end))
    return result


def total(intervals):
    return sum(end - start for start, end in intervals)


def union(rows):
    return merged((r.start, r.end) for r in rows)


def metadata(db):
    tables = {t for t, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    require({RUNTIME, KERNEL, "StringIds", "NVTX_EVENTS"} <= tables, "need CUDA and NVTX activities")
    kinds = {t for t in tables if t.upper().startswith(PREFIX)}
    require(
        kinds <= {RUNTIME, DRIVER, KERNEL, COPY, SET, SYNC, PREFIX + "CUDA_EVENT"},
        "unsupported CUDA activity table; use node tracing",
    )
    export = unique(
        db.execute(
            "SELECT name,value FROM META_DATA_EXPORT WHERE name IN "
            "('EXPORT_SCHEMA_VERSION','EXPORT_PRODUCT_VERSION','EXPORT_PARAM_TABLES_TO_EXPORT','EXPORT_PARAM_TIMES_TO_EXPORT')"
        )
    )
    schema = export.get("EXPORT_SCHEMA_VERSION")
    product = export.get("EXPORT_PRODUCT_VERSION")
    require(
        re.fullmatch(r"3\.24\.\d+", schema or "") and re.fullmatch(r"[0-9.]+", product or ""),
        "unsupported Nsight schema or version",
    )
    require(
        export.get("EXPORT_PARAM_TABLES_TO_EXPORT") == export.get("EXPORT_PARAM_TIMES_TO_EXPORT") == "",
        "need an unfiltered export",
    )
    capture = unique(
        db.execute(
            "SELECT name,value FROM META_DATA_CAPTURE WHERE name IN "
            "('CUDA_GRAPH_TRACE_OPTIONS:MODE','CUDA_SKIP_SOME_API_CALLS')"
        )
    )
    require(capture.get("CUDA_GRAPH_TRACE_OPTIONS:MODE") == "Node", "need --cuda-graph-trace=node")
    skip = capture.get("CUDA_SKIP_SOME_API_CALLS")
    require(skip in ("true", "false"), "unknown API collection mode")
    for table in ("ENUM_CUDA_KERNEL_LAUNCH_TYPE", "ENUM_CUDA_MEMCPY_OPER", "ENUM_NSYS_EVENT_TYPE"):
        actual = unique(db.execute(f"SELECT id,name FROM {table}"))
        require(ENUMS[table].items() <= actual.items(), "unexpected enum: " + table)
        if table == "ENUM_CUDA_MEMCPY_OPER":
            require(actual.get(1) == "CUDA_MEMCPY_KIND_HTOD", "unknown host-to-device copy enum")
    return tables, dict(schema=schema, nsys=product, cuda_skip_some_api_calls=skip == "true")


def read_ranges(db):
    ticks = []
    ranges = []
    query = """
        SELECT n.start,n.end,n.globalTid,n.endGlobalTid,n.eventType,n.text,n.textId,s.value
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
        WHERE n.text GLOB 'vox.live*' OR s.value GLOB 'vox.live*' ORDER BY n.start
    """
    for start, end, tid, end_tid, event, text, key, value in db.execute(query):
        require((text is None) != (key is None), "ambiguous NVTX label")
        match = re.fullmatch(r"vox\.live\.(0|[1-9][0-9]*)\.([a-z]+)", text or value or "")
        require(
            match
            and event == 59
            and positive(tid)
            and tid & TID_MASK
            and tid & ~TID_MASK
            and end_tid in (None, tid)
            and type(start) is type(end) is int
            and 0 <= start < end,
            "malformed or incomplete live range",
        )
        require(
            not ranges or (tid == ranges[-1].tid and start >= ranges[-1].end),
            "overlapping live ranges or multiple submission threads",
        )
        i, phase = int(match[1]), match[2]
        if i == len(ticks):
            ticks.append({})
        require(
            i == len(ticks) - 1 and phase not in ticks[-1], "noncontiguous or duplicate decision range"
        )
        span = Range(i, phase, start, end, tid)
        ranges.append(span)
        ticks[-1][phase] = span
    require(len(ticks) >= 2, "need decision zero and at least one cached live decision")
    require(tuple(ticks[0]) in (PREFILL, PHASES), "incomplete or out-of-order prefill phases")
    require(all(tuple(t) == PHASES for t in ticks[1:]), "incomplete or out-of-order cached phases")
    return ranges, ticks


@lru_cache(maxsize=1024)
def api(raw):
    require(isinstance(raw, str) and raw, "missing CUDA API name")
    name = re.sub(r"(?:_(?:v[0-9]+|ptsz|ptds))+$", "", raw)
    if name in (REPLAY, "cuGraphLaunch"):
        kind = "graph"
    elif "Launch" in name and "HostFunc" not in name:
        kind = "launch"
    elif "Memcpy" in name:
        kind = "copy"
    elif "Memset" in name:
        kind = "memset"
    elif "Synchronize" in name:
        kind = "sync"
    elif "StreamWaitEvent" in name:
        kind = "wait_event"
    elif "Profiler" in name:
        kind = "profiler"
    elif "Event" in name:
        kind = "event"
    elif "Graph" in name or "Capture" in name:
        kind = "graph_setup"
    elif re.search(
        "Malloc|Alloc|Free|HostRegister|HostUnregister|MemCreate|MemRelease|MemMap|MemUnmap", name
    ):
        kind = "allocation"
    else:
        kind = "other"
    return name, kind


def driver_wrapper(runtime, driver):
    if not runtime.startswith("cuda"):
        return False
    if driver == "cu" + runtime[4:]:
        return True
    # The driver often encodes a direction or element width absent from the runtime name.
    if runtime in ("cudaMemcpy", "cudaMemcpyAsync"):
        return re.sub(r"(HtoD|DtoH|DtoD)", "", driver) == "cu" + runtime[4:]
    if runtime in ("cudaMemset", "cudaMemsetAsync"):
        return re.sub(r"D(8|16|32)", "", driver) == "cu" + runtime[4:]
    return driver == {
        "cudaLaunchKernelExC": "cuLaunchKernelEx",
        "cudaDeviceSynchronize": "cuCtxSynchronize",
        "cudaMalloc": "cuMemAlloc",
        "cudaFree": "cuMemFree",
    }.get(runtime)


def submissions(db, tables, ranges, outside, issues):
    tid = ranges[0].tid
    pid = tid & ~TID_MASK
    ends = [r.end for r in ranges]
    queries = []
    for table in (RUNTIME, DRIVER):
        if table not in tables:
            continue
        # 3.24 also stores driver calls in RUNTIME, with eventClass = 1.
        origin = "eventClass" if table == RUNTIME else "1"
        queries.append(
            f"SELECT start,end,globalTid,correlationId,nameId,returnValue,{origin} AS origin FROM {table}"
        )
    query = f"""SELECT a.start,a.end,a.globalTid,a.correlationId,s.value,a.returnValue,a.origin
        FROM ({' UNION ALL '.join(queries)}) a LEFT JOIN StringIds s ON s.id=a.nameId
        WHERE (a.globalTid & ?) = ? ORDER BY a.globalTid,a.start,a.end DESC,a.origin"""
    owners, count = {}, 0
    previous = last_tid = None
    for start, end, thread, cid, raw, rc, origin in db.execute(query, (~TID_MASK, pid)):
        require(
            type(start) is type(end) is int and 0 <= start <= end and positive(cid) and origin in (0, 1),
            "invalid API interval, class or correlation",
        )
        count += 1
        name, kind = api(raw)
        require(origin == int(not name.startswith("cuda")), "CUDA API class mismatch")
        failed = rc != 0 and not (rc == 600 and name.endswith(("EventQuery", "StreamQuery")))
        if failed:
            issues["failed_api"] += 1
        i = bisect_right(ends, start)
        owner = outside
        if thread == tid and i < len(ranges):
            r = ranges[i]
            if r.start <= start and end <= r.end:
                owner = r
            elif end > r.start:
                issues["api_crosses_range_boundary"] += 1
        if previous and last_tid == thread and start < previous.end:
            # Merge a driver wrapper, never two independent API submissions.
            require(
                origin == 1
                and end <= previous.end
                and owner is previous.owner
                and not previous.wrapped
                and driver_wrapper(previous.name, name),
                "ambiguous nested driver API",
            )
            previous.wrapped = True
            previous.failed |= failed
        else:
            previous = Call(start, end, name, kind, owner, failed)
            last_tid = thread
            owner.calls.append(previous)
        require(owners.setdefault(cid, previous) is previous, "reused process-local correlation ID")
    return owners, count


def correlate(db, tables, ranges, owners, outside, issues):
    pid = ranges[0].tid & ~TID_MASK
    counts, unassigned, endpoints = Counter(), Counter(), set()
    for table, kind, fields in (
        (KERNEL, "kernel", "0,0,graphId,s.value,launchType"),
        (COPY, "copy", "bytes,copyKind,NULL,NULL,NULL"),
        (SET, "memset", "bytes,0,NULL,NULL,NULL"),
    ):
        if table not in tables:
            continue
        join = "LEFT JOIN StringIds s ON s.id=a.shortName" if table == KERNEL else ""
        query = f"""SELECT start,end,globalPid,correlationId,deviceId,contextId,streamId,graphNodeId,{fields}
                    FROM {table} a {join} WHERE globalPid=? OR globalPid IS NULL OR (globalPid & ?) != 0"""
        for (
            start,
            end,
            proc,
            cid,
            dev,
            ctx,
            stream,
            node,
            size,
            direction,
            graph,
            symbol,
            launch,
        ) in db.execute(query, (pid, TID_MASK)):
            require(
                proc == pid and type(start) is type(end) is int and 0 <= start < end,
                "invalid GPU process or interval",
            )
            require(
                all(type(v) is int and v >= 0 for v in (dev, ctx, stream, size, direction)),
                "invalid device, context, stream or transfer",
            )
            endpoints.add((dev, ctx))
            counts[kind] += 1
            require(
                (node is None or type(node) is int and node >= 0)
                and (graph is None or type(graph) is int and graph >= 0),
                "invalid graph ID",
            )
            # Unlike KERNEL, MEMCPY/MEMSET need not have graphId in 3.24.
            node = node or 0
            graph = (graph or 0) if table == KERNEL else node >> 32
            if (node and not graph) or node >> 32 != graph:
                issues["inconsistent_graph_identifiers"] += 1
            if table == KERNEL and not symbol:
                issues["missing_kernel_name"] += 1
            op = Work(
                start,
                end,
                kind,
                stream,
                size,
                direction,
                graph,
                node,
                symbol in ("vox_step", "vx::vox_step", "vox::vox_step"),
                launch,
            )
            call = owners.get(cid)
            reason = None
            if not call:
                reason = "unknown_correlation"
            elif call.failed:
                reason = "failed_api"
            elif call.owner is outside:
                reason = "api_outside_range_or_wrong_thread"
            elif call.kind not in ("graph", "launch" if kind == "kernel" else kind):
                reason = "wrong_api_kind"
            if reason:
                unassigned[reason] += 1
                outside.work.append(op)
            else:
                call.records += 1
                if (call.kind == "graph") != bool(node):
                    issues["api_graph_provenance_mismatch"] += 1
                call.owner.work.append(op)
    require(len(endpoints) == 1, "expected one CUDA device and context")
    if unassigned:
        issues["unassigned_gpu_records"] += sum(unassigned.values())
    for call in outside.calls:
        if call.kind in ("launch", "graph", "copy", "memset"):
            issues["unscoped_submission"] += 1
    for span in ranges:
        for call in span.calls:
            if call.kind in ("launch", "graph") and not call.records:
                issues["launch_without_activity"] += 1
            elif call.kind == "launch" and call.records > 1:
                issues["multiple_kernels_per_direct_launch"] += 1
    # These records can be nested in the CPU API. Never include them in GPU busy time.
    sync = Counter()
    # In schema 3.24.8 a CUDA_EVENT record describes a cudaEventRecord API,
    # not a device duration. Its timestamp may be zero. Validate ownership,
    # report it, and don't count it twice in the CUDA event diagnostic.
    event_table = PREFIX + "CUDA_EVENT"
    if event_table in tables:
        seen = set()
        for cid, dev, context, stream, eid in db.execute(
            f"SELECT correlationId,deviceId,contextId,streamId,eventId FROM {event_table} WHERE globalPid=?",
            (pid,),
        ):
            call = owners.get(cid)
            require(
                call is not None
                and call.name
                in (
                    "cudaEventRecord",
                    "cudaEventRecordWithFlags",
                    "cuEventRecord",
                    "cuEventRecordWithFlags",
                )
                and not call.failed
                and cid not in seen
                and dev == 0
                and positive(context)
                and positive(stream)
                and positive(eid),
                "uncorrelated or invalid CUDA event marker",
            )
            seen.add(cid)
            sync["event_markers"] += 1
    if SYNC in tables:
        for start, end, cid in db.execute(
            f"SELECT start,end,correlationId FROM {SYNC} WHERE globalPid=?", (pid,)
        ):
            require(type(start) is type(end) is int and 0 <= start <= end, "invalid synchronization")
            if cid in owners:
                sync["correlated"] += 1
            elif start >= ranges[-1].end:
                sync["unlinked_after_last_range"] += 1
            else:
                sync["unlinked"] += 1
                issues["unlinked_sync"] += 1
    return counts, unassigned, sync


def diagnostics(db, tables, pid, cuda, issues):
    warnings, collected = Counter(), {}
    nvtx = db.execute(
        "SELECT count(*) FROM NVTX_EVENTS WHERE (globalTid & ?)=?", (~TID_MASK, pid)
    ).fetchone()[0]
    if "DIAGNOSTIC_EVENT" in tables:
        for severity, text in db.execute(
            "SELECT severity,text FROM DIAGNOSTIC_EVENT WHERE globalPid=? OR globalPid IS NULL", (pid,)
        ):
            if (
                severity not in (1, 2, 4)
                or not text
                or re.search(
                    r"lost|dropped|overflow|truncated|incomplete|loss|missing|failed", text, re.I
                )
            ):
                issues["possible_trace_loss_or_error"] += 1
                continue
            if severity == 2:
                if text.startswith("Not all ") and "events might have been collected" in text:
                    warnings["possible_partial_collection"] += 1
                elif text.startswith("Installed CUDA driver version"):
                    warnings["driver_compatibility"] += 1
                else:
                    issues["unknown_profiler_warning"] += 1
            match = re.fullmatch(r"Number of (NVTX|CUDA) events collected:\s*([0-9]+)\.", text)
            if match:
                require(match[1] not in collected, "duplicate event count diagnostic")
                collected[match[1]] = int(match[2])
    expected = dict(NVTX=nvtx, CUDA=cuda)
    if any(expected[key] != value for key, value in collected.items()):
        issues["diagnostic_event_count_mismatch"] += 1
    if set(collected) != set(expected):
        warnings["missing_event_count_diagnostic"] += 1
    return dict(warnings=warnings, exported=expected, collected=collected)


def fill_ticks(delay_ms):
    # _Chain in vox.audio_graph switches before a step once W-1 keys are resident.
    return (749 - 4 * len(prompt(delay_ms // 80)) + 3) // 4


def check_ticks(ticks, audio, decoder, delay_ms, issues):
    """Check the recorded schedules for the two-by-two experiment, not device state."""
    first_replay = 1 + fill_ticks(delay_ms)
    observed = set()
    audio_nodes = decoder_nodes = stream = io_stream = None
    # Exact-length fill uses a *different executable* for each valid width;
    # only the steady 753-column graph should repeat.
    bank = audio in ("exact", "fused")
    fill_graphs = set()
    last_end = 0
    if any(w.vox_step for span in ticks[0].values() for w in span.work):
        issues["vox_step_outside_decoder"] += 1
    for phase in ("encoder", "prefill" if "prefill" in ticks[0] else "decoder"):
        if not any(w.kind == "kernel" for w in ticks[0][phase].work):
            issues["missing_prefill_activity"] += 1
    for i, tick in enumerate(ticks[1:], 1):
        enc, dec = tick["encoder"], tick["decoder"]
        if not any(w.kind == "kernel" for w in enc.work):
            issues["missing_encoder_kernel"] += 1
        replays = sum(c.kind == "graph" for c in enc.calls)
        if audio and replays != int(bank or audio == "graph" and i >= first_replay):
            issues["unexpected_audio_replay_count"] += 1
        if replays:
            nodes = sorted((w.node, w.kind) for w in enc.work if w.node)
            graph_id = nodes[0][0] >> 32 if nodes else 0
            during_fill = bank and i < first_replay
            if not during_fill and audio_nodes is None:
                audio_nodes = nodes
            if (
                replays != 1
                or not any(kind == "kernel" for _, kind in nodes)
                or (not during_fill and nodes != audio_nodes)
                or graph_id in fill_graphs
                or len({n for n, _ in nodes}) != len(nodes)
                or len({n >> 32 for n, _ in nodes}) != 1
            ):
                issues["missing_or_changed_audio_graph_nodes"] += 1
            if during_fill:
                fill_graphs.add(graph_id)
        if any(w.vox_step for r in tick.values() if r is not dec for w in r.work):
            issues["vox_step_outside_decoder"] += 1
        for phase, size, direction in (("stage", STAGE_BYTES, 8), ("readback", 4, 2)):
            ops = tick[phase].work
            if len(ops) != 1 or (ops[0].kind, ops[0].size, ops[0].direction) != (
                "copy",
                size,
                direction,
            ):
                issues["unexpected_" + phase + "_activity"] += 1
        calls = [c.name for c in dec.calls if c.kind in ("graph", "launch", "copy", "memset")]
        work = sorted(dec.work)
        if not work or not all(w.vox_step for w in work):
            issues["missing_or_extra_decoder_activity"] += 1
            continue
        stage, readback = tick["stage"].work, tick["readback"].work
        if len(stage) == len(readback) == 1:
            if io_stream is None:
                io_stream = stage[0].stream
            if (
                stage[0].stream != io_stream
                or readback[0].stream != io_stream
                or stage[0].end > work[0].start
                or work[-1].end > readback[0].start
            ):
                issues["stage_decoder_readback_stream_or_order"] += 1
        if (
            calls == [DIRECT]
            and len(work) == 1
            and work[0].launch_type == COOPERATIVE
            and not (work[0].graph or work[0].node)
        ):
            observed.add("full")
        elif calls == [REPLAY] and len(work) == REAL.layers:
            graph = work[0].graph
            nodes = [w.node for w in work]
            if decoder_nodes is None:
                decoder_nodes = nodes
            if (
                not graph
                or nodes != decoder_nodes
                or nodes != [(graph << 32) + j for j in range(REAL.layers)]
                or not all(w.graph == graph and w.launch_type in (ORDINARY, COOPERATIVE) for w in work)
            ):
                issues["incorrect_decoder_graph_nodes"] += 1
            else:
                observed.add("graph-layer")
        else:
            issues["unexpected_decoder_schedule"] += 1
        for w in work:
            if stream is None:
                stream = w.stream
            if w.stream != stream or w.start < last_end:
                issues["decoder_stream_or_order_changed"] += 1
            last_end = w.end
    if len(observed) != 1 or decoder and observed != {decoder}:
        issues["decoder_mode_mismatch"] += 1
    ids = fill_graphs | ({audio_nodes[0][0] >> 32} if audio_nodes else set())
    if decoder_nodes and (decoder_nodes[0] >> 32) in ids:
        issues["shared_encoder_decoder_graph_id"] += 1
    return sorted(observed)


def gpu_summary(work, active=None):
    if active is None:
        active = union(work)
    busy = total(active)
    span = active[-1][1] - active[0][0] if active else 0
    summed = sum(w.end - w.start for w in work)
    counts = Counter(w.kind for w in work)
    graph = Counter(w.kind for w in work if w.node)
    directions = Counter()
    sizes = Counter()
    for w in work:
        if w.kind == "copy":
            direction = {1: "H2D", 2: "D2H", 8: "D2D"}.get(w.direction, "other")
            directions[direction] += 1
            sizes[direction] += w.size
    return dict(
        kernels=counts["kernel"],
        copies=counts["copy"],
        memsets=counts["memset"],
        copy_counts=directions,
        copy_bytes=sizes,
        memset_bytes=sum(w.size for w in work if w.kind == "memset"),
        union_ns=busy,
        sum_ns=summed,
        overlap_excess_ns=summed - busy,
        span_ns=span,
        gap_ns=span - busy,
        union_by_kind_ns={k: total(union(w for w in work if w.kind == k)) for k in counts},
        vox_step=sum(w.vox_step for w in work),
        cooperative=sum(w.launch_type == COOPERATIVE for w in work),
        streams=sorted({w.stream for w in work}),
        graph_ids=sorted({w.graph for w in work if w.graph}),
        graph_node_executions=graph,
        distinct_graph_nodes=len({w.node for w in work if w.node}),
        graph_union_ns=total(union(w for w in work if w.node)) if graph else 0,
        non_graph={k: counts[k] - graph[k] for k in counts},
        non_graph_union_ns=total(union(w for w in work if not w.node)) if graph else busy,
    )


def api_summary(calls):
    kinds = Counter(c.kind for c in calls)
    return dict(
        counts=kinds,
        union_ns=total(union(calls)),
        nested_driver_calls=sum(c.wrapped for c in calls),
        submissions_without_assigned_records=Counter(
            c.kind for c in calls if not c.records and c.kind in ("copy", "memset", "graph", "launch")
        ),
        union_by_kind_ns={k: total(union(c for c in calls if c.kind == k)) for k in kinds},
    )


def phase_summary(spans):
    api_stats = api_summary([c for r in spans for c in r.calls])
    host = sum(r.end - r.start for r in spans)
    gpu = gpu_summary([w for r in spans for w in r.work])
    return dict(
        ranges=len(spans),
        host_ns=host,
        host_non_api_ns=host - api_stats["union_ns"],
        api=api_stats,
        gpu=gpu,
        mean_ms=dict(host=host / len(spans) / 1e6, gpu_union=gpu["union_ns"] / len(spans) / 1e6),
    )


def section(ticks, all_busy):
    if not ticks:
        return None
    spans = [r for tick in ticks for r in tick.values()]
    start, end = spans[0].start, spans[-1].end
    wall = end - start
    phases = {k: phase_summary([t[k] for t in ticks]) for k in ticks[0]}
    host = sum(p["host_ns"] for p in phases.values())
    work = [w for r in spans for w in r.work]
    gpu = gpu_summary(work)
    tick_ns = sum(t["delivery"].end - t["frontend"].start for t in ticks)
    # A separate wall-coverage question: clip *all* process activity to this
    # host window, irrespective of attribution (e.g. asynchronous prefix work).
    coverage = [(max(start, a), min(end, b)) for a, b in all_busy if a < end and b > start]
    sync = union(c for r in spans for c in r.calls if c.kind == "sync")
    overlap = total(coverage) + total(sync) - total(merged(coverage + sync))
    return dict(
        decisions=len(ticks),
        first=spans[0].decision,
        last=spans[-1].decision,
        wall_ns=wall,
        host_ns=host,
        host_gap_ns=wall - host,
        between_decisions_ns=wall - tick_ns,
        within_decision_gap_ns=tick_ns - host,
        wall_gpu_covered_ns=total(coverage),
        wall_gpu_uncovered_ns=wall - total(coverage),
        sync_api_ns=total(sync),
        sync_gpu_overlap_ns=overlap,
        gpu=gpu,
        cross_phase_overlap_excess_ns=sum(p["gpu"]["union_ns"] for p in phases.values())
        - gpu["union_ns"],
        phases=phases,
        encoder_replay_ticks=sum(
            any(w.node and w.kind == "kernel" for w in t["encoder"].work) for t in ticks
        ),
        decoder_replay_ticks=sum(
            any(w.node and w.kind == "kernel" for w in t["decoder"].work)
            for t in ticks
            if "decoder" in t
        ),
        decoder_direct_ticks=sum(
            any(c.name == DIRECT and c.records == 1 for c in t["decoder"].calls)
            for t in ticks
            if "decoder" in t
        ),
        mean_ms=dict(
            decision_envelope=tick_ns / len(ticks) / 1e6, gpu_union=gpu["union_ns"] / len(ticks) / 1e6
        ),
    )


def decision_row(tick, section_name):
    phases = {}
    for name, r in tick.items():
        counts = Counter(w.kind for w in r.work)
        phases[name] = dict(
            host_ns=r.end - r.start,
            gpu_union_ns=total(union(r.work)),
            kernels=counts["kernel"],
            copies=counts["copy"],
            memsets=counts["memset"],
            graph_launches=sum(c.kind == "graph" for c in r.calls),
            graph_ids=sorted({w.graph for w in r.work if w.graph}),
            graph_nodes=sum(bool(w.node) for w in r.work),
        )
    return dict(
        decision=tick["frontend"].decision,
        section=section_name,
        envelope_ns=tick["delivery"].end - tick["frontend"].start,
        gpu_union_ns=total(union(w for r in tick.values() for w in r.work)),
        phases=phases,
    )


def analyze(db, *, audio=None, decoder=None, ticks=None, drain_ticks=None, delay_ms=480):
    """Analyze an open SQLite database. All times are integer ns unless suffixed _ms."""
    require(
        audio in (None, "eager", "graph", "exact", "fused") and decoder in (None, *DECODERS), "invalid expected schedule"
    )
    require(delay_ms in (480, 400, 320, 240), "invalid delay")
    tables, info = metadata(db)
    ranges, decisions = read_ranges(db)
    issues = Counter()
    cached = decisions[1:]
    # The labels do not encode EOF. Never silently pool the padded tail with real PCM.
    if drain_ticks is None and ticks is None:
        issues["unknown_drain_boundary"] += 1
        steady, drain = [], []
    else:
        if drain_ticks is None:
            drain_ticks = 0
        require(
            type(drain_ticks) is int and 0 <= drain_ticks < len(cached),
            "need at least one non-drain cached tick",
        )
        split = len(cached) - drain_ticks
        steady, drain = cached[:split], cached[split:]
        require(ticks is None or positive(ticks) and ticks == len(steady), "steady tick count mismatch")
    outside = Range(-1, "outside", 0, 0, 0)
    owners, num_api = submissions(db, tables, ranges, outside, issues)
    counts, unassigned, sync = correlate(db, tables, ranges, owners, outside, issues)
    del owners
    info["diagnostics"] = diagnostics(
        db, tables, ranges[0].tid & ~TID_MASK, num_api + sum(counts.values()), issues
    )
    observed = check_ticks(decisions, audio, decoder, delay_ms, issues)
    work = [w for r in ranges + [outside] for w in r.work]
    all_busy = union(work)
    sections = {"prefill": decisions[:1], "steady": steady, "drain": drain}
    if not steady:
        sections["cached_unclassified"] = cached
    summaries = {name: section(group, all_busy) for name, group in sections.items()}
    if steady and audio in ("graph", "exact", "fused") and not summaries["steady"]["encoder_replay_ticks"]:
        issues["no_steady_audio_replay_observed"] += 1
    # Compare identical indices for both audio arms, not the whole eager arm
    # against only the graph arm's (potentially much shorter) replay region.
    fill = fill_ticks(delay_ms)
    windows = {}
    if len(steady) > fill:
        windows = dict(filling=section(steady[:fill], all_busy), full=section(steady[fill:], all_busy))
    result = dict(
        status="FLAGGED" if issues else "OK",
        issues=issues,
        metadata=info,
        scope="Instrumented live trace. Recorded work only; not proof of completeness, cache state, accuracy or latency.",
        expected=dict(
            audio=audio, decoder=decoder, delay_ms=delay_ms, ticks=ticks, drain_ticks=drain_ticks
        ),
        observed_decoders=observed,
        process_gpu=gpu_summary(work, all_busy),
        synchronization_records=sync,
        outside=dict(api=api_summary(outside.calls), gpu=gpu_summary(outside.work)),
        unassigned_gpu_records=len(outside.work),
        unassigned_reasons=unassigned,
        decisions=[decision_row(t, name) for name, group in sections.items() for t in group],
        steady_by_encoder_window=windows,
        **summaries,
    )
    return result


def replay_log(path):
    """Check the trace run's own client log; do not include user text, arguments or paths."""
    from vox.live import Layout

    raw = Path(path).read_bytes()
    log = json.loads(raw, object_pairs_hook=unique)
    require(
        isinstance(log, dict)
        and log.get("profile") == "trace"
        and log.get("status") == "COMPLETE"
        and log.get("complete") is True
        and log.get("warmup") is True,
        "need a complete, warm trace replay log",
    )
    layout = Layout(log["delay_ms"])
    rows, ids, samples = log["ticks"], log["ids"], log["samples"]
    require(
        positive(samples) and len(rows) == len(ids) >= 2 and EOS not in ids[:-1],
        "invalid replay length or EOS",
    )
    drain = 0
    for i, (row, token) in enumerate(zip(rows, ids)):
        end = layout.bounds(i)[1]
        require(
            row["index"] == i
            and row["position"] == layout.prefix + i - 1
            and row["required"] == end
            and row["draining"] is (end > samples)
            and row["token"] == token
            and type(token) is int
            and 0 <= token < REAL.vocab,
            "nonadvancing or inconsistent replay log",
        )
        drain += row["draining"]
    n = len(rows) - 1
    require(n > drain and log["model_revision"] == REV, "no steady ticks or wrong model")
    require(log["encoder"] in ("eager", "graph", "exact", "fused") and log["mode"] in DECODERS, "unknown profile schedule")
    require(
        log["clock"] in ("burst", "paced") and log["frontend"] in ("processor", "cached", "cuda"),
        "unknown replay clock or frontend",
    )
    if log["encoder"] in ("graph", "exact", "fused"):
        audio = log["audio"]
        bank = log["encoder"] != "graph"
        fill = fill_ticks(layout.delay_ms)
        require(
            audio["encoder_positions"] == 4 * (layout.prefix + n)
            and audio["staged_continuations"] == n
            and audio["replays"] == (n if bank else max(0, n - fill))
            and audio["eager_fill_ticks"] + audio["replays"] == n
            and (not bank or (audio["captures"] == 1 + fill and audio["fill_replays"] == min(n, fill))),
            "inconsistent audio graph host counters",
        )
    hashes = {key: log[key] for key in ("binary_sha256", "pcm_f32le_sha256", "protocol")}
    require(all(re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values()), "invalid replay hashes")
    info = dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        **hashes,
        ids_sha256=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest(),
        clock=log["clock"],
        frontend=log["frontend"],
        model_revision=REV,
        first_cached_position=layout.prefix,
        last_cached_position=layout.prefix + n - 1,
    )
    expected = dict(
        audio=log["encoder"],
        decoder=log["mode"],
        ticks=n - drain,
        drain_ticks=drain,
        delay_ms=layout.delay_ms,
    )
    return info, expected


def profile(path, *, replay=None, **kwargs):
    path = Path(path).resolve(strict=True)
    log = None
    if replay is None and path.with_suffix(".json").is_file():
        replay = path.with_suffix(".json")
    if replay is not None:
        log, expected = replay_log(replay)
        for key, value in expected.items():
            require(kwargs.get(key) in (None, value), f"{key} disagrees with replay log")
        kwargs.update(expected)
    require(
        not any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")),
        "need a closed SQLite export",
    )
    before = path.stat()
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA temp_store=MEMORY")
        require(db.execute("PRAGMA quick_check").fetchall() == [("ok",)], "damaged SQLite export")
        result = analyze(db, **{k: v for k, v in kwargs.items() if v is not None})
    after = path.stat()
    require(
        (before.st_size, before.st_mtime_ns, before.st_ino)
        == (after.st_size, after.st_mtime_ns, after.st_ino),
        "export changed during analysis",
    )
    result["sqlite_sha256"] = digest
    result["replay_log"] = log
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new JSON output (never overwritten)")
    parser.add_argument(
        "--replay",
        type=Path,
        help="bench.live_replay trace JSON (default: sibling with the same stem if present)",
    )
    parser.add_argument(
        "--audio", choices=("eager", "graph", "exact", "fused"), help="check the expected encoder replay schedule"
    )
    parser.add_argument("--decoder", choices=DECODERS, help="check the expected decoder")
    parser.add_argument("--ticks", type=int, help="require this many cached, non-drain ticks")
    parser.add_argument(
        "--drain-ticks", type=int, help="number of trailing padded ticks; use 0 for a no-drain capture"
    )
    parser.add_argument(
        "--delay-ms", type=int, choices=(480, 400, 320, 240), help="default: replay log or 480"
    )
    args = parser.parse_args(argv)
    try:
        result = profile(
            args.sqlite,
            replay=args.replay,
            audio=args.audio,
            decoder=args.decoder,
            ticks=args.ticks,
            drain_ticks=args.drain_ticks,
            delay_ms=args.delay_ms,
        )
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(
        result["status"],
        len(result["decisions"]) - 1,
        "cached ticks;",
        result["unassigned_gpu_records"],
        "unassigned GPU records; issues:",
        dict(result["issues"]),
        "warnings:",
        dict(result["metadata"]["diagnostics"]["warnings"]),
    )
    if result["status"] != "OK":
        return 1
    steady = result["steady"]
    n = steady["decisions"]
    print(f"Instrumented means per steady decision (n={n}); host and GPU times may overlap.")
    print("Phase       Host ms    Sync ms    GPU union ms    Kernels    Copies    Memsets")
    for phase, stats in steady["phases"].items():
        means, gpu = stats["mean_ms"], stats["gpu"]
        sync = stats["api"]["union_by_kind_ns"].get("sync", 0) / n / 1e6
        print(
            f"{phase:10s}{means['host']:9.4f}{sync:11.4f}{means['gpu_union']:16.4f}"
            f"{gpu['kernels']/n:11.2f}{gpu['copies']/n:10.2f}{gpu['memsets']/n:11.2f}"
        )
    print(
        "Replay ticks: encoder",
        steady["encoder_replay_ticks"],
        "decoder",
        steady["decoder_replay_ticks"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
