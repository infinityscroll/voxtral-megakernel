"""Inventory the four dedicated scripts/trace.sh captures (CPU only, read-only).

The unit of attribution is a successful CPU submission, not a GPU time bin.
GPU times only check device order, including the two *outside* copies. This
checks the records present in a specific Nsight export, not losslessness,
kernel arguments, token values in device memory, or numerical correctness.
"""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import NamedTuple
from uuid import UUID

from vox.contract import EOS, REAL, REV, prompt


class Arm(NamedTuple):
    api: str
    submissions: int
    kernels: tuple  # in order per submission: None = vox_step, int = node<phase>
    launch_types: tuple


class Step(NamedTuple):
    label: str
    stage: sqlite3.Row
    kernels: list
    stop: sqlite3.Row
    sync: sqlite3.Row


DIRECT, REPLAY = "cudaLaunchCooperativeKernel", "cudaGraphLaunch"
ORDINARY, COOPERATIVE = 1, 2
PHASES = (0,) + (1, 2, 3, 4, 5, 6) * REAL.layers + (7, 8)
SHORT_PHASES = (0,) + (1, 9, 4, 5, 6) * REAL.layers + (7, 8)
PHASE_NAMES = (
    "embedding",
    "project",
    "scores",
    "context",
    "attention residual",
    "feedforward",
    "down residual",
    "vocabulary",
    "select",
    "local attention",
)
ARMS = {
    "full": Arm(DIRECT, 1, (None,), (COOPERATIVE,)),
    "layerwise": Arm(DIRECT, REAL.layers, (None,), (COOPERATIVE,)),
    # Nsight can label replayed vox_step nodes REGULAR even though capture
    # used cudaLaunchCooperativeKernel. Report the observed enum, not an inference.
    "graph-layer": Arm(REPLAY, 1, (None,) * REAL.layers, (ORDINARY, COOPERATIVE)),
    "graph": Arm(REPLAY, 1, PHASES, (ORDINARY,)),
}
MODES = tuple(ARMS)
STAGE_BYTES = 2 * REAL.width  # one BF16 projected row
TID_MASK = (1 << 24) - 1
PREFIX = "CUPTI_ACTIVITY_KIND_"
RUNTIME, DRIVER, KERNEL, COPY, SYNC = (
    PREFIX + s for s in ("RUNTIME", "DRIVER", "KERNEL", "MEMCPY", "SYNCHRONIZATION")
)
WRAPPERS = {"cuLaunchCooperativeKernel": DIRECT, "cuGraphLaunch": REPLAY}
ACTIVITY = {
    DIRECT: KERNEL,
    REPLAY: KERNEL,
    "cudaMemcpyAsync": COPY,
    "cudaStreamSynchronize": SYNC,
    "cudaDeviceSynchronize": SYNC,
}
ENUMS = {
    "ENUM_NSYS_EVENT_TYPE": {59: "NvtxPushPopRange", 75: "NvtxDomainCreate"},
    "ENUM_NSYS_EVENT_CLASS": {
        0: "TRACE_PROCESS_EVENT_CUDA_RUNTIME",
        1: "TRACE_PROCESS_EVENT_CUDA_DRIVER",
    },
    "ENUM_CUDA_KERNEL_LAUNCH_TYPE": {
        1: "CUDA_KERNEL_LAUNCH_TYPE_REGULAR",
        2: "CUDA_KERNEL_LAUNCH_TYPE_COOPERATIVE_SINGLE_DEVICE",
    },
    "ENUM_CUDA_MEMCPY_OPER": {2: "CUDA_MEMCPY_KIND_DTOH", 8: "CUDA_MEMCPY_KIND_DTOD"},
    "ENUM_CUDA_MEM_KIND": {1: "CUDA_MEMOPR_MEMORY_KIND_PINNED", 2: "CUDA_MEMOPR_MEMORY_KIND_DEVICE"},
    "ENUM_CUPTI_STREAM_TYPE": {
        2: "CUPTI_ACTIVITY_STREAM_CREATE_FLAG_NON_BLOCKING",
        3: "CUPTI_ACTIVITY_STREAM_CREATE_FLAG_NULL",
    },
    "ENUM_CUPTI_SYNC_TYPE": {
        2: "CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_STREAM_WAIT_EVENT",
        3: "CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_STREAM_SYNCHRONIZE",
        4: "CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_CONTEXT_SYNCHRONIZE",
    },
    "ENUM_DIAGNOSTIC_SEVERITY_LEVEL": {1: "Info", 2: "Warning", 3: "Error", 4: "Verbose"},
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    pairs = list(pairs)
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate key or ID")
    return result


def one(rows, label):
    rows = list(rows)
    require(len(rows) == 1, f"missing or ambiguous {label}")
    return rows[0]


def positive(x):
    return type(x) is int and x > 0


def valid_uuid(value):
    if not isinstance(value, str):
        return False
    parsed = UUID(value)
    return str(parsed) == value and parsed.int != 0


def token_log(raw, mode):
    log = json.loads(raw, object_pairs_hook=unique)
    require(isinstance(log, dict) and log["mode"] == mode, "wrong mode in token log")
    n, positions, ids = log["cached_steps"], log["positions"], log["ids"]
    prefix = len(prompt())
    require(positive(n) and n >= 2 and positive(log["audio_rows"]), "invalid step or audio count")
    cap = min(REAL.max_position, log["audio_rows"])
    require(
        prefix + n + 1 <= cap
        and positions == list(range(prefix, prefix + n))
        and all(type(p) is int for p in positions),
        "invalid logged positions",
    )
    require(
        isinstance(ids, list)
        and len(ids) == n + 1
        and EOS not in ids[:-1]
        and all(type(t) is int and 0 <= t < REAL.vocab for t in ids),
        "invalid logged IDs",
    )
    require(
        log["stop"] == ("eos" if ids[-1] == EOS else "audio-cap")
        and (ids[-1] == EOS or prefix + len(ids) == cap),
        "invalid stop condition",
    )
    require(
        log["model_revision"] == REV
        and re.fullmatch("[a-f0-9]{40}", log["revision"])
        and all(re.fullmatch("[a-f0-9]{64}", log[k]) for k in ("binary_sha256", "clip_sha256"))
        and type(log["factor"]) is int
        and log["factor"] >= 0
        and all(isinstance(log[k], str) and log[k] for k in ("clip", "device")),
        "invalid run identity",
    )
    return log


def metadata(db, log):
    tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    activities = {t for t in tables if t.upper().startswith(PREFIX)}
    require({RUNTIME, KERNEL, COPY, SYNC} <= activities, "missing CUDA activity table")
    require(activities <= {RUNTIME, DRIVER, KERNEL, COPY, SYNC}, "unsupported extra CUDA activity table")
    for table, expected in ENUMS.items():
        actual = unique(db.execute(f"SELECT id,name FROM {table}"))
        require(expected.items() <= actual.items(), f"unknown enum: {table}")
    export = unique(db.execute("SELECT name,value FROM META_DATA_EXPORT"))
    mode = log["mode"]
    require(
        export["EXPORT_SCHEMA_VERSION"] == "3.24.8"
        and export["EXPORT_PRODUCT_VERSION"] == "2025.6.3.541",
        "unsupported Nsight schema or version",
    )
    require(
        export["EXPORT_PARAM_INPUT_FILE"] == mode + ".nsys-rep"
        and export["EXPORT_PARAM_OUTPUT_FILE"] == mode + ".sqlite"
        and export["EXPORT_PARAM_TABLES_TO_EXPORT"] == export["EXPORT_PARAM_TIMES_TO_EXPORT"] == "",
        "wrong or filtered Nsight export",
    )
    # Do not read or publish the process environment embedded in these files.
    args = unique(
        db.execute("SELECT name,value FROM META_DATA_CAPTURE WHERE name GLOB 'PROCESS_0:ARGUMENT_*'")
    )
    command = ["-m", "bench.demo", "--trace", "--mode", mode, "--factor", str(log["factor"])]
    require(
        args == {f"PROCESS_0:ARGUMENT_{i}": arg for i, arg in enumerate(command)},
        "capture command mismatch",
    )
    capture = unique(
        db.execute(
            "SELECT name,value FROM META_DATA_CAPTURE WHERE name IN "
            "('CUDA_GRAPH_TRACE_OPTIONS:MODE','PROFILING_SESSION_UUID','CUDA_SKIP_SOME_API_CALLS')"
        )
    )
    require(capture["CUDA_GRAPH_TRACE_OPTIONS:MODE"] == "Node", "need node-level graph tracing")
    session = capture["PROFILING_SESSION_UUID"]
    require(valid_uuid(session), "invalid profiling session UUID")
    skip = capture["CUDA_SKIP_SOME_API_CALLS"]
    require(skip in ("true", "false"), "unknown API collection mode")
    info = dict(
        session_uuid=session,
        schema=export["EXPORT_SCHEMA_VERSION"],
        nsys=export["EXPORT_PRODUCT_VERSION"],
        cuda_skip_some_api_calls=skip == "true",
    )
    names = unique(db.execute("SELECT id,value FROM StringIds"))
    require(
        all(type(k) is int and k >= 0 and isinstance(v, str) for k, v in names.items()),
        "invalid string table",
    )
    return activities, names, info


def step_ranges(db, names, positions):
    ranges, events = [], Counter()
    for lo, hi, text, key, tid, end_tid, event in db.execute(
        "SELECT start,end,text,textId,globalTid,endGlobalTid,eventType FROM NVTX_EVENTS ORDER BY start"
    ):
        require(positive(tid) and tid & TID_MASK, "invalid NVTX thread")
        events[tid & ~TID_MASK] += 1
        require((text is None) != (key is None), "ambiguous NVTX label")
        label = text if key is None else names.get(key)
        require(isinstance(label, str), "unknown NVTX label")
        if event == 75 and not label.startswith("vox.step"):
            continue  # domain creation, not a range
        require(
            event == 59
            and re.fullmatch(r"vox\.step\.[0-9]+", label)
            and end_tid in (None, tid)
            and type(lo) is type(hi) is int
            and 0 <= lo < hi,
            "malformed or incomplete NVTX step",
        )
        require(
            not ranges or (tid == ranges[-1][3] and lo >= ranges[-1][1]),
            "overlapping steps or multiple submission threads",
        )
        ranges.append((lo, hi, label, tid))
    require(
        [r[2] for r in ranges] == [f"vox.step.{p}" for p in positions],
        "NVTX positions disagree with log",
    )
    tid = ranges[0][3]
    return ranges, tid, events[tid & ~TID_MASK]


@dataclass
class Submission:
    name: str
    start: int
    end: int
    wrapped: bool = False
    records: list = field(default_factory=list)


def submissions(db, tables, names, tid):
    pid = tid & ~TID_MASK
    api = []
    for table in (RUNTIME, DRIVER):
        if table not in tables:
            continue
        # In 3.24.8 even driver calls can be in RUNTIME (eventClass=1).
        kind = "eventClass"
        if table == DRIVER and kind not in {r[1] for r in db.execute(f"PRAGMA table_info({table})")}:
            kind = "1"
        for start, end, thread, cid, key, rc, origin in db.execute(
            f"SELECT start,end,globalTid,correlationId,nameId,returnValue,{kind} FROM {table}"
        ):
            require(positive(thread), "invalid API thread")
            if thread & ~TID_MASK != pid:
                continue
            require(
                thread == tid
                and type(start) is type(end) is int
                and 0 <= start < end
                and rc == 0
                and positive(cid),
                "wrong thread, failed API or invalid interval/correlation",
            )
            name = re.sub(r"(?:_(?:v[0-9]+|ptsz|ptds))+$", "", names.get(key, ""))
            driver = name in WRAPPERS or name == "cuProfilerStart"
            require(origin == int(driver) and (table != DRIVER or driver), "wrong API class")
            api.append((start, end, origin, cid, name))

    calls, owners = [], {}
    for lo, hi, origin, cid, name in sorted(api, key=lambda a: (a[0], -a[1], a[2])):
        if name in WRAPPERS:
            require(
                calls
                and not calls[-1].wrapped
                and calls[-1].name == WRAPPERS[name]
                and calls[-1].start <= lo < hi <= calls[-1].end,
                "ambiguous nested driver wrapper",
            )
            calls[-1].wrapped = True
        else:
            require(not calls or lo >= calls[-1].end, "overlapping runtime submissions")
            calls.append(Submission(name, lo, hi))
        require(owners.setdefault(cid, calls[-1]) is calls[-1], "reused process correlation ID")
    return calls, owners, len(api)


def correlate(db, pid, owners):
    """Resolve every target-process activity before comparing any GPU times."""
    trailing, counts = [], Counter()
    for table in (KERNEL, COPY, SYNC):
        for row in db.execute(f"SELECT * FROM {table} ORDER BY start"):
            proc, cid = row["globalPid"], row["correlationId"]
            require(positive(proc) and not proc & TID_MASK, "invalid activity process")
            if proc != pid:
                continue
            counts[table] += 1
            require(
                positive(cid)
                and type(row["start"]) is type(row["end"]) is int
                and 0 <= row["start"] < row["end"],
                "invalid activity interval or correlation",
            )
            call = owners.get(cid)
            if call is None and table == SYNC:
                trailing.append(row)
                continue
            require(call and ACTIVITY.get(call.name) == table, "unowned or wrong-kind CUDA activity")
            require(
                not call.records or cid == call.records[0]["correlationId"], "split wrapper correlation"
            )
            if table == SYNC:  # CPU wait interval, not GPU kernel/copy execution
                require(call.start <= row["start"] < row["end"] <= call.end, "sync outside its API")
            call.records.append(row)
    return trailing, counts


def arm_for(mode, short=False):
    if short and mode in ("graph", "graph-compact"):
        return Arm(REPLAY, 1, SHORT_PHASES, (ORDINARY,))
    return ARMS[mode]


def schedule(calls, ranges, mode, short=False):
    """Exactly the API sequence in Study.run. Only the launches are inside NVTX."""
    calls = iter(calls)
    arm = arm_for(mode, short)

    def take(name, lo, hi, count=1):
        call = next(calls, None)
        require(
            call and call.name == name and lo <= call.start < call.end <= hi,
            f"{label}: missing, extra or out-of-range API (expected {name})",
        )
        require(
            len(call.records) == count,
            f"{label}: {name} owns {len(call.records)} activities, expected {count}",
        )
        return call.records

    steps, prev, label = [], 0, "start"
    take("cuProfilerStart", 0, ranges[0][0], 0)
    for i, (lo, hi, label, _) in enumerate(ranges):
        next_lo = ranges[i + 1][0] if i + 1 < len(ranges) else float("inf")
        (stage,) = take("cudaMemcpyAsync", prev, lo)
        kernels = []
        for _ in range(arm.submissions):
            kernels.extend(take(arm.api, lo, hi, len(arm.kernels)))
        (stop,) = take("cudaMemcpyAsync", hi, next_lo)
        (sync,) = take("cudaStreamSynchronize", hi, next_lo)
        steps.append(Step(label, stage, kernels, stop, sync))
        prev = hi
    (finish,) = take("cudaDeviceSynchronize", prev, float("inf"))
    require(next(calls, None) is None, "unscoped CUDA API after capture")
    return steps, finish


def hardware(db, tid, endpoint, io_stream, log):
    dev, ctx, stream = endpoint
    global_pid = tid & ~TID_MASK
    pid, vm = (global_pid >> 24) & TID_MASK, global_pid >> 48
    process = one(db.execute("SELECT pid FROM PROCESSES WHERE globalPid=?", (global_pid,)), "process")
    require(pid and process[0] == pid, "wrong process mapping")
    cuda = one(db.execute("SELECT * FROM TARGET_INFO_CUDA_DEVICE WHERE pid=?", (pid,)), "CUDA device")
    gpu = one(
        db.execute("SELECT * FROM TARGET_INFO_GPU WHERE vmId=? AND id=?", (vm << 48, cuda["gpuId"])),
        "GPU",
    )
    require(
        dev == cuda["cudaId"] == gpu["cuDevice"]
        and gpu["name"] == log["device"]
        and (gpu["computeMajor"], gpu["computeMinor"]) == (12, 0)
        and positive(gpu["smCount"])
        and cuda["numMultiprocessors"] == gpu["smCount"]
        and valid_uuid(gpu["uuid"])
        and cuda["uuid"] in (None, gpu["uuid"])
        and type(gpu["id"]) is int
        and gpu["id"] >= 0
        and positive(gpu["totalMemory"])
        and re.fullmatch(r"[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", gpu["busLocation"]),
        "physical GPU mismatch",
    )
    context = one(
        db.execute(
            "SELECT * FROM TARGET_INFO_CUDA_CONTEXT_INFO WHERE processId=? AND vmId=?", (pid, vm)
        ),
        "CUDA context",
    )
    require(
        ctx == context["contextId"]
        and dev == context["deviceId"]
        and context["isGreenContext"] == 0
        and io_stream == context["nullStreamId"],
        "wrong CUDA context or I/O stream",
    )
    streams = unique(
        db.execute(
            "SELECT streamId,flag FROM TARGET_INFO_CUDA_STREAM WHERE processId=? "
            "AND contextId=? AND vmId=? AND hwId=?",
            (pid, ctx, vm, context["hwId"]),
        )
    )
    # Replayed graph nodes run on an internal stream, not the launch/I/O stream.
    internal = arm_for(log["mode"], bool(log.get("graph_limit"))).api == REPLAY
    require(
        streams.get(io_stream) == 3 and (streams.get(stream) == 2 if internal else stream == io_stream),
        "wrong CUDA stream mapping",
    )
    return dict(
        name=gpu["name"],
        uuid=gpu["uuid"],
        pci_bus=gpu["busLocation"],
        gpu_id=gpu["id"],
        compute_capability="12.0",
        sm_count=gpu["smCount"],
        memory_bytes=gpu["totalMemory"],
    )


def symbol(names, row, phase):
    if phase is None:
        key = "vx::vox_step"
        expected = ("vox_step", "vx::vox_step(vx::Args, int, int)", "_ZN2vx8vox_stepENS_4ArgsEii")
    else:
        key = f"vx::node<{phase}>"
        expected = (
            "node",
            f"void vx::node<(int){phase}>(vx::Args, int)",
            f"_ZN2vx4nodeILi{phase}EEEvNS_4ArgsEi",
        )
    actual = tuple(names.get(row[k]) for k in ("shortName", "demangledName", "mangledName"))
    require(actual == expected, f"wrong symbol or phase order, expected {key}")
    return key


def check_copy(row, stage):
    # Device-to-device audio staging, then one int32 device-to-pinned-host read.
    expected = (STAGE_BYTES, 8, 2, 2) if stage else (4, 2, 2, 1)
    require(
        tuple(row[k] for k in ("bytes", "copyKind", "srcKind", "dstKind")) == expected
        and row["copyCount"] == 1
        and row["graphNodeId"] in (None, 0)
        and row["migrationCause"] is None,
        "unexpected staging or stop transfer",
    )
    for side in ("src", "dst"):
        require(
            row[side + "DeviceId"] in (None, row["deviceId"])
            and row[side + "ContextId"] in (None, row["contextId"]),
            "unexpected peer transfer",
        )


def check_work(db, log, names, tid, steps, finish, trailing):
    arm = arm_for(log["mode"], bool(log.get("graph_limit")))
    graph = arm.api == REPLAY
    first = steps[0].kernels[0]
    dev, ctx, stream = (first[k] for k in ("deviceId", "contextId", "streamId"))
    io = steps[0].stage["streamId"]
    require(
        type(dev) is int and dev >= 0 and all(positive(x) for x in (ctx, stream, io)), "invalid endpoint"
    )
    gpu = hardware(db, tid, (dev, ctx, stream), io, log)
    graph_id, launch = first["graphId"], first["launchType"]
    require(positive(graph_id) if graph else graph_id in (None, 0), "wrong graph provenance")
    require(positive(launch) and launch in arm.launch_types, "wrong launch type")
    phases = arm.kernels * arm.submissions

    def endpoint(row, expected_stream):
        require(
            row["deviceId"] == dev
            and row["contextId"] == ctx
            and row["greenContextId"] in (None, 0)
            and row["streamId"] == expected_stream,
            "changed device/context/stream",
        )

    by_symbol, previous_end, last_grid = {}, 0, 0
    for label, stage, kernels, stop, sync in steps:
        for row in (stage, stop, sync):
            endpoint(row, io)
        check_copy(stage, True)
        check_copy(stop, False)
        require(sync["syncType"] in (2, 3), f"{label}: unexpected stream synchronization")
        for row in (stage, *kernels, stop):
            require(row["start"] >= previous_end, f"{label}: overlapping or out-of-order GPU work")
            previous_end = row["end"]
        for j, (row, phase) in enumerate(zip(kernels, phases)):
            endpoint(row, stream)
            key = symbol(names, row, phase)
            grid, node = row["gridId"], row["graphNodeId"]
            require(
                row["launchType"] == launch and row["graphId"] == graph_id and positive(grid),
                f"{label}: changed launch type or graph",
            )
            if graph:
                # In this export the high half identifies the graph and the
                # low half is the node's zero-based index in the captured chain.
                require(
                    node == (graph_id << 32) + j
                    and grid == steps[0].kernels[j]["gridId"]
                    and (j == 0 or grid > kernels[j - 1]["gridId"]),
                    f"{label}: wrong graph node identity or order",
                )
            else:
                require(node in (None, 0) and grid > last_grid, f"{label}: not a distinct direct launch")
                last_grid = grid
            if key not in by_symbol:
                by_symbol[key] = dict(
                    phase=PHASE_NAMES[phase] if phase is not None else None,
                    grid_x=row["gridX"],
                    block_x=row["blockX"],
                    cooperative=0,
                    ordinary=0,
                )
            entry = by_symbol[key]
            require(
                positive(row["gridX"])
                and positive(row["blockX"])
                and row["gridX"] == entry["grid_x"]
                and row["blockX"] == entry["block_x"]
                and row["gridY"] == row["gridZ"] == 1
                and row["blockY"] == row["blockZ"] == 1,
                f"{label}: invalid or changed grid shape",
            )
            if log["factor"] and phase in (None, 2):
                require(row["gridX"] == gpu["sm_count"] * log["factor"], f"{label}: wrong grid factor")
            entry["cooperative" if launch == COOPERATIVE else "ordinary"] += 1
    # The profiler may add one final, uncorrelated context wait at shutdown.
    require(
        len(trailing) <= 1 and (not trailing or trailing[0]["start"] >= finish["end"]),
        "unowned synchronization before shutdown",
    )
    for row in (finish, *trailing):
        endpoint(row, 0xFFFFFFFF)
        require(row["syncType"] == 4, "unexpected context synchronization")
    for entry in by_symbol.values():
        entry["per_step"] = (entry["cooperative"] + entry["ordinary"]) // len(steps)
    return dict(
        hardware=gpu,
        global_pid=tid & ~TID_MASK,
        global_tid=tid,
        device_id=dev,
        context_id=ctx,
        kernel_stream_id=stream,
        io_stream_id=io,
        graph_id=graph_id,
        api=arm.api,
        launch_type=ENUMS["ENUM_CUDA_KERNEL_LAUNCH_TYPE"][launch],
        by_symbol=by_symbol,
    )


def diagnostics(db, pid, nvtx, cuda):
    warnings, counts = [], []
    for proc, severity, text in db.execute("SELECT globalPid,severity,text FROM DIAGNOSTIC_EVENT"):
        require(
            severity in (1, 2, 4)
            and text
            and not re.search(
                r"lost|dropped|overflow|truncated|incomplete|loss|missing|failed", text, re.I
            ),
            "trace loss or error",
        )
        if severity == 2:
            require(
                re.fullmatch(
                    r"Not all (NVTX|CUDA) events might have been collected\.|"
                    r"Installed CUDA driver version \([0-9.]+\) is not supported by this build of Nsight Systems\. "
                    r"CUDA trace will be collected using libraries for driver version [0-9.]+",
                    text,
                ),
                "unrecognized trace warning",
            )
            warnings.append(text)
        match = re.fullmatch(r"Number of (NVTX|CUDA) events collected:\s*([0-9]+)\.", text)
        if match and proc == pid:
            counts.append((match[1], int(match[2])))
    # This export's CUDA diagnostic counts API, memcpy and kernel records, not sync records.
    require(unique(counts) == {"NVTX": nvtx, "CUDA": cuda}, "Nsight event count mismatch")
    return warnings


def audit(db, log):
    db.row_factory = sqlite3.Row
    tables, names, info = metadata(db, log)
    ranges, tid, nvtx = step_ranges(db, names, log["positions"])
    calls, owners, api_count = submissions(db, tables, names, tid)
    trailing, counts = correlate(db, tid & ~TID_MASK, owners)
    limit = log.get("graph_limit", 0)
    require(type(limit) is int and limit in (0, 128), "unknown graph threshold")
    if log["mode"] == "graph-compact":
        require(limit == 128, "missing compact plan")
    if limit:
        require(
            log["mode"] in ("graph", "graph-compact") and max(log["positions"]) < limit,
            "unexpected/mixed replay plans",
        )
    steps, finish = schedule(calls, ranges, log["mode"], bool(limit))
    info.update(check_work(db, log, names, tid, steps, finish, trailing))
    cuda = api_count + counts[KERNEL] + counts[COPY]
    direct = sum(c.name == DIRECT for c in calls)
    replays = sum(c.name == REPLAY for c in calls)
    info.update(
        steps=len(steps),
        kernels=counts[KERNEL],
        direct_launches=direct,
        graph_replays=replays,
        direct_launches_per_step=direct // len(steps),
        graph_replays_per_step=replays // len(steps),
        kernels_per_step=counts[KERNEL] // len(steps),
        graph_nodes_per_step=len(steps[0].kernels) if replays else 0,
        graph_node_executions=counts[KERNEL] if replays else 0,
        nested_driver_wrappers=api_count - len(calls),
        outside_steps=dict(
            audio_d2d_copies=len(steps),
            bytes_per_audio_copy=STAGE_BYTES,
            stop_d2h_copies=len(steps),
            bytes_per_stop_copy=4,
            stream_syncs=len(steps),
            context_syncs=1 + len(trailing),
        ),
        collected_events=dict(cuda=cuda, nvtx=nvtx),
        warnings=diagnostics(db, info["global_pid"], nvtx, cuda),
    )
    return info


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_mode(stem):
    tokens = stem.with_suffix(".json").read_bytes()
    log = token_log(tokens, stem.name)
    path = stem.with_suffix(".sqlite").resolve(strict=True)
    require(
        not any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")),
        "not a closed export",
    )
    sqlite_sha = sha(path.read_bytes())
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA temp_store=MEMORY")
        require(db.execute("PRAGMA quick_check").fetchall() == [("ok",)], "damaged SQLite export")
        info = audit(db, log)
    raw = stem.with_suffix(".nsys-rep").read_bytes()
    header = b"NVIDIA Tegra Profiler Report " + info["nsys"].replace(".", "@").encode()
    require(
        raw.startswith(header) and info["session_uuid"].encode() in raw, "raw report/session mismatch"
    )
    require(sha(path.read_bytes()) == sqlite_sha, "export changed during inventory")
    info.update(token_sha256=sha(tokens), sqlite_sha256=sqlite_sha, raw_sha256=sha(raw))
    shared = {
        k: log[k]
        for k in (
            "device",
            "revision",
            "binary_sha256",
            "model_revision",
            "factor",
            "clip",
            "clip_sha256",
            "ids",
            "positions",
            "cached_steps",
            "audio_rows",
            "stop",
        )
    }
    shared["hardware"] = info.pop("hardware")
    return shared, info


def inventory(directory, binary=None):
    directory = Path(directory).resolve()
    modes, shared = {}, None
    extra = ("graph-compact",) if (directory / "graph-compact.json").is_file() else ()
    for mode in MODES + extra:
        try:
            identity, info = read_mode(directory / mode)
            if shared is None:
                shared = identity
            require(
                identity == shared,
                "different hardware, build, clip, positions or token IDs across modes",
            )
            require(
                all(m["session_uuid"] != info["session_uuid"] for m in modes.values()),
                "reused session UUID",
            )
            modes[mode] = info
        except (KeyError, IndexError, TypeError, ValueError, OSError, sqlite3.Error) as err:
            raise ValueError(f"{mode}: {err}") from err
    # A standalone traces/ bundle need not include the .so. Never import or execute it.
    binaries = [Path(binary)] if binary else []
    if not binaries and directory.parent.parent.name == ".runs":
        binaries = list((directory.parent.parent.parent / ".build").glob("cubin.*/_vox*.so"))
    if binaries:
        require(
            any(sha(p.read_bytes()) == shared["binary_sha256"] for p in binaries),
            "binary SHA-256 mismatch",
        )
    # read_mode verified the device UUID in both activity tables, and the
    # identity comparison above requires the same board for every mode. Do
    # not publish a persistent hardware identifier in the portable inventory.
    del shared["hardware"]["uuid"]
    summary = "; ".join(
        f"{m}: {r['kernels_per_step']} " + ("via one replay" if r["graph_replays"] else "direct")
        for m, r in modes.items()
    )
    return dict(
        status="PASS",
        summary=f"GPU kernels per step at {shared['cached_steps']} matched positions: {summary}.",
        scope="Recorded work only. Ordinary/cooperative is CUPTI launchType, not graph capture semantics. "
        "See profiler warnings; completeness and numerical correctness are not established.",
        **shared,
        binary_verified=bool(binaries),
        modes=modes,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="traces/ containing four .json, .sqlite and .nsys-rep triples"
    )
    parser.add_argument(
        "--binary", type=Path, help="verify an archived _vox extension by hash, without loading it"
    )
    args = parser.parse_args(argv)
    try:
        result = inventory(args.directory, args.binary)
    except (ValueError, OSError) as err:
        print(json.dumps({"status": "FAIL", "reason": str(err)}))
        return 1
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
