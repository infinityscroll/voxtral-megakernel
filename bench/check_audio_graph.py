"""Untimed real-PCM SDPA audio parity through ring wrap. No decoder or transcription."""

import argparse
from contextlib import closing
from importlib.metadata import version
import re
import sqlite3
from uuid import uuid4

from vox import audio_graph
from vox.assets import FILES, ROOT, RUN, cases, digest, load, require_gpu, revision, save
from vox.contract import REV, prompt

TICKS = 352  # 156 prefix rows + 352 x 4 > 749 retained + a complete 753-slot ring


def verify(actual, expected, seen):
    """Expensive independent per-tick checks. Never execute on the latency path."""
    import torch

    def exact(name, got, ref):
        if (
            got.shape != ref.shape
            or got.dtype != torch.bfloat16
            or ref.dtype != torch.bfloat16
            or not torch.equal(got.view(torch.int16), ref.view(torch.int16))
            or not torch.isfinite(got).all().item()
        ):
            raise AssertionError(f"at {seen} encoder rows: {name} differs or is nonfinite")

    cache = actual.cache
    if cache.seen != seen or expected.cache.get_seq_length() != seen:
        raise AssertionError(f"wrong host position at {seen}")
    if cache.positions.tolist() != [list(range(seen, seen + 4))]:
        raise AssertionError(f"wrong device position at {seen}")
    offset = (
        seen - cache.history if getattr(cache, "right_aligned", False) else max(seen - cache.history, 0)
    )
    if cache.slots.tolist() != [(offset + i) % cache.capacity for i in range(cache.capacity)]:
        raise AssertionError(f"wrong ring order at {seen}")
    exact("encoder hidden", actual.last_hidden_state, expected.last_hidden_state)
    exact("adapter", actual.pooler_output, expected.pooler_output)
    for name in ("conv1", "conv2"):
        exact(name, actual.padding_cache.layers[name].cache, expected.padding_cache.layers[name].cache)
    if len(expected.cache.layers) != len(cache.kv):
        raise AssertionError("wrong audio layer count")
    for i, layer in enumerate(expected.cache.layers):
        k, v = cache.ordered(i)
        exact(f"K layer {i}", k, layer.keys)
        exact(f"V layer {i}", v, layer.values)


def addresses(cache):
    tensors = (
        cache.kv,
        cache.work,
        cache.features,
        cache.mask,
        cache.fill_mask,
        cache.positions,
        cache.slots,
        *cache.padding.buffers.values(),
    )
    ptrs = tuple(x.data_ptr() for x in tensors)
    if len(set(ptrs)) != len(ptrs):
        raise AssertionError("aliased audio buffers")
    return ptrs


def run(doc, trace):
    import numpy as np
    import torch
    from transformers import cache_utils, masking_utils
    from vox.incremental import chunk, encoded
    from vox.runtime import hf, load_model, pcm, processor

    doc["device"] = require_gpu()
    spec = ROOT / "manifests/live-study.json"
    study = load(spec)
    if doc["device"] not in (study["primary_hardware"], study["separate_development"]):
        raise RuntimeError("unrecognized audio study device")
    doc.update(
        role="release" if doc["device"] == study["primary_hardware"] else "development",
        protocol_sha256=digest(spec),
        revision=revision(),
        model_revision=REV,
        checkpoint_sha256=FILES["model.safetensors"],
        torch=torch.__version__,
        cuda=torch.version.cuda,
        transformers=version("transformers"),
        source_sha256={
            m.__name__: digest(m.__file__) for m in (hf, cache_utils, masking_utils, audio_graph)
        },
    )
    fixtures = list(cases("debug"))
    doc["clips"] = [{k: row[k] for k in ("id", "sha256")} for row, _ in fixtures]
    source = np.resize(np.concatenate([pcm(p) for _, p in fixtures]), (TICKS + 12) * 1280)
    model = load_model(audio_attention="sdpa")
    proc = processor()
    from vox.fill_graph import create

    variant = doc.get("variant", "graph")
    encoder = create(variant, model, len(prompt()))
    prefix = len(prompt()) * 4
    filled = (model.config.audio_config.sliding_window - 1 - prefix + 3) // 4
    ptrs = outputs = actual = expected = None
    for i in range(-1, TICKS):
        batch = chunk(proc, source, i)
        expected = encoded(model, batch, expected)
        actual = encoder(batch, actual)
        seen = prefix + 4 * (i + 1)
        verify(actual, expected, seen)
        current = addresses(actual.cache)
        if ptrs is not None and current != ptrs:
            raise AssertionError("audio workspace moved")
        ptrs = current
        if i >= filled:
            pair = (actual.pooler_output.data_ptr(), actual.last_hidden_state.data_ptr())
            if outputs is not None and outputs != pair:
                raise AssertionError("captured output moved")
            outputs = pair
        doc["checked_through_encoder_rows"] = seen
    counters = encoder.stats()
    eager = filled if variant == "graph" else 0
    captures = 1 + (filled if variant in ("exact", "fused") else 0)
    if (counters["captures"], counters["replays"], counters["eager_fill_ticks"]) != (
        captures,
        TICKS - eager,
        eager,
    ) or seen - actual.cache.history < actual.cache.capacity:
        raise AssertionError("incomplete capture, replay or wrap coverage")
    doc.update(
        encoder=counters,
        checked_continuations=TICKS,
        first_replay_position=prefix + 4 * eager,
        checked="finite BF16 bit equality: final encoder, adapter, conv tails, every retained K and V; "
        "host + device positions, ring order, stable workspace and replay output pointers",
    )
    if trace:
        # Two additional real calls in an otherwise idle capture. Keep reference,
        # inspection, and D2H checks outside the profiler API interval.
        suffix = [chunk(proc, source, i) for i in range(TICKS, TICKS + 2)]
        for batch in suffix:
            expected = encoded(model, batch, expected)
        tag = uuid4().hex
        labels = [f"vox.audio.{tag}.{seen + 4 * i}" for i in range(2)]
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for batch, label in zip(suffix, labels):
                with torch.cuda.nvtx.range(label):
                    actual = encoder(batch, actual)
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        verify(actual, expected, seen + 8)
        doc.update(trace_labels=labels, trace_final_encoder_rows=seen + 8)
    doc["peak_allocated_bytes_with_reference"] = torch.cuda.max_memory_allocated()


def audit(db, doc):
    """Inventory the two annotated calls, not just Python replay counters."""
    from . import control_inventory as ci
    from .control_inventory import COPY, KERNEL, require

    db.row_factory = sqlite3.Row
    meta = dict(db.execute("SELECT name,value FROM META_DATA_EXPORT"))
    mode = [
        v
        for v, in db.execute(
            "SELECT value FROM META_DATA_CAPTURE WHERE name='CUDA_GRAPH_TRACE_OPTIONS:MODE'"
        )
    ]
    require(
        meta["EXPORT_SCHEMA_VERSION"] == "3.24.8" and mode == ["Node"],
        "need the pinned, node-level Nsight export",
    )
    memset = ci.PREFIX + "MEMSET"
    tables = {
        t
        for t, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        if t.startswith(ci.PREFIX)
    }
    require(tables <= {ci.RUNTIME, ci.DRIVER, ci.SYNC, KERNEL, COPY, memset}, "extra CUDA activity")
    names = dict(db.execute("SELECT id,value FROM StringIds"))
    events = list(db.execute("SELECT * FROM NVTX_EVENTS ORDER BY start"))
    ranges = [e for e in events if e["eventType"] == 59]
    labels = [e["text"] or names.get(e["textId"]) for e in ranges]
    seen = (len(prompt()) + TICKS) * 4
    require(
        doc["status"] == "PASS"
        and len(labels) == 2
        and labels == doc["trace_labels"]
        and re.fullmatch(rf"vox\.audio\.[0-9a-f]{{32}}\.{seen}", labels[0])
        and labels[1] == labels[0].rsplit(".", 1)[0] + f".{seen + 4}"
        and doc["trace_final_encoder_rows"] == seen + 8,
        "trace does not match this parity run",
    )
    tid = ranges[0]["globalTid"]
    pid = tid & ~ci.TID_MASK
    require(ranges[1]["globalTid"] == tid and ranges[0]["end"] <= ranges[1]["start"], "bad ranges")
    calls, owners, count = ci.submissions(db, tables, names, tid)
    graphs = [c for c in calls if "Launch" in c.name]
    stages = [c for c in calls if "Memcpy" in c.name or "Memset" in c.name]
    require(len(graphs) == len(stages) == 2, "expected two stages and two launches")
    for r, g, s in zip(ranges, graphs, stages):
        require(
            g.name == ci.REPLAY
            and s.name == "cudaMemcpyAsync"
            and r["start"] <= s.start < s.end <= g.start < g.end <= r["end"],
            "expected H2D then exactly one replay per range",
        )

    stage_count = [0, 0]
    kernel_nodes = [[], []]
    copies = [[], []]
    endpoint = set()
    for table in (KERNEL, COPY, memset):
        if table == memset and table not in tables:
            continue
        for row in db.execute(f"SELECT * FROM {table} WHERE globalPid=? ORDER BY start", (pid,)):
            count += 1
            owner = owners.get(row["correlationId"])
            node = row["graphNodeId"]
            if owner in stages:
                require(
                    table == COPY and not node and row["copyKind"] == 1 and row["bytes"] == 2048,
                    "unexpected transfer outside graph",
                )
                stage_count[stages.index(owner)] += 1
                continue
            require(owner in graphs and ci.positive(node), "activity not owned by the replay")
            k = graphs.index(owner)
            if table == KERNEL:
                endpoint.add(tuple(row[f] for f in ("deviceId", "contextId", "streamId", "graphId")))
                require(ci.positive(row["graphId"]), "missing graph identity")
                kernel_nodes[k].append((node, row["demangledName"]))
            else:
                require(table == memset or row["copyKind"] == 8, "unexpected host transfer in graph")
                copies[k].append((table, node, row["bytes"]))
    require(stage_count == [1, 1] and copies[0] == copies[1], "inconsistent copies")
    n = len(kernel_nodes[0])
    require(
        len(endpoint) == 1
        and n > 1
        and n == len({p[0] for p in kernel_nodes[0]})
        and kernel_nodes[0] == kernel_nodes[1],
        "inconsistent replayed kernel sequence",
    )
    nvtx = sum(e["globalTid"] & ~ci.TID_MASK == pid for e in events)
    return dict(
        nsys=meta["EXPORT_PRODUCT_VERSION"],
        schema=meta["EXPORT_SCHEMA_VERSION"],
        graph_launches=2,
        kernel_nodes_per_replay=n,
        h2d_bytes_before_each_replay=2048,
        d2d_bytes_per_replay=[size for t, _, size in copies[0] if t == COPY],
        memset_bytes_per_replay=[size for t, _, size in copies[0] if t == memset],
        warnings=ci.diagnostics(db, pid, nvtx, count),
    )


def audit_files():
    stem = RUN / "audio-graph-profiled"
    log, raw, sql = [stem.with_suffix(s) for s in (".json", ".nsys-rep", ".sqlite")]
    if not raw.stat().st_size:
        raise ValueError("empty Nsight report")
    with closing(sqlite3.connect(sql.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        return dict(
            audit(db, load(log)),
            log_sha256=digest(log),
            raw_sha256=digest(raw),
            sqlite_sha256=digest(sql),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--trace", action="store_true", help="also isolate two extra calls for nsys")
    group.add_argument(
        "--audit", action="store_true", help="check the profiled run's SQLite export on CPU"
    )
    parser.add_argument("--variant", choices=("graph", "padded", "exact", "fused"), default="graph")
    args = parser.parse_args()
    if args.audit:
        path = RUN / "audio-graph-trace.json"
        if path.exists():
            raise FileExistsError(path)
        result = audit_files()
        save(path, dict(result, status="PASS"))
        print(path, result["kernel_nodes_per_replay"], "kernel nodes per replay")
        return
    path = RUN / ("audio-graph-profiled.json" if args.trace else "audio-graph.json")
    if path.exists():
        raise FileExistsError(path)
    doc = dict(
        status="INCOMPLETE",
        variant=args.variant,
        scope="audio only, cyclic debug PCM, no pacing/EOF/decoder; not timing",
    )
    save(path, doc)
    try:
        import torch

        with torch.inference_mode():
            run(doc, args.trace)
    except Exception as exc:
        save(path, dict(doc, status="FAIL", error=f"{type(exc).__name__}: {exc}"))
        raise
    save(path, dict(doc, status="PASS"))
    print(path, doc["checked_continuations"], "ticks checked,", doc["encoder"]["replays"], "graph ticks")


if __name__ == "__main__":
    main()
