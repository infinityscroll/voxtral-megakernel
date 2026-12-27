"""Compare one assembled direct step, 26 layer launches, two real graphs and HF eager."""

import argparse
import copy
import hashlib
import json
import math
import random
import subprocess
import time
from statistics import median

import torch
from vox.runtime import Study, MODES, encode, reference, V, CACHED
from vox.assets import RUN, ROOT, cases, identity, digest, load, save
from vox.contract import traffic
from vox.paired import compare
from vox.stream import quantiles, word_error_rate
from .validate import fill, cyclic_source
from .metrics import normalize, validate_gate, validate_files

STUDY = load(ROOT / "manifests/study.json")
GRAPHS = ("graph", "graph-layer")


def telemetry():
    try:
        values = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used",
                "--format=csv,nounits,noheader",
            ],
            text=True,
            timeout=5,
        ).strip()
        return dict(
            zip(
                ("sm_mhz", "memory_mhz", "power_w", "temperature_c", "memory_mib"),
                map(float, values.split(",")),
            )
        )
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def append(file, obj):
    with file.open("a") as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def gate(factor):
    metadata = dict(**identity(), factor=factor)
    validate_gate(RUN, metadata)
    return metadata


def events(study, mode, cache, source, position, steps):
    ids, features = source
    engine = study.native
    if mode == "stock":
        state = copy.deepcopy(cache)
    else:
        engine.start(cache, int(ids[0, 0]), position)
    staged = ids[0].int()
    # Allocate all events first. A step includes the embedding/audio addition,
    # decoder, tied logits, and device argmax. Fixed input staging is excluded.
    span = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(steps)
    ]
    result = torch.empty(steps, dtype=torch.int32, device="cuda")
    for i, (a, b) in enumerate(span):
        p = position + i
        if mode == "stock":
            token = ids[:, i : i + 1]
            row = features[:, i : i + 1]
            a.record()
            state_out = reference(study.model, token, row, study.t_cond, state)
            state = state_out.cache
            selected = state_out.logits.argmax()
            b.record()
        else:
            engine.ctrl[0].copy_(staged[i])
            engine.stage(features[0, i])
            a.record()
            engine.step(mode, p)
            b.record()
            selected = engine.ctrl[0]
        result[i].copy_(selected)
    torch.cuda.synchronize()
    if mode != "stock" and int(engine.ctrl[1]) != position + steps:
        raise ValueError("position did not advance")
    elapsed = [a.elapsed_time(b) for a, b in span]
    if not all(t > 0 and math.isfinite(t) for t in elapsed):
        raise ValueError("invalid timings")
    return elapsed, result.tolist()


def fixture(study, split):
    row, path = list(cases(split))[-1]
    projected = encode(study.model, study.processor, path)
    ids = study.run("stock", projected=projected)["ids"]
    return row, projected, ids


def choose(study):
    row, clip, ids = fixture(study, "calibration")
    trials = {m: [] for m in GRAPHS}
    for start in STUDY["buckets"].values():
        state = fill(study.model, clip, ids, start, study.t_cond)
        source = cyclic_source(clip, ids, start, 20)
        for k in range(-1, 2):
            expected = None
            for mode in GRAPHS[:: 1 if k % 2 == 0 else -1]:
                ms, pred = events(study, mode, state.cache, source, start, 20)
                if expected is None:
                    expected = pred
                if expected != pred:
                    raise ValueError("graph controls disagree")
                if k >= 0:
                    trials[mode].append(dict(start=start, rep=k, ms=ms))
    selected = min(GRAPHS, key=lambda name: median(math.log(median(b["ms"])) for b in trials[name]))
    return dict(clip=row["id"], trials=trials, selected=selected)


def decoder(study, meta, small=False):
    dest = RUN / ("pilot" if small else "decoder")
    dest.mkdir(exist_ok=False)
    selected = choose(study)
    save(dest / "calibration.json", selected)
    baseline = selected["selected"]
    print("calibration selection", baseline, flush=True)
    row, clip, ids = fixture(study, "debug")
    blocks, steps = (2, 8) if small else (STUDY["blocks"], STUDY["steps"])
    stamp = dict(
        **meta,
        clip_id=row["id"],
        clip_sha256=row["sha256"],
        study=digest(ROOT / "manifests/study.json"),
        graph_control=baseline,
        blocks=blocks,
        steps=steps,
        diagnostic=small
    )
    save(dest / "manifest.json", stamp)
    file_hash = digest(dest / "manifest.json")
    pairs = []
    rng = random.Random(STUDY["seed"])
    for bucket, start in STUDY["buckets"].items():
        state = fill(study.model, clip, ids, start, study.t_cond)
        source = cyclic_source(clip, ids, start, steps)
        per_mode = {m: [] for m in MODES}
        for b in range(-1, blocks):
            order = list(MODES)
            rng.shuffle(order)
            if b >= 0:
                append(dest / "telemetry.jsonl", dict(bucket=bucket, block=b, sample=telemetry()))
            measured = {}
            reference_ids = None
            for mode in order:
                ms, pred = events(study, mode, state.cache, source, start, steps)
                if reference_ids is None:
                    reference_ids = pred
                if b >= 0:
                    sample = dict(
                        mode=mode,
                        bucket=bucket,
                        block=b,
                        order=order.index(mode),
                        start=start,
                        ms=ms,
                        controlled_ids=pred,
                        first_difference=next(
                            (i for i, (u, v) in enumerate(zip(reference_ids, pred)) if u != v), None
                        ),
                    )
                    append(dest / "events.jsonl", sample)
                    per_mode[mode] += ms
                    measured[mode] = ms
                if reference_ids != pred:
                    save(
                        dest / "failure.json",
                        dict(
                            status="FAIL",
                            bucket=bucket,
                            block=b,
                            mode=mode,
                            reference_mode=order[0],
                            expected=reference_ids,
                            actual=pred,
                        ),
                    )
                    raise AssertionError("teacher-forced IDs differ; timings not promoted")
            if b >= 0:
                pair = dict(
                    manifest_sha256=file_hash,
                    bucket=bucket,
                    block=b,
                    graph_ms=measured[baseline],
                    full_ms=measured["full"],
                )
                pairs.append(pair)
                append(dest / "pairs.jsonl", pair)
        print(bucket, {m: round(median(v), 4) for m, v in per_mode.items()}, flush=True)
    result = compare(pairs, buckets=list(STUDY["buckets"]), blocks=blocks, steps=steps)
    save(
        dest / "comparison.json",
        dict(
            **stamp,
            paired=result,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved()
        ),
    )
    print(result)


def files(study, meta):
    directory = RUN / "files"
    directory.mkdir(exist_ok=False)
    modes = list(MODES)
    records = []
    for i, (clip, path) in enumerate(cases("validation")):
        append(directory / "telemetry.jsonl", dict(clip_id=clip["id"], sample=telemetry()))
        for rep in range(-1, STUDY["file_passes"]):
            shift = (i + rep) % len(modes)
            for order, mode in enumerate(modes[shift:] + modes[:shift]):
                torch.cuda.synchronize()
                t = time.perf_counter_ns()
                row = study.run(mode, path)
                torch.cuda.synchronize()
                ms = (time.perf_counter_ns() - t) * 1e-6
                if rep >= 0:
                    row.update(
                        **meta,
                        clip_id=clip["id"],
                        sha256=clip["sha256"],
                        rep=rep,
                        order=order,
                        duration_s=clip["duration_s"],
                        latency_ms=ms,
                        truth=clip["text"],
                        reference=normalize(clip["text"]),
                        normalized=normalize(row["text"])
                    )
                    records.append(row)
                    append(directory / "timings.jsonl", row)
        print(clip["id"], "all arms done", flush=True)
    metrics = validate_files(records, STUDY, load(ROOT / "manifests/audio.json"), meta)
    save(directory / "metrics.json", metrics)
    save(
        directory / "memory.json",
        dict(
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        ),
    )
    if metrics["status"] != "PASS":
        raise AssertionError(metrics["errors"])


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", choices=["pilot", "decoder", "files"])
    ap.add_argument("--factor", type=int, default=1)
    a = ap.parse_args()
    meta = gate(a.factor)
    study = Study(a.factor)
    study.capture()
    if a.plan == "files":
        files(study, meta)
    else:
        decoder(study, meta, a.plan == "pilot")


if __name__ == "__main__":
    main()
