"""Independent file retest. Never select schedules using a held-out recording."""

import argparse
import copy
import importlib.util
import os
from pathlib import Path
import time

import torch

from vox.assets import ROOT, RUN, cases, digest, identity, save, revision
from vox.runtime import Study
from . import cohort
from .compare import append, telemetry
from .evidence import qualification, require
from .metrics import normalize
from .retest_metrics import (
    DESIGN,
    POLICIES,
    PROTOCOL,
    arm_binary,
    file_order,
    matrix_meta,
    policy_order,
    select,
    selection,
    verify_rows,
)


def extension(path, tag, factor):
    """Load only an explicitly selected local build. No path comes from audio or model data."""
    import _vox

    if Path(_vox.__file__).samefile(path):
        return _vox.Plan(factor)
    spec = importlib.util.spec_from_file_location(tag + "._vox", path)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib.Plan(factor)


def trial(name):
    require(name in POLICIES, "unknown candidate")
    (path,) = (ROOT / ".build" / ("trial-" + name)).glob("_vox*.so")
    return path.resolve(strict=True)


def select_file(factor):
    dest = RUN / "selection.json"
    if dest.exists():
        raise FileExistsError(dest)
    study = Study(factor)
    clip, path = next(cases("calibration"))
    require(clip["id"] == DESIGN["calibration"], "wrong speaker")
    plans = {}
    binaries = {}
    for n, label in enumerate(POLICIES):
        file = trial(label)
        plan = extension(file, label, factor)
        cap = plan.info()
        require(cap["file_policy"] == n and cap["phases"] == 0, "wrong compile flags")
        plans[label] = plan
        binaries[label] = dict(sha256=digest(file), capacity=cap)
    record = dict(
        design=digest(PROTOCOL),
        revision=revision(),
        clip_id=clip["id"],
        clip_sha256=clip["sha256"],
        factor=factor,
        binaries=binaries,
        stock=study.run("stock", path),
        status="INCOMPLETE",
        rows=[],
    )
    save(dest, record)
    for rep, order, name in policy_order():
        study.native.plan = plans[name]
        torch.cuda.synchronize()
        begin = time.perf_counter_ns()
        response = study.run("full", path)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns() - begin) * 1e-6
        record["rows"].append(
            dict(
                rep=rep, order=order, policy=name, ms=elapsed, ids=response["ids"], text=response["text"]
            )
        )
        print("calibration", rep, order, name, round(elapsed, 3), flush=True)
    outcome = select(record)
    save(dest, dict(record, **outcome, status="FROZEN"))
    print("locked", outcome, flush=True)


def bind(factor):
    choice = selection(RUN)
    current = identity()
    cap = choice["binaries"][choice["selected"]]["capacity"]
    require(
        current["revision"] == choice["revision"] and factor == choice["factor"],
        "different source or grid",
    )
    require(
        current["binary_sha256"] == choice["binaries"][choice["selected"]]["sha256"],
        "wrong selected binary",
    )
    require(cap["device"] == current["device"] and not cap["phases"], "wrong hardware")
    print("qualified build input", choice["selected"], current, flush=True)


def files(factor, old_folder, original):
    # No load of the new cohort until the measured build and its controls qualify.
    choice = selection(RUN)
    current, checks = qualification(RUN)
    old, _ = qualification(old_folder)
    require("graph-compact" in checks["controls"], "compact graph missing from proof")
    meta = matrix_meta(RUN, current, old, choice)
    require(
        identity() == {k: v for k, v in current.items() if k != "factor"}
        and factor == current["factor"],
        "changed binary",
    )
    require(digest(original) == old["binary_sha256"], "original extension did not qualify")
    dest = RUN / "files"
    dest.mkdir(exist_ok=False)
    save(dest / "manifest.json", meta)
    inputs = list(cohort.clips())
    study = Study(factor)
    study.capture()
    selected = study.native
    # Exactly the same static allocations, model, prefill, controller and feature staging.
    # Only change the loaded extension for the incumbent, never its measured bytes.
    incumbent = copy.copy(selected)
    incumbent.plan = extension(original, "incumbent", factor)
    incumbent.graphs = {}
    incumbent.graph_limit = 0
    records = []
    for i, rep, order, mode in file_order():
        clip, path = inputs[i]
        if rep == -1 and order == 0:
            append(dest / "telemetry.jsonl", dict(clip_id=clip["id"], sample=telemetry()))
        study.native = incumbent if mode == "incumbent" else selected
        code = "full" if mode == "incumbent" else mode
        torch.cuda.synchronize()
        begin = time.perf_counter_ns()
        result = study.run(code, path)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns() - begin) * 1e-6
        if rep >= 0:
            result.update(
                **meta,
                mode=mode,
                binary_sha256=arm_binary(meta, mode),
                clip_id=clip["id"],
                sha256=clip["sha256"],
                rep=rep,
                order=order,
                duration_s=clip["duration_s"],
                latency_ms=elapsed,
                truth=clip["text"],
                reference=normalize(clip["text"]),
                normalized=normalize(result["text"])
            )
            records.append(result)
            append(dest / "timings.jsonl", result)
        if rep == DESIGN["file_passes"] - 1 and order == len(DESIGN["arms"]) - 1:
            print("completed", i + 1, "of", len(inputs), "speakers", flush=True)
    scores = verify_rows(records, meta, cohort.frozen())
    save(dest / "metrics.json", scores)
    save(
        dest / "memory.json",
        dict(
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        ),
    )
    print(
        "file status",
        scores["status"],
        "primary win",
        scores["primary_win"],
        "lowest median",
        scores["lowest_median"],
        flush=True,
    )
    for mode, row in scores["arms"].items():
        print(
            mode,
            round(row["file_median_ms"], 4),
            row["word_errors"],
            row["reference_words"],
            scores["effects"].get(mode),
            flush=True,
        )
    if scores["status"] != "PASS":
        raise SystemExit("new cohort parity failure: keep the result, do not retune")


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["select", "bind", "files"])
    ap.add_argument("--factor", type=int, required=True)
    args = ap.parse_args()
    if args.stage == "select":
        select_file(args.factor)
    if args.stage == "bind":
        bind(args.factor)
    if args.stage == "files":
        original = Path(os.environ["VOX_INCUMBENT_SO"]).resolve(strict=True)
        baseline = Path(os.environ["VOX_INCUMBENT_RUN"]).resolve(strict=True)
        files(args.factor, baseline, original)


if __name__ == "__main__":
    main()
