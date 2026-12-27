"""Precommitted file re-test checks. No GPU or non-standard imports."""

from pathlib import Path
import math
import random
from statistics import median

from vox.assets import ROOT, load, digest
from .cohort import DESIGN, LIST, PRIMARY, frozen
from .evidence import qualification, lines, require, validate_ids, clip_intervals
from .metrics import validate_files

PROTOCOL = ROOT / "manifests/file-retest.json"
POLICIES = DESIGN["candidates"]


def policy_order():
    rng = random.Random(DESIGN["calibration_seed"])
    for rep in range(-1, DESIGN["calibration_passes"]):
        order = POLICIES.copy()
        rng.shuffle(order)
        for i, name in enumerate(order):
            yield rep, i, name


def select(report):
    require(report["design"] == digest(PROTOCOL), "protocol mismatch")
    (clip,) = [c for c in PRIMARY["clips"] if c["split"] == "calibration"]
    require(
        report["clip_id"] == DESIGN["calibration"] == clip["id"]
        and report["clip_sha256"] == clip["sha256"],
        "wrong calibration input",
    )
    require(set(report["binaries"]) == set(POLICIES), "missing binary")
    controls = report["stock"]
    validate_ids(controls["ids"])
    trials = {p: [] for p in POLICIES}
    rejected = set()
    expected = list(policy_order())
    require(len(report["rows"]) == len(expected), "short calibration sequence")
    for r, (rep, i, name) in zip(report["rows"], expected):
        require((r["rep"], r["order"], r["policy"]) == (rep, i, name), "wrong policy order")
        require(
            report["binaries"][name]["capacity"]["file_policy"] == POLICIES.index(name),
            "policy identity",
        )
        require(0 < r["ms"] < math.inf, "invalid file time")
        if r["ids"] != controls["ids"] or r["text"] != controls["text"]:
            rejected.add(name)
        if rep >= 0:
            trials[name].append(r["ms"])
    times = {p: median(v) for p, v in trials.items()}
    eligible = [p for p in POLICIES if p not in rejected]
    require(eligible, "no eligible schedule")
    return dict(selected=min(eligible, key=times.get), medians=times, rejected=sorted(rejected))


def selection(folder):
    record = load(folder / "selection.json")
    computed = select(record)
    require(all(computed[k] == record[k] for k in computed), "invalid schedule choice")
    require(record["status"] == "FROZEN", "selection not frozen")
    return record


def matrix_meta(folder, current, original, report):
    policy = report["selected"]
    require(
        report["binaries"][policy]["sha256"] == current["binary_sha256"]
        and report["revision"] == current["revision"]
        and report["factor"] == current["factor"],
        "unqualified winner",
    )
    require(original["binary_sha256"] == DESIGN["original_binary_sha256"], "not the published incumbent")
    require(
        original["device"] == current["device"]
        and original["model_revision"] == current["model_revision"]
        and original["factor"] == current["factor"]
        and original["revision"] == DESIGN["original_revision"],
        "not the same stack",
    )
    require(
        digest(ROOT / "manifests/study.json") == DESIGN["original_protocol_sha256"],
        "first protocol changed",
    )
    return dict(
        device=current["device"],
        revision=current["revision"],
        model_revision=current["model_revision"],
        factor=current["factor"],
        file_policy=policy,
        runner_binary=current["binary_sha256"],
        incumbent_binary=original["binary_sha256"],
        design_sha256=digest(PROTOCOL),
        selection_sha256=digest(folder / "selection.json"),
        cohort_sha256=digest(LIST),
    )


def arm_binary(meta, mode):
    if mode == "stock":
        return None
    if mode == "incumbent":
        return meta["incumbent_binary"]
    return meta["runner_binary"]


def file_order():
    modes = DESIGN["arms"]
    for i in range(DESIGN["speakers"]):
        for rep in range(-DESIGN["file_warmups"], DESIGN["file_passes"]):
            shift = (i + rep) % len(modes)
            for j, mode in enumerate(modes[shift:] + modes[:shift]):
                yield i, rep, j, mode


def verify_rows(records, meta, manifest):
    result = validate_files(records, DESIGN, manifest, meta)
    source = manifest["clips"]
    keys = [k for k in file_order() if k[1] >= 0]
    require(len(keys) == len(records), "incomplete file set")
    for r, (i, rep, order, mode) in zip(records, keys):
        clip = source[i]
        require(
            (r["clip_id"], r["rep"], r["order"], r["mode"]) == (clip["id"], rep, order, mode),
            "bad arm rotation",
        )
        require(r["binary_sha256"] == arm_binary(meta, mode), "wrong engine for file")
        validate_ids(r["ids"])
        require(r["truth"] == clip["text"] and r["duration_s"] == clip["duration_s"], "different corpus")
        require(
            r["stop"] == ("eos" if r["ids"][-1] == 2 else "audio-cap") and 2 not in r["ids"][:-1],
            "bad stop",
        )
        if r["stop"] == "audio-cap":
            require(len(r["ids"]) + 39 == r["audio_rows"], "wrong cap")
    by_id = {(r["clip_id"], r["rep"], r["mode"]): r for r in records}
    for name, arm in result["arms"].items():
        a = [by_id[clip["id"], rep, name] for clip in source for rep in range(DESIGN["file_passes"])]
        arm["per_clip_ms"] = [
            median(by_id[c["id"], r, name]["latency_ms"] for r in range(DESIGN["file_passes"]))
            for c in source
        ]
        arm["decisions"] = sum(len(r["ids"]) for r in a if r["rep"] == 0)
        arm["total_corpus_ms"] = sum(arm["per_clip_ms"])
        for r in a:
            ref = by_id[r["clip_id"], 0, "stock"]
            require(
                r["positions"] == ref["positions"] and r["stop"] == ref["stop"],
                "changed stop or position",
            )
    result["seconds"] = sum(x["duration_s"] for x in source)
    result["timed_files"] = len(records)
    result["effects"] = clip_intervals(result, draws=DESIGN["bootstrap"], seed=DESIGN["seed"])
    full = result["arms"]["full"]
    for n, stat in result["effects"].items():
        b = result["arms"][n]
        stat["full_faster_clips"] = sum(x < y for x, y in zip(full["per_clip_ms"], b["per_clip_ms"]))
    result["primary_win"] = (
        result["status"] == "PASS"
        and full["word_errors"] <= result["arms"]["stock"]["word_errors"]
        and result["effects"][DESIGN["primary_control"]]["paired_95"][0] > 0
    )
    result["lowest_median"] = result["status"] == "PASS" and all(
        v["reduction"] > 0 for v in result["effects"].values()
    )
    return result


def verify(folder, original_folder):
    current, checks = qualification(folder)
    old, _ = qualification(original_folder)
    report = selection(folder)
    meta = matrix_meta(folder, current, old, report)
    require(meta == load(folder / "files/manifest.json"), "different file experiment")
    r = verify_rows(lines(folder / "files/timings.jsonl"), meta, frozen())
    require(r == load(folder / "files/metrics.json"), "summaries differ from raw file records")
    return r, checks, report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=ROOT / "results/retest")
    ap.add_argument("--original", type=Path, default=ROOT / "results/pro")
    opt = ap.parse_args()
    result, _, plan = verify(opt.folder, opt.original)
    print(
        "selected",
        plan["selected"],
        "primary win",
        result["primary_win"],
        "lowest median",
        result["lowest_median"],
    )
    for key, record in result["arms"].items():
        print(
            key,
            record["file_median_ms"],
            record["word_errors"],
            record["reference_words"],
            result["effects"].get(key),
        )
