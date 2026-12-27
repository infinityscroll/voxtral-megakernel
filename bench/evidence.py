"""Fail-closed reconstruction of the GPU results. Standard library only."""

import csv
import gzip
import json
import math
import random
from collections import Counter
from statistics import mean, median

from vox.assets import ROOT, load, digest
from vox.contract import REV, REAL, traffic, prompt
from vox.paired import compare
from vox.stream import Frame, report, quantiles, word_error_rate
from .metrics import validate_gate, validate_files

STUDY = load(ROOT / "manifests/study.json")
AUDIO = load(ROOT / "manifests/audio.json")
ARMS = STUDY["arms"]
NATIVE = ("graph", "graph-layer", "layerwise", "full")
GRAPHS = ("graph", "graph-layer")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def same(row, identity):
    require(all(row.get(k) == v for k, v in identity.items()), "different experiment identity")


def validate_ids(ids):
    require(
        isinstance(ids, list) and ids and all(type(t) is int and 0 <= t < REAL.vocab for t in ids),
        "bad tokens",
    )


def qualification(folder):
    env = load(folder / "environment.json")
    inventory = load(folder / "control-inventory.json")
    meta = {k: inventory[k] for k in ("device", "revision", "binary_sha256", "model_revision", "factor")}
    same(env, {k: v for k, v in meta.items() if k != "factor"})
    require(
        env["model_revision"] == REV and env["lock"] == digest(ROOT / "manifests/linux.lock"),
        "different lock or model",
    )
    cap = env["capacity"]
    require(
        cap["grid"] == cap["sm_count"] * meta["factor"]
        and 0 < meta["factor"] <= cap["active_per_sm"]
        and cap["sm"] == 120
        and cap["cooperative"]
        and not cap["phases"],
        "not the measured resident launch",
    )
    validate_gate(folder, meta)
    extra = ["graph-compact"] if cap.get("file_policy", -1) >= 0 else []
    check = load(folder / "correctness.json")
    require(
        check["audio_manifest"] == digest(ROOT / "manifests/audio.json"), "different speech manifest"
    )
    for clip in AUDIO["clips"]:
        if clip["split"] != "debug":
            continue
        runs = check["greedy"][clip["id"]]
        require([x["mode"] for x in runs] == ARMS + extra, "missing debugging control")
        for run in runs:
            validate_ids(run["ids"])
            require(
                run["ids"] == runs[0]["ids"] and run["text"] == runs[0]["text"],
                "debug transcription changed",
            )
    demo = load(folder / "demo/full.json")
    same(demo, meta)
    reference = check["greedy"][demo["clip"]][0]
    require(
        inventory["ids"] == demo["ids"] == reference["ids"] and demo["text"] == reference["text"],
        "demo/trace discrepancy",
    )
    counts = load(folder / "cupti.json")
    hardware = {}
    for arm in list(NATIVE) + extra:
        steps = counts["modes"][arm]["steps"]
        n = inventory["modes"][arm]["kernels_per_step"]
        require(
            digest(folder / "traces" / f"{arm}.json") == inventory["modes"][arm]["token_sha256"],
            "changed token record",
        )
        for s in steps:
            require(s["union_ns"] > 0 and s["device"] == 0, "invalid activity")
            if arm in GRAPHS or arm in extra:
                require(
                    s["graph_api"] == 1 and s["graph_nodes"] == n and not s["cooperative_api"],
                    "invalid replay",
                )
            else:
                require(
                    s["cooperative_api"] == s["cooperative"] == s["vox_step"] == n
                    and not s["graph_api"]
                    and not s["graph_nodes"],
                    "invalid direct submission",
                )
        hardware[arm] = dict(
            per_tick=n,
            total=n * len(steps),
            ticks=len(steps),
            active_ms_per_tick=mean(s["union_ns"] for s in steps) * 1e-6,
        )
    rows = check["chain"] + check["records"]
    maxima = {
        k: {stat: max(r[k][stat] for r in rows) for stat in ("max_abs", "rel_l2", "rmse")}
        for k in ("hidden", "key", "value", "logits")
    }
    ops = load(folder / "ops.json")
    require(
        sum(x["scores"]["elements"] for x in ops["attention"])
        == REAL.heads * REAL.window * (REAL.window + 1) // 2,
        "incomplete score probe",
    )
    for name, totals in ops["totals"].items():
        require(
            sum(x[name]["different"] for x in ops["attention"]) == totals["mismatches"] == 0
            and sum(x[name]["elements"] for x in ops["attention"]) == totals["elements"],
            "primitive total mismatch",
        )
    return meta, dict(
        capacity=cap,
        numerical=maxima,
        steps=len(rows),
        chain=len(check["chain"]),
        controls=hardware,
        ops=ops["totals"],
        dense=sum(x["elements"] for x in ops["dense"]),
        warnings=sorted(set(w for r in inventory["modes"].values() for w in r["warnings"])),
    )


def choose(cal):
    tuning = [c["id"] for c in AUDIO["clips"] if c["split"] == "calibration"]
    require(tuning == [cal["clip"]], "graph selection must use the one calibration speaker")
    measurements = {}
    for name in GRAPHS:
        blocks = cal["trials"][name]
        require(
            sorted((b["start"], b["rep"]) for b in blocks)
            == sorted((p, j) for p in STUDY["buckets"].values() for j in (0, 1)),
            "bad calibration blocks",
        )
        for b in blocks:
            require(len(b["ms"]) == 20 and all(0 < x < math.inf for x in b["ms"]), "bad graph timing")
        measurements[name] = median(math.log(median(b["ms"])) for b in blocks)
    selected = min(GRAPHS, key=measurements.get)
    require(selected == cal["selected"], "wrong graph retained")
    return selected


def decoder(folder, meta):
    loc = folder / "decoder"
    stamp = load(loc / "manifest.json")
    same(stamp, meta)
    baseline = choose(load(loc / "calibration.json"))
    require(
        stamp["graph_control"] == baseline
        and not stamp["diagnostic"]
        and not (loc / "failure.json").exists(),
        "not a qualifying experiment",
    )
    require(stamp["study"] == digest(ROOT / "manifests/study.json"), "protocol changed")
    fixture = [x for x in AUDIO["clips"] if x["split"] == "debug"][-1]
    require(
        (stamp["clip_id"], stamp["clip_sha256"]) == (fixture["id"], fixture["sha256"]),
        "different teacher input",
    )
    blocks, steps = STUDY["blocks"], STUDY["steps"]
    require((stamp["blocks"], stamp["steps"]) == (blocks, steps), "different study size")
    samples = lines(loc / "events.jsonl")
    buckets = STUDY["buckets"]
    require(len(samples) == blocks * len(buckets) * len(ARMS), "incomplete raw measurement count")
    table = {}
    pairs = {name: [] for name in ARMS if name != "full"}
    rng = random.Random(STUDY["seed"])
    i = 0
    for bucket, start in buckets.items():
        pooled = {name: [] for name in ARMS}
        ids = None
        for block in range(-1, blocks):
            order = ARMS.copy()
            rng.shuffle(order)
            if block < 0:
                continue
            values = {}
            for arm in order:
                sample = samples[i]
                i += 1
                require(
                    (sample["bucket"], sample["mode"], sample["block"], sample["start"], sample["order"])
                    == (bucket, arm, block, start, order.index(arm)),
                    "rotated order or context mismatch",
                )
                row = sample["ms"]
                require(
                    len(row) == steps and all(type(x) in (float, int) and 0 < x < math.inf for x in row),
                    "bad step event",
                )
                ids = sample["controlled_ids"] if ids is None else ids
                validate_ids(ids)
                require(
                    len(ids) == steps
                    and sample["controlled_ids"] == ids
                    and sample["first_difference"] is None,
                    "teacher decisions did not match",
                )
                pooled[arm].extend(row)
                values[arm] = row
            for arm in pairs:
                pairs[arm].append(
                    dict(
                        bucket=bucket,
                        block=block,
                        manifest_sha256=digest(loc / "manifest.json"),
                        graph_ms=values[arm],
                        full_ms=values["full"],
                    )
                )
        total_bytes = blocks * sum(traffic(p)["total"] for p in range(start, start + steps))
        table[bucket] = {}
        for arm, v in pooled.items():
            table[bucket][arm] = dict(
                n=len(v),
                median_ms=median(v),
                **quantiles(v),
                event_seconds_per_audio_hour=45 * mean(v),
                useful_GB_s=total_bytes / (sum(v) * 1e6),
            )
    require(
        lines(loc / "pairs.jsonl") == pairs[baseline],
        "pairs are not the selected arms from the raw data",
    )
    paired = {
        k: compare(
            r,
            buckets=list(buckets),
            blocks=blocks,
            steps=steps,
            seed=STUDY["seed"],
            draws=STUDY["bootstrap"],
        )
        for k, r in pairs.items()
    }
    wins = {k: sum(median(x["full_ms"]) < median(x["graph_ms"]) for x in pairs[k]) for k in pairs}
    summary = load(loc / "comparison.json")
    same(summary, stamp)
    require(paired[baseline] == summary["paired"], "bootstrap is not reproducible")
    return dict(
        selected=baseline,
        contexts=table,
        paired=paired,
        block_wins=wins,
        measured_events=sum(len(r["ms"]) for r in samples),
        peak_allocated=summary["peak_allocated_bytes"],
        peak_reserved=summary["peak_reserved_bytes"],
    )


def files(folder, meta):
    directory = folder / "files"
    raw = lines(directory / "timings.jsonl")
    expected = validate_files(raw, STUDY, AUDIO, meta)
    require(load(directory / "metrics.json") == expected, "file summary differs from raw measurements")
    clips = [x for x in AUDIO["clips"] if x["split"] == "validation"]
    duration = sum(x["duration_s"] for x in clips)
    arms = {}
    for arm in ARMS:
        cases = []
        first = []
        for clip in clips:
            rows = [r for r in raw if r["mode"] == arm and r["clip_id"] == clip["id"]]
            for row in rows:
                validate_ids(row["ids"])
                require(
                    row["duration_s"] == clip["duration_s"] and row["truth"] == clip["text"],
                    "different audio labels",
                )
                require(
                    row["stop"] == ("eos" if row["ids"][-1] == 2 else "audio-cap")
                    and 2 not in row["ids"][:-1],
                    "bad stop",
                )
                if row["stop"] == "audio-cap":
                    require(len(row["ids"]) + len(prompt()) == row["audio_rows"], "wrong file cap")
            cases.append(median(r["latency_ms"] for r in rows))
            first.append(next(r for r in rows if r["rep"] == 0))
        arms[arm] = dict(
            **expected["arms"][arm],
            per_clip_ms=cases,
            real_time_factor=sum(cases) / 1000 / duration,
            stops=dict(Counter(r["stop"] for r in first)),
            decisions=sum(len(r["ids"]) for r in first),
            raw_wer=word_error_rate((r["truth"], r["text"]) for r in first),
        )
    for arm in ARMS:
        if arm == "full":
            continue
        arms[arm]["clips_won_by_full"] = sum(
            x < y for x, y in zip(arms["full"]["per_clip_ms"], arms[arm]["per_clip_ms"])
        )
    return dict(
        arms=arms,
        files=len(clips),
        duration_s=duration,
        timed_files=len(raw),
        status=expected["status"],
        errors=expected["errors"],
        memory=load(directory / "memory.json"),
    )


def activity(folder, meta):
    record = load(folder / "active.json")
    same(record, meta)
    n = record["ticks"]
    require(n == 200 and record["status"] == "PASS", "missing GPU-active diagnostic")
    rows = {}
    for name in ARMS:
        data = record["modes"][name]
        require(
            data["ids"] == record["modes"]["stock"]["ids"] and len(data["ids"]) == n + 1,
            "different CUPTI transcript",
        )
        require(
            len(data["ticks"]) == n
            and all(
                0 < t["busy_ns"] <= t["summed_ns"] and t["kernels"] and not t["dropped"]
                for t in data["ticks"]
            ),
            "invalid activity records",
        )
        value = sum(t["busy_ns"] for t in data["ticks"]) * 1e-9 * (3600 / (n * 0.08))
        require(
            math.isclose(value, data["active_seconds_per_audio_hour"], rel_tol=1e-10),
            "union total mismatch",
        )
        rows[name] = value
    return rows


def read_stream(path):
    if path.is_file():
        return load(path)
    with gzip.open(str(path) + ".gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def streams(folder, meta, selected, ticks=11250):
    out = {}
    matches = {}
    transcripts = {}
    requested = ["full", selected, "stock", "layerwise"]
    other = next(g for g in GRAPHS if g != selected)
    if any((folder / "stream").glob(f"{other}-paced-{ticks}.json*")):
        requested.append(other)
    for arm in requested:
        record = read_stream(folder / "stream" / f"{arm}-paced-{ticks}.json")
        same(record, meta)
        r = record["result"]
        require(
            record["audio_attention"] == "sdpa" and record["text_attention"] == "eager",
            "different online backend",
        )
        require(
            r["mode"] == arm
            and r["complete"]
            and r["requested_ticks"] == ticks
            and len(r["ids"]) == ticks + 1,
            "truncated stream",
        )
        validate_ids(r["ids"])
        require(2 not in r["ids"][:-1], "continued after EOS")
        frames = [Frame(**row) for row in r["frames"]]
        summary = report(frames, expected=ticks, audio_seconds=ticks * 0.08, mode="paced")
        require(summary == r["summary"], "timeline summary mismatch")
        require(all(f.ready_ms == 80 * f.index for f in frames), "nominal release schedule changed")
        require(
            len(frames) == ticks and frames[-1].emit_ms <= r["steady_elapsed_ms"],
            "inconsistent wall time",
        )
        worst = max(frames, key=lambda f: f.emit_ms - 80 * f.index)
        out[arm] = dict(
            **summary,
            max_age_ms=worst.emit_ms - 80 * worst.index,
            worst_tick=worst.index,
            initial_ms=r["initial_ms"],
            elapsed_ms=r["steady_elapsed_ms"],
            peak_allocated=record["peak_allocated_bytes"],
            peak_reserved=record["peak_reserved_bytes"],
        )
        transcripts[arm] = (r["text"], r["ids"])
    for arm, (text, ids) in transcripts.items():
        stock = transcripts["stock"]
        matches[arm] = dict(
            text=text == stock[0],
            ids=ids == stock[1],
            first_difference=next((i for i, (x, y) in enumerate(zip(ids, stock[1])) if x != y), None),
        )
    matched = all(v["ids"] and v["text"] for v in matches.values()) and not any(
        d["dropped"] for d in out.values()
    )
    return dict(
        arms=out,
        decisions=ticks + 1,
        parity=matches,
        all_streams_match=matched,
        all_deadlines_met=not any(d["missed"] for d in out.values()),
    )


def clip_intervals(study, draws=10000, seed=1759):
    """Exploratory paired speaker resampling. This is not the primary decoder statistic."""
    rng = random.Random(seed)
    first = study["arms"]["full"]["per_clip_ms"]
    arms = {k: v["per_clip_ms"] for k, v in study["arms"].items() if k != "full"}
    reductions = {k: [] for k in arms}
    for _ in range(draws):
        index = rng.choices(range(len(first)), k=len(first))
        full = median(first[i] for i in index)
        for name, rows in arms.items():
            reductions[name].append(1 - full / median(rows[i] for i in index))
    return {
        name: dict(
            reduction=1 - median(first) / median(v),
            paired_95=[sorted(reductions[name])[math.ceil(draws * q) - 1] for q in (0.025, 0.975)],
        )
        for name, v in arms.items()
    }


def online(folder, meta):
    data = load(folder / "online-check.json")
    same(data, meta)
    require(
        data["status"] == "PASS"
        and not data["errors"]
        and data["audio_attention"] == "sdpa"
        and data["text_attention"] == "eager",
        "online smoke failed",
    )
    reference = data["api"][0]
    require(
        [a["mode"] for a in data["api"]] == ["hf-generate", "stock", "full"]
        and all(a["ids"] == reference["ids"] and a["text"] == reference["text"] for a in data["api"]),
        "API divergence",
    )
    out = {}
    for kind, n in [("paced", 32), ("burst", 200)]:
        ref = data["streams"][f"stock-{kind}-{n}"]
        out[kind] = {}
        for name in ARMS:
            row = data["streams"][f"{name}-{kind}-{n}"]
            frames = [Frame(**event) for event in row["frames"]]
            metrics = report(frames, expected=n, audio_seconds=n * 0.08, mode=kind)
            require(
                row["complete"] and row["ids"] == ref["ids"] and row["summary"] == metrics,
                "unmatched short stream",
            )
            out[kind][name] = dict(
                decoder_ms=metrics["decoder_gpu_ms"],
                service_ms=metrics["service_ms"],
                ticks=n,
                missed=metrics.get("missed"),
                wall_ms=row["steady_elapsed_ms"],
                rtf=row["steady_elapsed_ms"] / (80 * n),
            )
    return dict(samples=out, text=reference["text"], decisions=len(reference["ids"]))


def profile(folder, meta):
    same(load(folder / "profile/full.json"), meta)
    with (folder / "profile/counters.csv").open() as f:
        units, row = list(csv.DictReader(f))
    require("vox_step" in row["Kernel Name"] and row["CC"] == "12.0", "wrong kernel profile")
    counters = {
        "dram_reads": "dram__bytes_op_read.sum",
        "dram_writes": "dram__bytes_op_write.sum",
        "dram_peak": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "active_warps": "sm__warps_active.avg.pct_of_peak_sustained_active",
        "barrier": "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
        "long_scoreboard": "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
        "short_scoreboard": "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    }
    return {k: float(row[v]) for k, v in counters.items()}


def telemetry(folder, plan, expected):
    samples = lines(folder / plan / "telemetry.jsonl")
    require(len(samples) == expected, "missing telemetry rows")
    points = [s["sample"] for s in samples if s["sample"] is not None]
    if not points:
        return dict(observed=0)
    return dict(
        observed=len(points),
        **{k: [min(x[k] for x in points), max(x[k] for x in points)] for k in points[0]},
    )


def collect(folder, *, partial=False):
    """A missing result in a live development report must be explicit, never zero."""
    identity, checks = qualification(folder)
    timed = decoder(folder, identity)
    offset = activity(folder, identity)
    f = s = None
    if not partial or (folder / "files/metrics.json").is_file():
        f = files(folder, identity)
        f["exploratory"] = clip_intervals(f)
        f["telemetry"] = telemetry(folder, "files", f["files"])
    if not partial or all(
        any((folder / "stream").glob(f"{a}-paced-11250.json*"))
        for a in ["full", timed["selected"], "layerwise", "stock"]
    ):
        s = streams(folder, identity, timed["selected"])
    timed["telemetry"] = telemetry(folder, "decoder", STUDY["blocks"] * len(STUDY["buckets"]))
    qualified = bool(
        f
        and f["status"] == "PASS"
        and all(a["word_errors"] <= f["arms"]["stock"]["word_errors"] for a in f["arms"].values())
    )
    upper = timed["paired"][timed["selected"]]["paired_percentile_95"][1]
    return dict(
        identity=identity,
        checks=checks,
        profile=profile(folder, identity),
        decoder=timed,
        files=f,
        streams=s,
        online=online(folder, identity),
        active=offset,
        decoder_win=(qualified and upper < 1) if f else None,
    )
