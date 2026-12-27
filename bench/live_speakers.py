"""Freeze, run or recheck the local paired Voxtral speaker and delay study."""

import argparse
from collections import Counter, defaultdict
from copy import copy
import gc
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import time
import wave
import weakref

from vox import doctor
from vox.assets import FILES, ROOT, digest, load
from vox.contract import EOS, REV
from vox.live import Layout, RATE
from . import live_corpus, live_matrix, live_replay
from .evidence import qualification, require, validate_ids
from .live_profile import fill_ticks
from .word_score import NS_PER_SAMPLE, paired, score

STUDY = live_matrix.STUDY
PRIMARY = STUDY["primary_delay_ms"]
PACKET = STUDY["packet_samples"]
STOCK = "eager/stock"
SMOKE = "DEVELOPMENT_SMOKE"
QUICK = "ONE_PASS_DIAGNOSTIC"
FULL = "FOUR_PASS_PAIRED"
DEV_START, DEV_STOP = 368 * RATE, 384 * RATE
DEV_PCM = "cea1b292485ddc970ed011726e34554a1bee934cee892db7b84e62e5a6aadfe4"
META = ("device", "revision", "binary_sha256", "model_revision", "factor")


def elapsed(start):
    return (time.monotonic_ns() - start) / 1e6


def write(path, obj):
    """Never amend an old attempt, including a partial result."""
    compressed = path.suffix == ".gz"
    raw = (json.dumps(obj, allow_nan=False, indent=None if compressed else 2) + "\n").encode()
    with path.open("xb") as f:
        f.write(gzip.compress(raw, compresslevel=3, mtime=0) if compressed else raw)


def arm(name):
    fields = name.split("/")
    if len(fields) == 2:
        fields.append("processor")
    require(
        len(fields) == 3
        and fields[0] in ("eager", "graph", "exact", "fused")
        and fields[1] in ("stock", "full", "layerwise", "graph", "graph-layer", "graph-compact")
        and fields[2] in ("processor", "cached", "cuda")
        and (fields[1] != "stock" or name == STOCK),
        f"unsupported or unqualified schedule: {name}",
    )
    return tuple(fields)


def card(d):
    """Keep identity, not private paths or an inventory of environment variables."""
    doctor.check_host(d["role"], d["device"], d["driver"])
    doctor.check_plan(d["plan"], role=d["role"])
    require(
        d["model_revision"] == REV == STUDY["model_revision"]
        and d["factor"] == 3
        and d["visible_gpus"] == 1
        and d["compute_capability"] == [12, 0]
        and d["math"] == {"tf32": False, "reduced_precision": False}
        and d["lock_sha256"] == digest(doctor.LOCK)
        and re.fullmatch("[0-9a-f]{40}", d["revision"])
        and re.fullmatch("[0-9a-f]{64}", d["binary_sha256"]),
        "invalid doctor identity or math",
    )
    fields = META + (
        "role",
        "plan",
        "driver",
        "torch",
        "cuda",
        "model_source_sha256",
        "lock_sha256",
        "math",
    )
    return {k: d[k] for k in fields}


def selection(cal):
    # The first screen arm is its declared comparator. In the factorial, the
    # direct decoder with eager audio is the no-graph implementation.
    names = cal["arms"]
    simple = "eager/full" if cal["plan"] == "cells" else names[0]
    require(simple != STOCK, "use a native comparator first in a development screen")
    times = {a: cal["timings"][a]["block_mean_ms"] for a in names}
    if cal["plan"] == "resident":
        # Listed in increasing implementation complexity. Each promotion must
        # beat the retained simpler schedule by the frozen paired-block rule.
        selected, comparisons = simple, []
        for name in names[1:]:
            change = live_matrix.effects(times, selected, name)
            comparisons.append(change)
            if (
                change["reduction"] >= STUDY["minimum_effect_fraction_dev"]
                and change["paired_95"][0] > 0
            ):
                selected = name
        return dict(simple=simple, selected=selected, comparisons=comparisons)
    comparisons = [live_matrix.effects(times, simple, a) for a in names if a not in (simple, STOCK)]
    eligible = [simple] + [
        p["candidate"]
        for p in comparisons
        if p["reduction"] >= STUDY["minimum_effect_fraction_dev"] and p["paired_95"][0] > 0
    ]
    selected = min(eligible, key=lambda a: cal["timings"][a]["median_block_mean_ms"])
    return dict(simple=simple, selected=selected, comparisons=comparisons)


def freeze(opts, also):
    """CPU: reconstruct development measurements and qualification before any speech access."""
    doc = load(opts.doctor)
    require(
        doc.get("verified_sha256") == FILES or doc.get("check") == "build-only",
        "need a GPU doctor report",
    )
    identity = card(doc)
    meta, proof = qualification(opts.proof)
    from . import resident

    bank = load(opts.calibration / "plan.json")["plan"] == "resident"
    driver = resident if bank else live_matrix
    cal = resident.verify(opts.calibration) if bank else live_matrix.summary(opts.calibration)
    require(
        cal == load(opts.calibration / "summary.json")
        and cal["status"] == "MEASURED"
        and cal["plan"] in ("cells", "screen", "resident")
        and cal["driver"] == digest(driver.__file__)
        and not (opts.calibration / "failed.json").exists(),
        "incomplete or changed development calibration",
    )
    require(
        meta == {k: cal[k] for k in META} == {k: identity[k] for k in META}
        and proof["capacity"] == identity["plan"],
        "doctor, qualification and calibration differ",
    )
    validate_ids(cal["ids"])
    require(
        len(cal["ids"]) > STUDY["warmup_burst_ticks"]
        and EOS not in cal["ids"][:-1]
        and cal["stop"] == ("eos" if cal["ids"][-1] == EOS else "audio-cap")
        and re.fullmatch("[0-9a-f]{64}", cal["sha256"]),
        "invalid calibration tape",
    )
    choice = selection(cal)
    arms = [STOCK, choice["selected"], *also]
    require(
        all(a in cal["arms"] for a in arms[1:]) and len(set(map(arm, arms))) == len(arms),
        "duplicate or uncalibrated schedule",
    )
    receipts = {
        name: digest(opts.proof / name)
        for name in ("environment.json", "control-inventory.json", "correctness.json", "cupti.json")
    }
    graph_kinds = {arm(a)[0] for a in arms} - {"eager"}
    if graph_kinds - {"graph"}:
        require(
            bank and digest(opts.calibration / "features.json") == cal["feature_sha256"],
            "need the verified resident and frontend screen",
        )
        features = load(opts.calibration / "features.json")
        for label in arms:
            require(features[arm(label)[2]]["bf16_mismatches"] == 0, "changed encoder mel input")
    if graph_kinds:
        audio = load(opts.audio_proof / "audio-graph.json")
        trace = load(opts.audio_proof / "audio-graph-trace.json")
        require(
            audio["status"] == trace["status"] == "PASS"
            and audio["revision"] == meta["revision"]
            and audio["device"] == meta["device"]
            and audio["protocol_sha256"] == cal["protocol"]
            and audio["checked_continuations"] >= 352
            and audio["encoder"]["replays"] >= 203
            and trace["graph_launches"] == 2
            and trace["kernel_nodes_per_replay"] > 1,
            "missing audio qualification",
        )
        for name in ("audio-graph.json", "audio-graph-trace.json"):
            receipts[name] = digest(opts.audio_proof / name)
    for kind in sorted(graph_kinds - {"graph"}):
        folder = getattr(opts, kind + "_proof")
        data, trace = load(folder / "audio-graph.json"), load(folder / "audio-graph-trace.json")
        require(
            data["device"] == meta["device"]
            and data["revision"] == meta["revision"]
            and data["protocol_sha256"] == cal["protocol"]
            and data["variant"] == kind
            and data["status"] == trace["status"] == "PASS"
            and data["checked_continuations"] >= 352
            and data["encoder"]["replays"] == data["checked_continuations"]
            and trace["graph_launches"] == 2
            and trace["kernel_nodes_per_replay"] > 1,
            "failed bank qualification",
        )
        for name in ("audio-graph.json", "audio-graph-trace.json"):
            receipts[kind + "/" + name] = digest(folder / name)
        if kind == "fused":
            receipts["audio_binary_sha256"] = data["encoder"]["audio_binary_sha256"]
            for r in (
                json.loads(line) for line in (opts.calibration / "bursts.jsonl").read_text().splitlines()
            ):
                if r["arm"].startswith("fused/"):
                    require(
                        r["audio"]["audio_binary_sha256"] == receipts["audio_binary_sha256"],
                        "different audio primitive binary",
                    )
    return dict(
        schema="vox.live.speakers.lock.1",
        protocol=cal["protocol"],
        corpus=live_corpus.MANIFEST_SHA256,
        identity=identity,
        doctor_sha256=digest(opts.doctor),
        proof_sha256=receipts,
        calibration_sha256=digest(opts.calibration / "summary.json"),
        rows_sha256=cal["rows_sha256"],
        selection=choice,
        arms=arms,
        delays=STUDY["delay_ms"],
        passes=STUDY["timed_passes"],
        packet_samples=PACKET,
        seed=STUDY["seed"],
        debug={k: cal[k] for k in ("ids", "sha256", "stop", "final_text")},
        code={
            s: digest(ROOT / s)
            for s in (
                "bench/live_speakers.py",
                "bench/live_soak.py",
                "bench/resident.py",
                "vox/pcm_source.py",
                "vox/fused_graph.py",
                "vox/audio_ops.py",
                "cuda/audio_ops.cu",
                "bench/live_replay.py",
                "bench/live_matrix.py",
                "bench/word_score.py",
                "bench/metrics.py",
                "bench/live_corpus.py",
                "vox/stream.py",
                "vox/contract.py",
                "vox/incremental.py",
                "vox/online.py",
                "vox/live.py",
                "vox/runtime.py",
                "vox/audio_graph.py",
                "vox/live_features.py",
                "vox/fill_graph.py",
            )
        },
    )


def inputs(directory, mode, scratch):
    """No downloading or automatic repair. Only the smoke path stages a WAV."""
    if mode != SMOKE:
        rows = live_corpus.corpus(directory, group="accented")
        require(
            len(rows) == len({r["id"] for r in rows}) == len({r["speaker"] for r in rows}) == 27
            and all(r["group"] == "accented" for r in rows)
            and sum(r["samples"] for r in rows) == 6_547_660,
            "incomplete accented roster",
        )
        return directory, rows
    (row,) = live_corpus.corpus(directory, group="development")
    require(row["id"] == "ami-IN1001-A", "not the development channel")
    n = DEV_STOP - DEV_START
    with wave.open(str(directory / row["file"])) as src, wave.open(
        str(scratch / row["file"]), "wb"
    ) as dst:
        src.setpos(DEV_START)
        dst.setparams((1, 2, RATE, n, "NONE", "not compressed"))
        dst.writeframes(src.readframes(n))
    words = [
        dict(word=w["word"], end_sample=w["end_sample"] - DEV_START)
        for w in load(directory / row["reference"])
        if DEV_START < w["end_sample"] <= DEV_STOP
    ]
    require(len(words) == 45, "unexpected development slice")
    write(scratch / row["reference"], words)
    wav, ref = scratch / row["file"], scratch / row["reference"]
    clip = dict(
        row,
        samples=n,
        words=len(words),
        first_end_sample=words[0]["end_sample"],
        last_end_sample=words[-1]["end_sample"],
        wav_sha256=digest(wav),
        reference_sha256=digest(ref),
        pcm_f32le_sha256=DEV_PCM,
    )
    live_corpus.verify(clip, wav.read_bytes(), ref.read_bytes())
    return scratch, [clip]


def schedule(rows, arms, passes):
    """Assign adjacent Williams rows to each speaker, then shuffle speakers within each pass."""
    orders = live_matrix.balance(arms, len(rows) * passes, seed=STUDY["seed"])
    rng = random.Random(STUDY["seed"])
    jobs = []
    for rep in range(passes):
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        for i in indices:
            order = orders[i * passes + rep]
            for j, name in enumerate(order):
                jobs.append(
                    dict(
                        sequence=len(jobs),
                        rep=rep,
                        order=j,
                        arm=name,
                        clip_id=rows[i]["id"],
                        speaker=rows[i]["speaker"],
                        previous=order[j - 1] if j else "fresh",
                    )
                )
    return jobs


def make_plan(lock, lock_sha, rows, mode, sweep):
    require(mode in (SMOKE, QUICK, FULL) and type(sweep) is bool, "invalid study scope")
    passes = lock["passes"] if mode == FULL else 1
    jobs = [dict(j, study_mode=mode) for j in schedule(rows, lock["arms"], passes)]
    delays = lock["delays"] if sweep else [PRIMARY]
    require(delays[0] == PRIMARY == 480 and PACKET == 320, "invalid primary delay or packet clock")
    return dict(
        schema="vox.live.speakers.plan.1",
        lock_sha256=lock_sha,
        mode=mode,
        sweep=sweep,
        passes=passes,
        delays=delays,
        jobs=jobs,
        arms=lock["arms"],
        group=rows[0]["group"],
        speakers=len(rows),
        audio_seconds=sum(r["samples"] for r in rows) / RATE,
        within_rows=Counter(r["previous"] + " -> " + r["arm"] for r in jobs),
        chronological=Counter(a["arm"] + " -> " + b["arm"] for a, b in zip(jobs, jobs[1:])),
    )


def metadata(job, clip, delay, plan_hash, lock):
    encoder, mode, frontend = arm(job["arm"])
    return dict(
        **job,
        **{k: lock["identity"][k] for k in (*META, "role")},
        protocol=lock["protocol"],
        plan_sha256=plan_hash,
        mode=mode,
        encoder=encoder,
        frontend=frontend,
        delay_ms=delay,
        profile="none",
        clock="paced",
        printing=False,
        warmup=True,
        **{k: clip[k] for k in ("samples", "wav_sha256", "pcm_f32le_sha256", "reference_sha256")},
    )


def timeline(r):
    """Reconstruct sender releases, packet ownership, cursor and drain from actual raw events."""
    origin, n, ids = r["origin_ns"], r["samples"], r["ids"]
    layout = Layout(r["delay_ms"])
    validate_ids(ids)
    require(
        r["complete"] is True
        and r["status"] == "COMPLETE"
        and r["unconsumed"] == 0
        and EOS not in ids[:-1]
        and len(ids) == len(r["ticks"]) <= layout.decisions(n)
        and (
            (r["stop_reason"] == "eos" and ids[-1] == EOS)
            or (r["stop_reason"] == "audio-cap" and ids[-1] != EOS and len(ids) == layout.decisions(n))
        ),
        "incomplete recognition or invalid stop",
    )
    packets = r["packets"]
    require(len(packets) == (n + PACKET - 1) // PACKET, "missing sender packet")
    ready = dequeued = origin
    for k, p in enumerate(packets, 1):
        end = min(k * PACKET, n)
        require(
            all(type(p[k]) is int for k in ("end_sample", "due_ns", "ready_ns", "dequeued_ns"))
            and p["end_sample"] == end
            and p["due_ns"] == origin + end * NS_PER_SAMPLE
            and max(ready, p["due_ns"]) <= p["ready_ns"] <= p["dequeued_ns"]
            and p["dequeued_ns"] >= dequeued,
            "bad packet release or order",
        )
        ready, dequeued = p["ready_ns"], p["dequeued_ns"]
    require(dequeued <= r["eof_ns"] <= r["final_ns"], "invalid EOF")
    last = origin
    for i, t in enumerate(r["ticks"]):
        end = layout.bounds(i)[1]
        require(
            all(
                type(t[k]) is int
                for k in ("index", "position", "token", "begin_ns", "id_ns", "delivered_ns")
            )
            and t["index"] == i
            and t["position"] == layout.prefix + i - 1
            and t["token"] == ids[i]
            and t["required"] == end
            and t["samples"] == min(end, n)
            and t["draining"] is (end > n)
            and last <= t["begin_ns"] <= t["id_ns"] <= t["delivered_ns"] <= r["final_ns"]
            and "phases" not in t,
            "bad decision clock, position or token",
        )
        if end > n:
            require(t["begin_ns"] >= r["eof_ns"], "drain before EOF")
        else:
            packet = (end - 1) // PACKET
            p = packets[packet]
            next_read = packets[packet + 1]["dequeued_ns"] if packet + 1 < len(packets) else r["eof_ns"]
            require(
                t["due_ns"] == origin + end * NS_PER_SAMPLE
                and t["packet_due_ns"] == p["due_ns"]
                and t["ready_ns"] == p["ready_ns"]
                and t["dequeued_ns"] == p["dequeued_ns"] <= t["begin_ns"]
                and t["delivered_ns"] <= next_read,
                "wrong packet or early tick",
            )
        last = t["delivered_ns"]
    require(r["ticks"][-1]["samples"] == n, "unconsumed PCM tail")
    for e in r["events"]:
        i = e["index"]
        require(type(i) is int and 0 <= i < len(ids), "unknown text decision")
        t = r["ticks"][i]
        # At audio-cap the last commit and final are produced just after the last on_tick.
        cap = i == len(ids) - 1 and r["stop_reason"] == "audio-cap" and e["kind"] != "partial"
        require(
            e["id_ns"] == t["id_ns"] <= e["received_ns"] <= (r["final_ns"] if cap else t["delivered_ns"])
            and e["audio_samples"] == t["samples"]
            and e["draining"] is t["draining"]
            and (e["kind"] != "final" or i == len(ids) - 1),
            "unbound client receipt",
        )
    audio = r["audio"]
    require(audio["kind"] == r["encoder"], "audio fallback")
    if r["encoder"] in ("graph", "exact", "fused"):
        bank = r["encoder"] != "graph"
        count = len(ids) - 1
        fill = min(fill_ticks(layout.delay_ms), count)
        require(
            audio["captures"]
            == audio["setup_replays"]
            == (1 + fill_ticks(layout.delay_ms) if bank else 1)
            and audio.get("fill_replays", 0) == (fill if bank else 0)
            and audio["setup_device_cursor_check"]
            and not audio["failed"]
            and audio["eager_fill_ticks"] == (0 if bank else fill)
            and audio["replays"] == count - (0 if bank else fill)
            and audio["staged_continuations"] == count
            and audio["prefix_positions"] == 4 * layout.prefix
            and audio["cuda_cast_continuations"] == (count if r["frontend"] == "cuda" else 0)
            and audio["blocking_h2d_continuations"] == (0 if r["frontend"] == "cuda" else count)
            and audio["encoder_positions"] == 4 * (layout.prefix + count),
            "wrong audio replay coverage",
        )
    require(
        r["summary"] == live_replay.metrics(r) and r["summary"]["ticks"] > 0, "changed replay metrics"
    )


def rescore(r, ref):
    timeline(r)
    value = score(ref, r["events"], r["origin_ns"], r["final_text"], r["samples"])
    require(value["complete"] and not value["early_receipts"], "incomplete or early client output")
    return value


def gpu_gate(opts, lock):
    identity = lock["identity"]
    require(card(doctor.diagnose(role=identity["role"])) == identity, "loaded build differs from lock")
    kinds = {arm(a)[0] for a in lock["arms"]} - {"eager"}
    for kind in sorted(kinds - {"graph"}):
        require(
            live_matrix.gate(opts.proof, getattr(opts, kind + "_proof"))
            == {k: identity[k] for k in META},
            "wrong audio bank proof",
        )
        if kind == "fused":
            from vox.audio_ops import Ops

            require(
                Ops().digest == lock["proof_sha256"]["audio_binary_sha256"], "audio op binary mismatch"
            )
    if kinds:
        # Includes the raw Nsight export and native launch qualification.
        require(
            live_matrix.gate(opts.proof, opts.audio_proof) == {k: identity[k] for k in META},
            "wrong live graph binary",
        )


def client(engine, name, clock):
    # As in live_matrix, switch schedules only between closed session leases.
    require(engine._count == 0 and engine.profile == "none", "concurrent or profiled session")
    engine.audio, engine.mode, engine.frontend = arm(name)
    return live_replay.Client(engine, clock)


def warm(engine, name, tape, bank=None):
    start = time.monotonic_ns()
    keep = bank is not None and arm(name)[0] in ("exact", "fused")
    c = client(copy(engine) if keep else engine, name, "burst")
    try:
        r = c.burst(tape)
        require(r["complete"] and r["summary"]["ticks"] == STUDY["warmup_burst_ticks"], "short warmup")
        result = dict(
            sha256=r["pcm_f32le_sha256"], ids=r["ids"], stop=r["stop_reason"], final_text=r["final_text"]
        )
        if keep:
            bank[name] = c
    finally:
        if not keep or name not in bank:
            c.close()
    report = dict(ms=elapsed(start), debug=result)
    if keep:
        report.update(
            session_setup_ms=r["session_setup_ms"],
            decoder_capture_ms=r["decoder_capture_ms"],
            audio_capture_ms=r["audio"]["capture_ms"],
        )
    return report


def capture(engine, gpu, telemetry, path, base, clip, expected, lock, retained=None):
    """Only the independent source opens this request's PCM. Save failed attempts too."""
    result = {
        k: v
        for k, v in expected.items()
        if k not in ("clock", "samples", "delay_ms", "pcm_f32le_sha256")
    }
    result["status"] = "INCOMPLETE"
    c = None
    try:
        result["telemetry"] = telemetry()
        gpu.synchronize()
        gpu.reset_peak_memory_stats()
        result["start_ns"] = time.monotonic_ns()
        if retained is None:
            c = client(engine, expected["arm"], "paced")
        else:
            c = retained
            c.reuse("paced")
        gpu.synchronize()
        result["session_ready_ns"] = time.monotonic_ns()
        c.paced(base / clip["file"], packet_size=PACKET)
        gpu.synchronize()
        result["end_ns"] = time.monotonic_ns()
        result.update(c.data)
        native = c.session.backend.native
        cursor = int(native.ctrl[1].item()) if native is not None else None
        require(native is None or native.position == cursor, "wrong device cursor")
        result.update(
            status="COMPLETE",
            plan=c.session.backend.plan,
            cursor=cursor,
            decoder_graphs=sorted(native.graphs) if native is not None else [],
            peak_allocated=gpu.max_memory_allocated(),
            peak_reserved=gpu.max_memory_reserved(),
        )
        validate_identity(result, expected, lock)
        result["score"] = rescore(result, reference(base, clip))
    except BaseException as exc:
        if c is not None:
            result.update(c.data)
        result.update(status="INCOMPLETE", failure=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        try:
            if c is not None and retained is None:
                c.close()
        finally:
            write(path, result)


def execute(folder, delay, plan, lock, plan_hash, clips, base):
    import torch
    from vox.online import LiveTranscriber
    from .compare import telemetry

    folder.mkdir()
    gpu = torch.cuda
    gpu.synchronize()
    gpu.reset_peak_memory_stats()
    start = time.monotonic_ns()
    # One constructor per delay: includes verification, conditioning and the
    # delay-specific native pack shared by all fresh requests in this block.
    engine = LiveTranscriber(delay_ms=delay, decoder="full", audio="eager", factor=3, profile="none")
    resident = weakref.ref(engine)
    bank = {}
    gpu.synchronize()
    setup = dict(
        resident_init_ms=elapsed(start), init_peak_allocated=gpu.max_memory_allocated(), warmup={}
    )
    try:
        begin = time.monotonic_ns()
        tape = live_replay.tape(STUDY["warmup_burst_ticks"], engine.layout)
        setup["debug_tape_ms"] = elapsed(begin)
        for name in plan["arms"]:
            w = warm(engine, name, tape, bank)
            setup["warmup"][name] = w
            target = lock["debug"] if delay == PRIMARY else setup["warmup"][STOCK]["debug"]
            require(w["debug"] == target, f"{delay} {name}: development output mismatch")
        write(folder / "setup.json", setup)
        for job in plan["jobs"]:
            clip = clips[job["clip_id"]]
            path = folder / f"{job['sequence']:04d}.json.gz"
            capture(
                engine,
                gpu,
                telemetry,
                path,
                base,
                clip,
                metadata(job, clip, delay, plan_hash, lock),
                lock,
                bank.get(job["arm"]),
            )
            print(
                delay,
                job["sequence"] + 1,
                "/",
                len(plan["jobs"]),
                job["clip_id"],
                job["arm"],
                flush=True,
            )
        require(engine._count == 0, "unclosed lease")
    finally:
        begin = time.monotonic_ns()
        while bank:
            bank.popitem()[1].close()
        del engine
        gc.collect()
        gpu.empty_cache()
        gpu.synchronize()
        write(
            folder / "cost.json",
            dict(
                teardown_ms=elapsed(begin),
                block_wall_ms=elapsed(start),
                remaining_allocated=gpu.memory_allocated(),
            ),
        )
    require(resident() is None, "resident still referenced; refusing to load the next delay")


def reference(base, clip):
    raw = (base / clip["reference"]).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == clip["reference_sha256"], "reference changed")
    return json.loads(raw)


def validate_identity(r, expected, lock):
    require(all(r.get(k) == v for k, v in expected.items()), "wrong clip, PCM, schedule or order")
    if r["encoder"] in ("exact", "fused"):
        require(r.get("reused") is True, "bank not reused")
        if r["encoder"] == "fused":
            require(
                r["audio"]["audio_binary_sha256"] == lock["proof_sha256"]["audio_binary_sha256"],
                "unexpected fused binary",
            )
    native = r["mode"] != "stock"
    cursor = Layout(r["delay_ms"]).prefix + len(r["ids"]) - 1
    graphs = (
        ["graph", "short-graph"]
        if r["mode"] == "graph-compact"
        else ([r["mode"]] if r["mode"].startswith("graph") else [])
    )
    require(
        r["plan"] == (lock["identity"]["plan"] if native else None)
        and r["cursor"] == (cursor if native else None)
        and r["decoder_graphs"] == graphs
        and (r["decoder_capture_ms"] > 0 if graphs else r["decoder_capture_ms"] == 0),
        "wrong decoder plan, capture or cursor",
    )
    require(
        all(
            type(r[k]) is int
            for k in ("start_ns", "session_ready_ns", "origin_ns", "eof_ns", "final_ns", "end_ns")
        )
        and r["start_ns"] <= r["session_ready_ns"] <= r["origin_ns"] <= r["final_ns"] <= r["end_ns"]
        and 0 < r["peak_allocated"] <= r["peak_reserved"],
        "invalid request or memory limits",
    )
    sample = r["telemetry"]
    require(
        sample is None
        or all(
            math.isfinite(sample[k])
            for k in ("sm_mhz", "memory_mhz", "power_w", "temperature_c", "memory_mib")
        ),
        "invalid telemetry",
    )


def observe(series, r):
    s = r["score"]
    for key in (
        "first_partial_ms",
        "first_commit_ms",
        "first_committed_word_ms",
        "finalization_ms",
        "speech_end_to_final_ms",
    ):
        series[key].extend([] if s[key] is None else [s[key]])
    series["revisions"].append(s["revisions"])
    series["missing_telemetry"].append(r["telemetry"] is None)
    series["decoder_capture_ms"].append(0.0 if r.get("reused") else r["decoder_capture_ms"])
    if r["encoder"] == "graph":
        series["audio_capture_ms"].append(r["audio"]["capture_ms"])
    series["pre_eof"].append(
        any(p["received_ns"] < r["origin_ns"] + r["samples"] * NS_PER_SAMPLE for p in s["pairs"])
    )
    series["session_setup_ms"].append((r["session_ready_ns"] - r["start_ns"]) / 1e6)
    series["request_wall_ms"].append((r["end_ns"] - r["start_ns"]) / 1e6)
    series["peak_allocated"].append(r["peak_allocated"])
    series["peak_reserved"].append(r["peak_reserved"])
    series["backlog"].append(r["summary"]["backlog"])
    series["packet_jitter_ms"].extend((p["ready_ns"] - p["due_ns"]) / 1e6 for p in r["packets"])
    for t in r["ticks"]:
        span = (t["delivered_ns"] - t["begin_ns"]) / 1e6
        if not t["index"]:
            series["prefill_ms"].append(span)
        elif t["draining"]:
            series["drain_tick_ms"].append(span)
        else:
            series["service_ms"].append(span)
            if r["encoder"] in ("graph", "exact", "fused"):
                kind = "fill" if t["index"] <= fill_ticks(r["delay_ms"]) else "replay"
                series[kind + "_service_ms"].append(span)
            series["queue_ms"].append((t["begin_ns"] - t["ready_ns"]) / 1e6)
            series["scheduled_to_id_ms"].append((t["id_ns"] - t["due_ns"]) / 1e6)
            series["scheduled_to_delivery_ms"].append((t["delivered_ns"] - t["due_ns"]) / 1e6)


def timing(series):
    ids = series["scheduled_to_id_ms"]
    late = sum(v > STUDY["steady_tick_ms"] for v in ids)
    return dict(
        sessions=len(series["revisions"]),
        revisions=sum(series["revisions"]),
        missing_telemetry=sum(series["missing_telemetry"]),
        sessions_with_pre_eof_match=sum(series["pre_eof"]),
        late_ticks=late,
        late_fraction=late / len(ids),
        late_deliveries=sum(v > STUDY["steady_tick_ms"] for v in series["scheduled_to_delivery_ms"]),
        max_backlog=max(series["backlog"]),
        peak_allocated=max(series["peak_allocated"]),
        peak_reserved=max(series["peak_reserved"]),
        **{k: live_replay.describe(xs) for k, xs in series.items() if k.endswith("_ms")},
    )


def compare(left, right, plan):
    return paired(left, right, repeats=plan["passes"], seed=STUDY["seed"], draws=STUDY["draws"])


def speaker_gate(candidate, stock, timing):
    return (
        candidate["reference_coverage"] >= STUDY["minimum_alignment_coverage"]
        and candidate["word_errors"] <= stock["word_errors"]
        and candidate["deletions"] <= stock["deletions"]
        and timing["late_fraction"] < 0.001
    )


def delay_gate(change, eligible, timing):
    return (
        eligible
        and change["paired_95"]["wer_delta"][1] <= 0.005
        and change["candidate"]["deletions"] <= change["baseline"]["deletions"]
        and change["p95_saving_ms"] >= STUDY["minimum_useful_word_ms"]
        and not timing["late_ticks"]
    )


def collect(folder, delay, plan, lock, plan_hash, clips, base, primary):
    """Stream the closed logs; keep scores and timing vectors, not the PCM or packet traces."""
    setup, cost = load(folder / "setup.json"), load(folder / "cost.json")
    require(
        0 < setup["resident_init_ms"] < cost["block_wall_ms"]
        and setup["debug_tape_ms"] >= 0
        and set(setup["warmup"]) == set(plan["arms"]),
        "bad resident or warmup accounting",
    )
    target = lock["debug"] if delay == PRIMARY else setup["warmup"][STOCK]["debug"]
    require(
        all(w["debug"] == target and w["ms"] > 0 for w in setup["warmup"].values()), "warmup changed"
    )
    series = {a: defaultdict(list) for a in plan["arms"]}
    scores = {a: defaultdict(list) for a in plan["arms"]}
    outputs, receipts = {}, {}
    last = 0
    for job in plan["jobs"]:
        path = folder / f"{job['sequence']:04d}.json.gz"
        raw = path.read_bytes()
        receipts[path.name] = hashlib.sha256(raw).hexdigest()
        r = json.loads(gzip.decompress(raw))
        a, speaker, clip = job["arm"], job["speaker"], clips[job["clip_id"]]
        validate_identity(r, metadata(job, clip, delay, plan_hash, lock), lock)
        require(r["start_ns"] >= last, "overlapping or reordered sessions")
        last = r["end_ns"]
        s = rescore(r, reference(base, clip))
        require(r["score"] == s, "changed word score")
        scores[a][speaker].append(s)
        outputs.setdefault((a, speaker), (r["ids"], r["final_text"], r["stop_reason"]))
        require(outputs[a, speaker] == (r["ids"], r["final_text"], r["stop_reason"]), "unstable repeats")
        observe(series[a], r)
    require(set(receipts) == {p.name for p in folder.glob("*.json.gz")}, "extra logs")
    table, same_delay, changes = {}, {}, {}
    for a in plan["arms"]:
        results = timing(series[a])
        results["stock_mismatches"] = {
            key: [sp for sp in scores[a] if outputs[a, sp][i] != outputs[STOCK, sp][i]]
            for i, key in enumerate(("ids", "final_text", "stop_reason"))
        }
        if plan["mode"] == SMOKE:
            single = next(iter(scores[a].values()))[0]
            results["words"] = {k: v for k, v in single.items() if k not in ("pairs", "edits")}
        elif a != STOCK:
            effect = compare(scores[STOCK], scores[a], plan)
            same_delay[a] = effect
            table[STOCK]["words"], results["words"] = effect["baseline"], effect["candidate"]
        table[a] = results
    for a, result in table.items():
        result["speaker_gate"] = (
            speaker_gate(result["words"], table[STOCK]["words"], result)
            if plan["mode"] == FULL
            else None
        )
        if primary is not None and plan["mode"] != SMOKE:
            change = compare(primary[a], scores[a], plan)
            change["delay_gate"] = (
                delay_gate(change, result["speaker_gate"], result) if plan["mode"] == FULL else None
            )
            changes[a] = change
    return (
        dict(
            mode=plan["mode"],
            role=lock["identity"]["role"],
            delay_ms=delay,
            plan_sha256=plan_hash,
            passes=plan["passes"],
            speakers=plan["speakers"],
            setup=setup,
            cost=cost,
            records_sha256=receipts,
            arms=table,
            vs_stock=same_delay,
            vs_480=changes,
        ),
        scores,
    )


def study(opts, lock, start):
    check = opts.command == "check"
    out = opts.out
    if check:
        require(not (out / "failure.json").exists(), "failed attempt, not a complete study")
        saved = load(out / "plan.json")
        mode, sweep = saved["mode"], saved["sweep"]
    else:
        mode = SMOKE if opts.command == "smoke" else QUICK if opts.quick else FULL
        sweep = opts.sweep
        gpu_gate(opts, lock)

    def publish(path, data):
        if check:
            require(load(path) == data, f"changed report: {path}")
        else:
            write(path, data)

    with TemporaryDirectory() as tmp:
        begin = time.monotonic_ns()
        base, rows = inputs(opts.corpus, mode, Path(tmp))
        prep_ms = elapsed(begin)
        clips = {c["id"]: c for c in rows}
        plan = make_plan(lock, digest(opts.lock), rows, mode, sweep)
        publish(out / "plan.json", plan)
        plan_hash = digest(out / "plan.json")
        if not check:
            write(
                out / "startup.json",
                dict(
                    date_utc=time.strftime("%Y-%m-%d", time.gmtime()),
                    preflight_ms=(begin - start) / 1e6,
                    corpus_verification_and_staging_ms=prep_ms,
                ),
            )
        result = dict(
            mode=mode,
            role=lock["identity"]["role"],
            device=lock["identity"]["device"],
            plan_sha256=plan_hash,
            startup=load(out / "startup.json"),
            by_delay={},
            scope="Local speaker replay only. No external comparison, long session or release conclusion.",
        )
        primary = None
        for delay in plan["delays"]:
            folder = out / str(delay)
            if not check:
                execute(folder, delay, plan, lock, plan_hash, clips, base)
            report, scores = collect(folder, delay, plan, lock, plan_hash, clips, base, primary)
            publish(folder / "report.json", report)
            result["by_delay"][str(delay)] = report
            print(
                mode,
                result["role"],
                delay,
                {
                    a: (r["words"]["latency_ms"], r["words"]["wer"], r["speaker_gate"])
                    for a, r in report["arms"].items()
                },
                flush=True,
            )
            if delay == PRIMARY:
                primary = scores
                if sweep and mode == FULL:
                    require(
                        all(r["speaker_gate"] for r in report["arms"].values()),
                        "480 ms speaker gate failed; stopped before shorter delays",
                    )
        publish(out / "summary.json", result)
    return result


def main(argv=None):
    start = time.monotonic_ns()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd, description in (
        ("lock", "freeze the measured development choice without opening speech"),
        ("smoke", "pace only the 16 s development slice"),
        ("run", "pace all 27 evaluation speakers"),
        ("check", "CPU-only reconstruction, never writes the result directory"),
    ):
        p = sub.add_parser(cmd, help=description)
        p.add_argument("--doctor", type=Path, required=True)
        p.add_argument("--calibration", type=Path, required=True, help="completed live_matrix directory")
        p.add_argument("--proof", type=Path, default=ROOT / ".runs/qualification")
        p.add_argument("--audio-proof", type=Path, default=ROOT / ".runs/audio-proof")
        p.add_argument("--exact-proof", type=Path, default=ROOT / ".runs/exact")
        p.add_argument("--fused-proof", type=Path, default=ROOT / ".runs/fused")
        p.add_argument("--out", type=Path, required=True)
        if cmd == "lock":
            p.add_argument("--also", nargs="+", default=[], help="additional calibrated schedules")
        else:
            p.add_argument("--lock", type=Path, required=True)
            p.add_argument("--corpus", type=Path, required=True, help="prepared live_corpus directory")
        if cmd in ("smoke", "run"):
            p.add_argument("--sweep", action="store_true", help="480 first, then 400, 320 and 240 ms")
        if cmd == "run":
            p.add_argument(
                "--quick", action="store_true", help="one pass on all speakers, diagnostic only"
            )
    opts = parser.parse_args(argv)
    if opts.command != "check" and (opts.out.exists() or opts.out.is_symlink()):
        raise FileExistsError(opts.out)
    if opts.command == "lock":
        lock = freeze(opts, opts.also)
        opts.out.parent.mkdir(exist_ok=True, parents=True)
        write(opts.out, lock)
        print(opts.out, digest(opts.out), lock["arms"])
        return
    lock = load(opts.lock)
    require(lock == freeze(opts, lock["arms"][2:]), "changed lock, receipts or code")
    if opts.command == "check":
        study(opts, lock, start)
        print("verified", opts.out)
        return
    opts.out.mkdir(exist_ok=False, parents=True)
    try:
        study(opts, lock, start)
    except BaseException as exc:
        write(
            opts.out / "failure.json",
            dict(
                status="INCOMPLETE",
                elapsed_ms=elapsed(start),
                attempted_records=sum(1 for _ in opts.out.glob("*/*.json.gz")),
                failure=f"{type(exc).__name__}: {exc}",
            ),
        )
        raise


if __name__ == "__main__":
    main()
