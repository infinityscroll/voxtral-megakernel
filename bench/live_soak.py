"""One fresh process per balanced, wall-paced AMI arm. No cyclic or accelerated input."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time

from vox.assets import digest, load
from . import live_speakers as speakers
from .live_replay import Client, tape
from .evidence import require


def order(lock):
    arms = [speakers.STOCK, lock["selection"]["selected"]]
    require(len(set(arms)) == 2 and arms == lock["arms"][:2], "need frozen primary schedules")
    random.Random(lock["seed"]).shuffle(arms)
    return arms + arms[::-1]


def closeout(r, clip, ref, *, short):
    require(
        r["pcm_f32le_sha256"] == clip["pcm_f32le_sha256"] and r["samples"] == clip["samples"],
        "source or duration changed",
    )
    result = speakers.rescore(r, ref)
    observed = defaultdict(list)
    speakers.observe(observed, dict(r, score=result))
    timing = speakers.timing(observed)
    last = r["ticks"][-1]["position"]
    require(
        short or (last >= 8192 and r["samples"] == 900 * 16000), "not a 15-minute clock through wrap"
    )
    memory = r["memory"]
    require(
        memory
        and memory[0]["tick"] == 0
        and [m["tick"] for m in memory] == list(range(0, len(r["ticks"]), 750)),
        "missing drift samples",
    )
    require(all(0 < m["allocated"] <= m["reserved"] < 30 * 2**30 for m in memory), "bad memory data")
    return dict(
        timing=timing,
        words={k: v for k, v in result.items() if k not in ("pairs", "edits", "omissions")},
        decisions=len(r["ids"]),
        last_position=last,
        stop_reason=r["stop_reason"],
        finalization_ms=r["summary"]["finalization_ms"],
        allocated_drift_bytes=memory[-1]["allocated"] - memory[0]["allocated"],
        reserved_drift_bytes=memory[-1]["reserved"] - memory[0]["reserved"],
        elapsed_input_to_final_ms=(r["final_ns"] - r["origin_ns"]) / 1e6,
    )


class Watch(Client):
    def tick(self, row):
        super().tick(row)
        if self.data["clock"] == "paced" and row["index"] % 750 == 0:
            import torch

            # Host allocator statistics: no synchronizing copy or nvidia-smi in the tick.
            self.data["memory"].append(
                dict(
                    tick=row["index"],
                    at_ns=time.monotonic_ns(),
                    allocated=torch.cuda.memory_allocated(),
                    reserved=torch.cuda.memory_reserved(),
                )
            )


def run(opts, base, clip, ref, lock):
    import torch
    from vox.online import LiveTranscriber
    from .compare import telemetry

    speakers.gpu_gate(opts, lock)
    sequence = order(lock)
    name = sequence[opts.slot]
    audio, decoder, frontend = speakers.arm(name)
    out = opts.out
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic_ns()
    r = dict(
        status="INCOMPLETE",
        arm=name,
        slot=opts.slot,
        order=sequence,
        scope="development slice" if opts.short else "one AMI channel, proxy times, no population CI",
        mode=decoder,
        encoder=audio,
        frontend=frontend,
        profile="none",
        lock_sha256=digest(opts.lock),
        driver_sha256=digest(Path(__file__)),
        reference_sha256=clip["reference_sha256"],
        clip_id=clip["id"],
        identity=lock["identity"],
        start_ns=start,
    )
    c = None
    try:
        engine = LiveTranscriber(decoder=decoder, audio=audio, frontend=frontend)
        c = Watch(engine, "burst")
        warm = c.burst(tape(speakers.STUDY["warmup_burst_ticks"], engine.layout))
        require(
            warm["ids"] == lock["debug"]["ids"] and warm["final_text"] == lock["debug"]["final_text"],
            "warmup differs from calibration",
        )
        r["setup_ms"] = warm["session_setup_ms"]
        c.reuse("paced")
        c.data["memory"] = []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        r.update(session_ready_ns=time.monotonic_ns(), telemetry=telemetry())
        c.paced(base / clip["file"], packet_size=lock["packet_samples"])
        torch.cuda.synchronize()
        r.update(c.data)
        native = c.session.backend.native
        cursor = int(native.ctrl[1].item()) if native is not None else None
        require(native is None or cursor == native.position, "cursor mismatch")
        r.update(
            status="COMPLETE",
            end_ns=time.monotonic_ns(),
            telemetry_end=telemetry(),
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            plan=c.session.backend.plan,
            cursor=cursor,
            decoder_graphs=sorted(native.graphs) if native else [],
        )
        speakers.validate_identity(r, dict(arm=name), lock)
        r["report"] = closeout(r, clip, ref, short=opts.short)
    except BaseException as exc:
        if c is not None:
            r.update(c.data)
        r.update(status="INCOMPLETE", failure=repr(exc))
        raise
    finally:
        try:
            speakers.write(out / "attempt.json.gz", r)
        finally:
            if c is not None:
                c.close()
    speakers.write(
        out / "report.json",
        dict(**r["report"], arm=name, slot=opts.slot, raw_sha256=digest(out / "attempt.json.gz")),
    )
    print(
        name,
        opts.slot,
        r["report"]["words"]["latency_ms"],
        r["report"]["words"]["wer"],
        r["report"]["timing"]["late_ticks"],
        "late",
        flush=True,
    )


def audit(opts, clip, ref, lock):
    receipts = []
    for i, name in enumerate(order(lock)):
        folder = opts.out / str(i)
        path = folder / "attempt.json.gz"
        r = json.loads(gzip.decompress(path.read_bytes()))
        require(
            r["slot"] == i
            and r["lock_sha256"] == digest(opts.lock)
            and r["identity"] == lock["identity"]
            and r["reference_sha256"] == clip["reference_sha256"]
            and r["driver_sha256"] == digest(Path(__file__))
            and (not receipts or receipts[-1]["end_ns"] <= r["start_ns"]),
            "mixed or overlapping visits",
        )
        enc, mode, front = speakers.arm(name)
        speakers.validate_identity(r, dict(arm=name, encoder=enc, mode=mode, frontend=front), lock)
        report = closeout(r, clip, ref, short=opts.short)
        require(
            load(folder / "report.json") == dict(**report, arm=name, slot=i, raw_sha256=digest(path)),
            "changed report",
        )
        receipts.append(r)
    for snap in receipts:
        stock = receipts[order(lock).index(speakers.STOCK)]
        peer = next(r for r in receipts if r["arm"] == snap["arm"])
        require(
            snap["ids"] == peer["ids"] and snap["final_text"] == peer["final_text"], "unstable repeat"
        )
        report = snap["report"]
        print(
            json.dumps(
                dict(
                    arm=snap["arm"],
                    slot=snap["slot"],
                    same_ids_as_stock=snap["ids"] == stock["ids"],
                    same_text_as_stock=snap["final_text"] == stock["final_text"],
                    meets_gate=speakers.speaker_gate(
                        report["words"], stock["report"]["words"], report["timing"]
                    ),
                    **report
                )
            )
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("lock", "calibration", "proof", "audio-proof", "doctor", "corpus", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    for key in ("exact-proof", "fused-proof"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--short", action="store_true", help="development slice only; no wrap claim")
    task = p.add_mutually_exclusive_group(required=True)
    task.add_argument("--slot", type=int, choices=range(4))
    task.add_argument("--audit", action="store_true")
    opts = p.parse_args()
    lock = load(opts.lock)
    require(lock == speakers.freeze(opts, lock["arms"][2:]), "lock drift")
    with TemporaryDirectory() as temp:
        if opts.short:
            base, (clip,) = speakers.inputs(opts.corpus, speakers.SMOKE, Path(temp))
        else:
            base = opts.corpus
            (clip,) = speakers.live_corpus.corpus(base, group="meeting")
            require(clip["id"] == "ami-EN2002d-C", "not the held-out channel")
        ref = speakers.reference(base, clip)
        if opts.audit:
            audit(opts, clip, ref, lock)
        else:
            run(opts, base, clip, ref, lock)


if __name__ == "__main__":
    main()
