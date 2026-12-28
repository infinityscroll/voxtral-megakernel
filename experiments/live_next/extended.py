"""Optional 900 s *development* confirmation of the new phase, never the evaluation meeting."""

import argparse
from copy import copy
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

from bench import live_replay, live_speakers as sp, word_score
from bench.evidence import require
from vox.assets import digest, load
from . import trial

MODE = "aligned-separators"
SHA = "7bde72f5a416742cfa0ee372f676d119c1ca9813f914220401a8996e92193f6b"
DESIGN = Path(__file__).with_name("extended.json")


def admission(report):
    require(
        report["matched_ids_text_stops_edits"] is True and report["release"] is False,
        "need the matched development pilot",
    )
    require(set(report["timings"]) == set(trial.PLAN["cells"]), "missing pilot cell")
    for name, arm in report["timings"].items():
        require(
            arm["scheduled_to_id_ms"]["n"] == 4 * 192
            and not arm["dropped_samples"]
            and not arm["late_ids"]
            and not arm["late_deliveries"]
            and not arm["revisions"]
            and arm["words"]["reference_coverage"] >= 0.8,
            "unqualified pilot",
        )
        if name.startswith("aligned-"):
            require(arm["scheduled_to_id_ms"]["p99"] < 15, "aligned pilot did not clear p99")


def check_pilot(path, lock):
    report = trial.audit(path, lock)
    require(load(path / "report.json") == report, "changed pilot")
    admission(report)
    return digest(path / "report.json")


class Watch(trial.Client):
    def tick(self, row):
        super().tick(row)
        if self.data["clock"] == "paced" and row["index"] % 750 == 0:
            import torch

            self.data.setdefault("memory", []).append(
                dict(
                    tick=row["index"],
                    allocated=torch.cuda.memory_allocated(),
                    reserved=torch.cuda.memory_reserved(),
                )
            )


def calculate(row, lock, reference):
    trial.check(row, MODE, lock, None)
    require(
        row["samples"] == 14400000
        and row["pcm_f32le_sha256"] == SHA
        and row["clip_id"] == "ami-IN1001-A"
        and len(row["ticks"]) == 11260
        and len(row["packets"]) == 45001
        and row["ticks"][-1]["position"] == 11297
        and row["summary"]["ticks"] == 11242,
        "not the continuous development clock",
    )
    memory = row["memory"]
    require(
        [m["tick"] for m in memory] == list(range(0, len(row["ticks"]), 750))
        and all(0 < m["allocated"] <= m["reserved"] < 30 * 2**30 for m in memory),
        "missing memory or resource failure",
    )
    # These are the actual two timestamps on one causal chain. The first tap
    # precedes the separator consumer; it is not another inference or server.
    upstream = []
    for event in row["upstream"]:
        e = copy(event)
        e["received_ns"] = e.pop("observed_ns")
        upstream.append(e)
    scores = {}
    for name, events in [("marker_tap", upstream), ("separator_client", row["events"])]:
        q = word_score.score(reference, events, row["origin_ns"], row["final_text"], row["samples"])
        require(q["complete"] and not q["early_receipts"], "invalid or early receipt")
        scores[name] = q
    a, b = scores.values()
    require(
        a["edits"] == b["edits"]
        and a["matches"] == b["matches"]
        and a["wer"] == b["wer"]
        and [w["reference_index"] for w in a["pairs"]] == [w["reference_index"] for w in b["pairs"]],
        "changed recognition or alignment",
    )
    steady = [t for t in row["ticks"] if t["index"] and not t["draining"]]
    nominal = [(t["packet_due_ns"] - t["due_ns"]) / 1e6 for t in steady]
    require(all(x == 0 for x in nominal), "unaligned release")
    stats = {
        k: {key: x for key, x in v.items() if key not in ("pairs", "edits", "omissions")}
        for k, v in scores.items()
    }
    return dict(
        scope="One 900 s development session, upstream marker tap then downstream separator client. No population CI, no simultaneous normal-phase source, no release claim.",
        device=row["identity"]["device"],
        delay_ms=480,
        clock=MODE,
        timings=row["summary"],
        scores=stats,
        packets=len(row["packets"]),
        decisions=len(row["ticks"]),
        last_position=row["ticks"][-1]["position"],
        no_drops=row["dropped"] == 0,
        late_deliveries=sum(t["delivered_ns"] - t["due_ns"] > 80_000_000 for t in steady),
        p99_under_15=row["summary"]["scheduled_to_id_ms"]["p99"] < 15,
        peak_reserved=row["peak_reserved"],
        reserved_change=memory[-1]["reserved"] - memory[0]["reserved"],
        allocated_change=memory[-1]["allocated"] - memory[0]["allocated"],
        p95_difference_ms=a["latency_ms"]["p95"] - b["latency_ms"]["p95"],
        matched_word_clock_including_model_delay=True,
        release=False,
    )


def verify(out, pilot, lock_path):
    require(not (out / "failure.json").exists(), "incomplete run")
    require(
        load(out / "plan.json")
        == dict(
            study=trial.identity(lock_path),
            pilot=check_pilot(pilot, lock_path),
            driver=digest(__file__),
            design=digest(DESIGN),
        ),
        "wrong study or prior",
    )
    path = out / "attempt.json.gz"
    record = json.loads(gzip.decompress(path.read_bytes()))
    reference = out / "reference.json"
    (source,) = (c for c in sp.live_corpus.frozen()["clips"] if c["group"] == "development")
    require(
        source["reference_sha256"] == digest(reference) == record["reference_sha256"], "wrong reference"
    )
    return dict(raw_sha256=digest(path), **calculate(record, load(lock_path), load(reference)))


def run(opts):
    from vox.online import LiveTranscriber

    data = trial.identity(opts.lock)
    prior = check_pilot(opts.pilot, opts.lock)
    plan = load(DESIGN)
    require(
        plan["input_sha256"] == SHA and plan["cell"] == MODE and plan["pilot_protocol"] == trial.PIN,
        "changed design",
    )
    study = opts.lock.parent
    gate = SimpleNamespace(
        proof=study / "qualification",
        doctor=study / "qualification/doctor.json",
        audio_proof=study / "graph",
        exact_proof=study / "exact",
        fused_proof=study / "fused",
        calibration=study / "resident",
    )
    lock = load(opts.lock)
    require(lock == sp.freeze(gate, []), "stale qualifications")
    sp.gpu_gate(gate, lock)
    sp.write(
        opts.out / "plan.json",
        dict(study=data, pilot=prior, driver=digest(__file__), design=digest(DESIGN)),
    )
    (clip,) = sp.live_corpus.corpus(opts.corpus, group="development")
    require(
        clip["pcm_f32le_sha256"] == SHA and clip["id"] == "ami-IN1001-A",
        "expected development recording",
    )
    ref = opts.corpus / clip["reference"]
    with (opts.out / "reference.json").open("xb") as f:
        f.write(ref.read_bytes())
    c = Watch(LiveTranscriber(audio="fused", decoder="full", frontend="cached"))
    try:
        warm = c.burst(live_replay.tape(200, c.engine.layout))
        require(
            warm["ids"] == lock["debug"]["ids"] and warm["final_text"] == lock["debug"]["final_text"],
            "different warmup",
        )
        c.timed(opts.corpus / clip["file"], MODE, lock, clip)
    finally:
        sp.write(opts.out / "attempt.json.gz", c.data)
        c.close()
    result = verify(opts.out, opts.pilot, opts.lock)
    sp.write(opts.out / "report.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "pilot", "lock", "corpus"):
        parser.add_argument("--" + name, required=name != "corpus", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--admit-only", action="store_true")
    args = parser.parse_args()
    if args.admit_only:
        print(check_pilot(args.pilot, args.lock))
    elif args.check:
        result = verify(args.out, args.pilot, args.lock)
        require(result == load(args.out / "report.json"), "different result")
        print("Verified", result["raw_sha256"])
    else:
        require(args.corpus is not None, "provide the development group")
        args.out.mkdir(parents=True, exist_ok=False)
        try:
            run(args)
        except BaseException as e:
            sp.write(args.out / "failure.json", dict(status="INCOMPLETE", error=repr(e)))
            raise
