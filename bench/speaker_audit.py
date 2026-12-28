"""Recheck the three closed PRO blocks and reproduce the 240 ms failure without dropping a speaker.

This can reconstruct the reported observations. It cannot prove a specific PCM file
was opened. Use the separate bench.live_corpus check to verify the original WAV bytes.
"""

import argparse
import gzip
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

from vox.assets import ROOT, digest, load
from . import live_speakers as sp
from .evidence import require
from .meeting_audit import LOCK

CHOSEN = ROOT / "results/live/board-b/chosen"


FAILURE = "incomplete, unpaced or untimed session"


def diagnose(folder, plan, clips, ref, expected_hash):
    """One transcript per speaker per arm. No percentile or resampling on missing units."""
    signatures = {}
    table = {name: Counter() for name in plan["arms"]}
    zero = defaultdict(dict)
    total = Counter()
    for job in plan["jobs"]:
        f = folder / f"{job['sequence']:04d}.json.gz"
        r = json.loads(gzip.decompress(f.read_bytes()))
        name, cid = job["arm"], job["clip_id"]
        require(
            r["plan_sha256"] == expected_hash
            and r["delay_ms"] == 240
            and all(r[k] == v for k, v in job.items()),
            "wrong job or block",
        )
        score = sp.rescore(r, sp.reference(ref, clips[cid]))
        require(
            score == r["score"] and r["stop_reason"] == "audio-cap", "wrong diagnostic score or stop"
        )
        signature = r["ids"], r["final_text"], r["stop_reason"], score["edits"]
        require(signatures.setdefault(cid, signature) == signature, "different outputs at 240 ms")
        t = table[name]
        t.update(
            sessions=1,
            steady_ticks=r["summary"]["ticks"],
            late_ids=r["summary"]["late_ticks"],
            unmatched_sessions=int(not score["pairs"]),
            unconsumed_samples=r["unconsumed"],
        )
        total[cid, name] += 1
        if not score["pairs"]:
            entry = dict(
                reference=score["reference_words"],
                hypothesis=score["hypothesis_words"],
                matches=score["matches"],
                decisions=len(r["ids"]),
                padding_ids=r["ids"].count(32),
            )
            require(zero[name].setdefault(cid, entry) == entry, "changed no-match case")
        if job["rep"] == 0:
            t.update(
                {
                    k: score[k]
                    for k in (
                        "reference_words",
                        "word_errors",
                        "insertions",
                        "deletions",
                        "substitutions",
                        "matches",
                        "timed_matches",
                        "missing_endpoints",
                    )
                }
            )
    require(len(total) == 54 and set(total.values()) == {4}, "incomplete paired roster")
    arms = {}
    for name, counts in table.items():
        require(
            counts["reference_words"] == 1004
            and counts["word_errors"] == 190
            and counts["unmatched_sessions"] == 8
            and set(zero[name]) == {"clip_001", "clip_019"},
            "the failed sessions must remain visible",
        )
        arms[name] = dict(
            counts, wer=counts["word_errors"] / counts["reference_words"], zero_matches=zero[name]
        )
    return dict(
        delay_ms=240,
        status="UNSCORED",
        cause=FAILURE,
        arms=arms,
        same_ids_text_stops=True,
        scope="Failure analysis only. All reference words count. No paired word-time estimate or admission.",
    )


def audit(root=CHOSEN):
    args = SimpleNamespace(
        proof=root / "qualification",
        doctor=root / "qualification/doctor.json",
        audio_proof=root / "graph",
        exact_proof=root / "exact",
        fused_proof=root / "fused",
        calibration=root / "resident",
    )
    lock = load(root / "lock.json")
    require(
        digest(root / "lock.json") == LOCK and lock == sp.freeze(args, []), "changed lock or source"
    )
    folder = root / "speakers"
    failure = load(folder / "failure.json")
    require(
        not (folder / "summary.json").exists()
        and not (folder / "240/report.json").exists()
        and failure["status"] == "INCOMPLETE"
        and failure["attempted_records"] == 864
        and failure["failure"] == "ValueError: " + FAILURE,
        "the failed sweep must not be relabeled",
    )
    clips = {c["id"]: c for c in sp.live_corpus.frozen()["clips"] if c["group"] == "accented"}
    plan = sp.make_plan(lock, LOCK, list(clips.values()), sp.FULL, True)
    require(
        load(folder / "plan.json") == plan and len(clips) == 27 and len(plan["jobs"]) == 216,
        "wrong protocol, cohort or randomly balanced schedule",
    )
    h = digest(folder / "plan.json")
    require(
        len(list(folder.rglob("*.json.gz"))) == 864 and plan["delays"] == [480, 400, 320, 240],
        "wrong raw record count or schedule",
    )
    result = dict(
        status="INCOMPLETE",
        original_failure=failure,
        plan_sha256=h,
        device=lock["identity"]["device"],
        closed_blocks={},
    )
    primary = None
    for ms in (480, 400, 320):
        d = folder / str(ms)
        calculated, scores = sp.collect(d, ms, plan, lock, h, clips, root / "references", primary)
        require(calculated == load(d / "report.json"), "closed report drift")
        result["closed_blocks"][str(ms)] = calculated
        if ms == 480:
            require(all(v["speaker_gate"] for v in calculated["arms"].values()), "primary gate failed")
            primary = scores
    try:
        sp.collect(folder / "240", 240, plan, lock, h, clips, root / "references", primary)
    except ValueError as e:
        require(str(e) == FAILURE, "different failure: " + str(e))
    else:
        raise ValueError("the original 240 ms failure was not reproduced")
    result["failed_block"] = diagnose(folder / "240", plan, clips, root / "references", h)
    return result


def table(summary):
    rows = []
    for ms, block in sorted(summary["closed_blocks"].items(), key=lambda pair: -int(pair[0])):
        for label, arm in block["arms"].items():
            x = arm["words"]
            change = block["vs_480"].get(label)
            rows.append(
                dict(
                    delay_ms=int(ms),
                    arm=label,
                    late=arm["late_ticks"],
                    errors=x["word_errors"],
                    words=x["reference_words"],
                    deletions=x["deletions"],
                    timed=x["timed_matches"],
                    word_p95_ms=x["latency_ms"]["p95"],
                    id_p99_ms=arm["scheduled_to_id_ms"]["p99"],
                    wer_change_95_pp=(
                        None if change is None else [100 * v for v in change["paired_95"]["wer_delta"]]
                    ),
                    admitted=None if change is None else change["delay_gate"],
                )
            )
    return dict(
        status=summary["status"],
        original_failure=summary["original_failure"],
        closed=rows,
        failed_block=summary["failed_block"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CHOSEN)
    print(json.dumps(table(audit(parser.parse_args().root)), indent=2, allow_nan=False))
