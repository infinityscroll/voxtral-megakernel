"""Reconstruct the four original 900 s PRO visits offline, not a new GPU run."""

from contextlib import redirect_stdout
import gzip
import io
import json
from types import SimpleNamespace

from vox.assets import ROOT, digest, load
from . import live_soak, live_speakers as sp, word_clock
from .evidence import require

CHOSEN = ROOT / "results/live/board-b/chosen"
LOCK = "8e7d53dcc295445e05abea17123f0fe73d0d285d3290806fe126926140920a9f"


def audit():
    root = CHOSEN / "soak"
    args = SimpleNamespace(
        lock=CHOSEN / "lock.json",
        out=root,
        short=False,
        proof=CHOSEN / "qualification",
        doctor=CHOSEN / "qualification/doctor.json",
        calibration=CHOSEN / "resident",
        audio_proof=CHOSEN / "graph",
        exact_proof=CHOSEN / "exact",
        fused_proof=CHOSEN / "fused",
    )
    lock = load(args.lock)
    require(digest(args.lock) == LOCK and lock == sp.freeze(args, []), "wrong source or lock")
    (clip,) = (c for c in sp.live_corpus.frozen()["clips"] if c["group"] == "meeting")
    reference = root / "reference.json"
    require(digest(reference) == clip["reference_sha256"], "wrong AMI reference")
    ref = load(reference)
    stream = io.StringIO()
    with redirect_stdout(stream):
        live_soak.audit(args, clip, ref, lock)
    require(stream.getvalue() == (root / "audit.jsonl").read_text(), "different four-visit receipt")
    results = [json.loads(s) for s in stream.getvalue().splitlines()]
    for visit in results:
        folder = root / str(visit["slot"])
        path = folder / "attempt.json.gz"
        record = json.loads(gzip.decompress(path.read_bytes()))
        require(
            record["report"] == live_soak.closeout(record, clip, ref, short=False),
            "embedded report drift",
        )
        require(
            load(folder / "word-clock.json")
            == dict(run_sha256=digest(path), **word_clock.decompose(record, ref)),
            "changed word-clock diagnostic",
        )
        t, w = visit["timing"], visit["words"]
        require(visit["same_ids_as_stock"] and visit["same_text_as_stock"], "different text or IDs")
        require(
            visit["last_position"] == 11297
            and len(record["packets"]) == 45000
            and t["scheduled_to_id_ms"]["n"] == 11242
            and not t["late_ticks"]
            and not t["late_deliveries"],
            "wrong cursor, packet count or missed deadline",
        )
        require(
            (w["word_errors"], w["reference_words"], w["timed_matches"]) == (357, 1354, 1016)
            and not visit["meets_gate"],
            "meeting coverage failure must remain visible",
        )
    return results


if __name__ == "__main__":
    for entry in audit():
        print(
            entry["slot"],
            entry["arm"],
            "verified, not eligible; p95 word ms:",
            entry["words"]["latency_ms"]["p95"],
        )
