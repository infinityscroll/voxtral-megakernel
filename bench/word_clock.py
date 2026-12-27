"""Explain late *matched* words without changing the original timing or alignment.

Time to the required audio cursor can include model delay, language decisions,
nonprinting IDs, word boundaries and alignment error. It isn't a GPU stall.
Time after that cursor includes packetization, queuing, inference and callback.
Equal-cost alignments below are an ambiguity check, never a replacement score.
"""

import argparse
import gzip
import json
from pathlib import Path

from vox.assets import digest, load
from . import word_score
from .evidence import require
from .live_speakers import NS_PER_SAMPLE, rescore
from .live_replay import describe


def alternatives(ref, hyp):
    """For each reference word, return every optimal partner, or None if unmatched.

    Same objectives as word_score._align: minimize edits, then maximize matches.
    Keep all tied outgoing edges in the suffix table, then walk only edges
    reachable from (0,0). No timestamps enter either pass.
    """
    n, m = len(ref), len(hyp)
    cost = min(n, m) + 1
    below = [(m - j) * cost for j in range(m + 1)]
    edges = [bytearray(m) for _ in ref]
    for i in reversed(range(n)):
        row = [0] * m + [(n - i) * cost]
        for j in reversed(range(m)):
            diag = below[j + 1] + (-1 if ref[i] == hyp[j] else cost)
            delete, insert = below[j] + cost, row[j + 1] + cost
            best = row[j] = min(diag, delete, insert)
            edges[i][j] = (diag == best) | ((delete == best) << 1) | ((insert == best) << 2)
        below = row

    partners = [set() for _ in ref]
    reachable = bytearray(m + 1)
    reachable[0] = 1
    for i, row in enumerate(edges):
        after = bytearray(m + 1)
        for j, ways in enumerate(row):
            if not reachable[j]:
                continue
            if ways & 1:
                partners[i].add(j if ref[i] == hyp[j] else None)
                after[j + 1] = 1
            if ways & 2:
                partners[i].add(None)
                after[j] = 1
            if ways & 4:
                reachable[j + 1] = 1
        if reachable[m]:
            partners[i].add(None)
            after[m] = 1
        reachable = after
    return partners


def split(event, origin, end):
    t = event["received_ns"] - origin
    ready = event["audio_samples"] * NS_PER_SAMPLE
    annotated = end * NS_PER_SAMPLE
    require(event["kind"] == "commit" and t >= ready, "early or noncommit event")
    return dict(
        before_required_pcm_ms=(ready - annotated) / 1e6,
        after_required_pcm_ms=(t - ready) / 1e6,
        latency_ms=(t - annotated) / 1e6,
    )


def preview_holds(r):
    """Last identical visible suffix to commit. Do not credit it as an earlier word.

    A commit may include additional bytes, e.g. before the last space in a BPE
    piece. Such cases are deliberately excluded from this diagnostic only.
    """
    from vox.live import STREAM_PAD, WORD

    held = {}
    partial = None
    for i, event in enumerate(r["events"]):
        if event["kind"] == "partial":
            partial = event
        elif event["kind"] == "commit":
            if partial and partial["text"] == event["text"]:
                first, last = partial["index"], event["index"]
                gap = r["ids"][first + 1 : last]
                held[i] = dict(
                    last_identical_partial_index=first,
                    preview_to_commit_ms=(event["received_ns"] - partial["received_ns"]) / 1e6,
                    intervening_pad_ids=gap.count(STREAM_PAD),
                    only_pad_between=bool(gap) and all(t == STREAM_PAD for t in gap),
                    ended_by_word_marker=r["ids"][last] == WORD,
                )
            partial = None
    return held


def decompose(r, reference):
    result = rescore(r, reference)
    if "score" in r:
        require(result == r["score"], "word alignment differs from the original")
    ref = word_score._reference(reference, r["samples"])[0]
    hyp = word_score.normalize(r["final_text"]).split()
    options = alternatives(ref, hyp)
    held = preview_holds(r)
    rows = []
    for pair in result["pairs"]:
        i = pair["reference_index"]
        require(pair["hypothesis_index"] in options[i], "pair not in optimal alignment")
        e = r["events"][pair["event_index"]]
        t = r["ticks"][pair["decision_index"]]
        required = min(r["samples"], t["required"])
        require(t["samples"] == e["audio_samples"] == required, "different cursor")
        d = split(e, r["origin_ns"], pair["end_sample"])
        require(d["latency_ms"] == pair["latency_ms"], "timestamp decomposition failed")
        ready = r["origin_ns"] + required * NS_PER_SAMPLE
        rows.append(
            dict(
                **d,
                word_index=i,
                decision_index=t["index"],
                ambiguous=len(options[i]) > 1,
                wait_to_begin_ms=(t["begin_ns"] - ready) / 1e6,
                begin_to_id_ms=(t["id_ns"] - t["begin_ns"]) / 1e6,
                id_to_commit_ms=(e["received_ns"] - t["id_ns"]) / 1e6,
                drain=t["draining"],
                preview=held.get(pair["event_index"]),
            )
        )
    require(rows, "no matched word-end measurements")
    worst = sorted(rows, key=lambda row: row["latency_ms"], reverse=True)
    slow = [x for x in rows if x["latency_ms"] > 1200]
    return dict(
        device=r.get("device", r.get("identity", {}).get("device")),
        delay_ms=r["delay_ms"],
        reference_coverage=result["reference_coverage"],
        missing_words=result["missing_words"],
        aligned_words=len(rows),
        ambiguous_matches=sum(x["ambiguous"] for x in rows),
        negative=sum(x["latency_ms"] < 0 for x in rows),
        over_1200_ms=len(slow),
        over_1200_before_required_pcm=sum(x["before_required_pcm_ms"] > 1200 for x in slow),
        over_1200_in_drain=sum(x["drain"] for x in slow),
        over_1200_matching_preview_with_only_pad=sum(
            bool(x["preview"]) and x["preview"]["only_pad_between"] for x in slow
        ),
        over_1200_with_over_1000_wait_for_marker=sum(
            bool(x["preview"])
            and x["preview"]["only_pad_between"]
            and x["preview"]["ended_by_word_marker"]
            and x["preview"]["preview_to_commit_ms"] > 1000
            for x in slow
        ),
        over_1200_ambiguous=sum(x["ambiguous"] for x in slow),
        after_required_ms_for_slow=describe([x["after_required_pcm_ms"] for x in slow]),
        all_matched={
            key: describe([x[key] for x in rows])
            for key in (
                "latency_ms",
                "before_required_pcm_ms",
                "after_required_pcm_ms",
                "wait_to_begin_ms",
                "begin_to_id_ms",
                "id_to_commit_ms",
            )
        },
        ten_slowest=worst[:10],
        scope=__doc__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    f = args.run
    data = json.loads(gzip.decompress(f.read_bytes())) if f.suffix == ".gz" else load(f)
    require(data["reference_sha256"] == digest(args.reference), "wrong transcript alignment")
    record = dict(run_sha256=digest(f), **decompose(data, load(args.reference)))
    print(json.dumps(record, indent=2, allow_nan=False))
