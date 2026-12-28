"""Reproduce a standalone network result and the separate combined-gate refusal.

Never relabel a failed local sweep. No stock admission and no repair path. The
unmodified wire audit checks every request before consulting the local study.
"""

import argparse
from collections import defaultdict
import json
from statistics import median
from types import SimpleNamespace

from . import speaker_audit, wire_audit as a, wire_pair as pair, word_score
from .delivery_intervals import summarize
from .evidence import require


def failed_provenance(opts):
    # Require a real failure, not a missing directory or a synthesized summary.
    failed = a.read(opts.stock / "failure.json")
    require(
        failed["status"] == "INCOMPLETE"
        and failed["attempted_records"] == 864
        and failed["failure"] == "ValueError: " + speaker_audit.FAILURE
        and not (opts.stock / "summary.json").exists(),
        "different stock outcome",
    )
    try:
        a.audit(opts)
    except ValueError as exc:
        if str(exc) != "stock provenance":
            raise
        return str(exc)
    raise ValueError("the combined gate must not admit this incomplete local sweep")


def paired_words(units):
    # The original wire_pair.report uses a literal draw count. It is described
    # in the manifest's metric text, not stored in a separate 'draws' field.
    require("10000 speaker resamples" in pair.PLAN["metric"], "wrong paired estimator")
    return word_score.paired(
        units[a.VLLM], units[a.NATIVE], repeats=pair.PLAN["passes"], seed=pair.PLAN["seed"], draws=10_000
    )


def client_clocks(records):
    """Client-side observations only. A successful write is not a server ACK."""
    packets = [p for r in records for p in r["packets"]]
    require(
        packets
        and all(
            r["complete"] and r["sent_samples"] == r["samples"] and not r["dropped_samples"]
            for r in records
        ),
        "missing client input",
    )

    def stats(key, earlier):
        return a.wire.describe([(p[key] - p[earlier]) / 1e6 for p in packets])

    def first(key):
        times = [r["score"][key] for r in records if r["score"][key] is not None]
        return a.wire.describe(times) if times else None

    return dict(
        sessions=len(records),
        packets=len(packets),
        sent_samples=sum(r["sent_samples"] for r in records),
        dropped_samples=sum(r["dropped_samples"] for r in records),
        committed_before_eof=sum(r["summary"]["commits_before_scheduled_eof"] > 0 for r in records),
        revisions=sum(r["score"]["revisions"] for r in records),
        first_partial_ms=first("first_partial_ms"),
        first_word_ms=first("first_committed_word_ms"),
        source_jitter_ms=stats("ready_ns", "due_ns"),
        queue_ms=stats("dequeued_ns", "ready_ns"),
        due_to_sent_ms=stats("sent_ns", "due_ns"),
        sends_over_20ms=sum(p["sent_ns"] - p["due_ns"] > 20_000_000 for p in packets),
        decisions_including_drain=sum(len(r["deltas"]) for r in records),
        server_consumption_verified=False,
    )


def cross_server(clients):
    """What the two application clients can compare, without inventing token IDs."""
    signatures = {k: {} for k in (a.VLLM, a.NATIVE)}
    for name, clips in signatures.items():
        for r in clients[name]:
            s = r["score"]
            signature = (
                r["final_text"],
                [x["text"] for x in r["deltas"]],
                s["edits"],
                {p["reference_index"]: p["decision_index"] for p in s["pairs"]},
            )
            require(clips.setdefault(r["clip_id"], signature) == signature, "unstable output ordinals")
    left, right = signatures[a.VLLM], signatures[a.NATIVE]
    require(left and left.keys() == right.keys(), "different recordings")
    common = equal = native_first = 0
    for cid in left:
        x, y = left[cid][3], right[cid][3]
        for i in x.keys() & y.keys():
            common += 1
            equal += x[i] == y[i]
            native_first += y[i] < x[i]
    return dict(
        recordings=len(left),
        same_final_text=sum(v[0] == right[k][0] for k, v in left.items()),
        same_delta_strings=sum(v[1] == right[k][1] for k, v in left.items()),
        same_word_edits=sum(v[2] == right[k][2] for k, v in left.items()),
        common_endpoints=common,
        same_commit_ordinal=equal,
        native_earlier_ordinal=native_first,
        vllm_earlier_ordinal=common - equal - native_first,
    )


def observe(root):
    opts = SimpleNamespace(
        out=root / "wire/study",
        lock=root / "chosen/lock.json",
        stock=root / "chosen/speakers",
        references=root / "chosen/references",
        graph="FULL_AND_PIECEWISE",
    )
    reason = failed_provenance(opts)
    # The wire experiment has its own protocol, server order and clients. Keep
    # its results, including all word errors, even when the combined gate fails.
    closed = speaker_audit.audit(root / "chosen")["closed_blocks"]["480"]
    stock = closed["arms"][pair.speakers.STOCK]["words"]
    rows = [c for c in pair.speakers.live_corpus.frozen()["clips"] if c["group"] == "accented"]
    units = {name: defaultdict(list) for name in (a.VLLM, a.NATIVE)}
    ordinal, first, final, peak, telemetry, visits, clients = (defaultdict(list) for _ in range(7))
    for slot, name in enumerate(pair.visits()):
        folder = opts.out / str(slot)
        start, ready, end = map(int, (folder / "clock.txt").read_text().splitlines())
        visits[name].append(
            dict(slot=slot, startup_ms=(ready - start) / 1e6, visit_ms=(end - start) / 1e6)
        )
        receipt = a.read(folder / "wire/receipt.json")
        for row, item in zip(pair.ordered(rows, slot), receipt["records"], strict=True):
            record = a.read(folder / "wire" / (row["id"] + ".json.gz"))
            units[name][row["speaker"]].append(record["score"])
            ordinal[name].extend(pair.ordinal(record))
            first[name].append((record["deltas"][0]["received_ns"] - record["origin_ns"]) / 1e6)
            final[name].append(record["summary"]["finalization_ms"])
            peak[name].append(item["before"]["memory_mib"])
            telemetry[name].extend([item["before"], item["after"]])
            clients[name].append(record)
    words = paired_words(units)
    parity = cross_server(clients)
    require(parity["common_endpoints"] == words["common_endpoints"], "common endpoint mismatch")
    service = {k: dict(a.wire.describe(v), over_80ms=sum(t > 80 for t in v)) for k, v in ordinal.items()}
    reduction = 1 - service[a.NATIVE]["p95"] / service[a.VLLM]["p95"]
    rebuilt = dict(
        scope=pair.PLAN["scope"],
        mode=opts.graph,
        order=pair.visits(),
        words=words,
        wire_ordinal_ms=service,
        native_p95_ordinal_reduction=reduction,
        max_sampled_mib={k: max(v) for k, v in peak.items()},
        eligible_server_id_comparison=False,
    )
    a.same(a.read(opts.out / "report.json"), rebuilt, "standalone network report mismatch")
    require(
        (opts.out / "report.json").read_bytes() == (opts.out / "rebuilt.json").read_bytes(),
        "device recheck mismatch",
    )
    points = {
        n: {
            key: median(r[key] for r in samples)
            for key in ("sm_mhz", "memory_mhz", "temperature_c", "power_w")
        }
        for n, samples in telemetry.items()
    }
    return dict(
        scope="Network observations only. Local sweep incomplete. Not a combined award, capacity test, host ID or ACK proof.",
        combined_gate="BLOCKED",
        combined_refusal=reason,
        cross_server=parity,
        standalone_report=rebuilt,
        stock_480_closed=stock,
        paired_tails=summarize(opts.out, network=True),
        visits=visits,
        client_clocks={k: client_clocks(v) for k, v in clients.items()},
        median_telemetry=points,
        peak_sampled_mib={n: max(r["memory_mib"] for r in samples) for n, samples in telemetry.items()},
        first_delta_including_blanks_ms={k: a.wire.describe(v) for k, v in first.items()},
        finalization_ms={k: a.wire.describe(v) for k, v in final.items()},
        omitted_reference_indices={
            k: {speaker: q[0]["omissions"] for speaker, q in v.items()} for k, v in units.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = speaker_audit.CHOSEN.parent
    report = observe(root)
    if args.check:
        a.same(a.read(root / "wire/observations.json"), report, "network diagnostic drift")
        print(
            "Verified standalone wire report; combined admission remains BLOCKED:",
            report["combined_refusal"],
        )
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
