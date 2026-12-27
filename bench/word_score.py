"""Score one 16 kHz stream using client receipts, not decoder IDs or inferred times."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median

from vox.stream import quantiles
from .metrics import normalize

NS_PER_SAMPLE = 1_000_000_000 // 16_000


def _ms(event, origin_ns, end_sample=0):
    if event is not None:
        return (event["received_ns"] - origin_ns - end_sample * NS_PER_SAMPLE) / 1_000_000


def _reference(reference, samples):
    words, sources, ends = [], [], []
    previous = 0
    for i, row in enumerate(reference):
        if not isinstance(row, dict) or not isinstance(row.get("word"), str) or not row["word"].strip():
            raise ValueError(f"invalid source word at reference {i}")
        end = row.get("end_sample")
        if type(end) is not int or not 0 < end <= samples or end < previous:
            raise ValueError(f"invalid or decreasing end_sample at reference {i}")
        previous = end
        pieces = normalize(row["word"]).split()
        if pieces:
            words.extend(pieces)
            sources.extend([i] * len(pieces))
            ends.extend([None] * (len(pieces) - 1) + [end])
    return words, sources, ends


def _deliveries(events, origin_ns, final_text, samples):
    commits, first = [], {}
    index, audio, receipt, draining = -1, 0, origin_ns, False
    revisions = early = 0
    partial = ""
    final = None
    for i, e in enumerate(events):
        if final is not None:
            raise ValueError("event after final")
        if not isinstance(e, dict) or e.get("kind") not in ("partial", "commit", "final"):
            raise ValueError(f"invalid kind at event {i}")
        kind, text = e["kind"], e.get("text")
        if (
            not isinstance(text, str)
            or (kind == "commit" and not text)
            or type(e.get("index")) is not int
            or type(e.get("audio_samples")) is not int
            or type(e.get("received_ns")) is not int
            or type(e.get("draining")) is not bool
            or e["index"] < index
            or (e["index"] == -1 and (kind != "final" or e["audio_samples"] != 0))
            or not audio <= e["audio_samples"] <= samples
            or e["received_ns"] < receipt
            or (draining and (not e["draining"] or audio != e["audio_samples"]))
            or ("id_ns" in e and (type(e["id_ns"]) is not int or not 0 <= e["id_ns"] <= e["received_ns"]))
        ):
            raise ValueError(f"invalid or nonmonotone text delivery at event {i}")
        index, audio, receipt, draining = e["index"], e["audio_samples"], e["received_ns"], e["draining"]
        early += receipt < origin_ns + audio * NS_PER_SAMPLE
        if kind == "final":
            if text != final_text:
                raise ValueError("final callback disagrees with final_text")
            final = e
            revisions += bool(partial)  # A still-visible preview vanished without a commit.
            continue
        visible = text.rstrip() if "commit" in first else text.strip()
        revisions += not visible.startswith(partial)
        if visible:
            first.setdefault(kind, e)
        if kind == "commit":
            commits.append((i, text))
            partial = ""
        else:
            partial = visible

    if "".join(text for _, text in commits).strip() != final_text:
        raise ValueError("stripped commit deltas disagree with final_text")
    reasons = []
    if final is None:
        reasons.append("missing_final")
    elif audio < samples:
        reasons.append("unconsumed_samples")
    if partial:
        reasons.append("uncommitted_partial")
    return (
        commits,
        final,
        dict(
            complete=not reasons,
            incomplete_reasons=reasons,
            unconsumed_samples=samples - audio if final is not None else None,
            early_receipts=early,
            revisions=revisions,
            first_partial_ms=_ms(first.get("partial"), origin_ns),
            first_commit_ms=_ms(first.get("commit"), origin_ns),
            finalization_ms=_ms(final, origin_ns, samples),
        ),
    )


def _hypothesis(commits, final_text):
    # A delta may extend the previous word, change its Unicode normalization,
    # or contain several words. Only the last whitespace-delimited run is open.
    words, received = [], []
    start, tail = 0, ""
    for event, text in commits:
        for k, part in enumerate(text.split()):
            if k or text[0].isspace():
                start, tail = len(words), ""
            tail += part
            pieces = normalize(tail).split()
            # Retain the original receipt for the unchanged prefix, even on a
            # later punctuation-only commit without an intervening space.
            same = 0
            while same < len(pieces) and start + same < len(words) and pieces[same] == words[start + same]:
                same += 1
            words[start + same :] = pieces[same:]
            received[start + same :] = [event] * (len(pieces) - same)
        if text[-1].isspace():
            start, tail = len(words), ""
    if words != normalize(final_text).split():
        raise ValueError("incremental normalization disagrees with final_text")
    return words, received


def _align(ref, hyp):
    """Exact, time-blind Levenshtein traceback: two score rows, one byte per cell."""
    n, m = len(ref), len(hyp)
    if ref == hyp:
        yield from zip(range(n), range(m))
        return
    # Minimize edits first, then maximize exact matches. Suffix DP pairs equal
    # leading words first; remaining ties prefer diagonal, delete, insert.
    cost = min(n, m) + 1
    below = [(m - j) * cost for j in range(m + 1)]
    path = [bytearray(m) for _ in range(n)]
    for i in reversed(range(n)):
        row = [0] * m + [(n - i) * cost]
        for j in reversed(range(m)):
            diag = below[j + 1] + (-1 if ref[i] == hyp[j] else cost)
            delete, insert = below[j] + cost, row[j + 1] + cost
            if diag <= delete and diag <= insert:
                row[j] = diag
            elif delete <= insert:
                row[j], path[i][j] = delete, 1
            else:
                row[j], path[i][j] = insert, 2
        below = row
    i = j = 0
    while i < n or j < m:
        if j == m or (i < n and path[i][j] == 1):
            yield i, None
            i += 1
        elif i == n or path[i][j] == 2:
            yield None, j
            j += 1
        else:
            yield i, j
            i += 1
            j += 1


def score(reference, events, origin_ns, final_text, samples):
    """Score a session; malformed evidence raises, incomplete deliveries stay visible."""
    if type(origin_ns) is not int or origin_ns < 0 or type(samples) is not int or samples < 0:
        raise ValueError("expected nonnegative integer origin_ns and samples")
    if not isinstance(reference, list) or not isinstance(events, list) or not isinstance(final_text, str):
        raise ValueError("expected reference and events arrays and final_text string")
    ref, sources, ends = _reference(reference, samples)
    commits, final, timing = _deliveries(events, origin_ns, final_text, samples)
    hyp, received = _hypothesis(commits, final_text)
    pairs, edits = [], []
    matches = tail_errors = 0
    for i, j in _align(ref, hyp):
        if i is None or j is None or ref[i] != hyp[j]:
            kind = "insertion" if i is None else "deletion" if j is None else "substitution"
            edits.append(
                dict(
                    kind=kind,
                    reference_index=i,
                    hypothesis_index=j,
                    source_index=sources[i] if i is not None else None,
                    end_sample=ends[i] if i is not None else None,
                )
            )
            tail_errors += 1
            continue
        matches += 1
        tail_errors = 0
        if ends[i] is None:
            continue
        event = events[received[j]]
        pairs.append(
            dict(
                reference_index=i,
                hypothesis_index=j,
                source_index=sources[i],
                end_sample=ends[i],
                event_index=received[j],
                decision_index=event["index"],
                received_ns=event["received_ns"],
                audio_samples=event["audio_samples"],
                draining=event["draining"],
                latency_ms=_ms(event, origin_ns, ends[i]),
            )
        )
    counts = Counter(e["kind"] for e in edits)
    endpoints = sum(end is not None for end in ends)
    # Match source spelling, boundaries and real PCM length across paired arms.
    key = json.dumps([samples, [[r["word"], r["end_sample"]] for r in reference]], separators=(",", ":"))
    return dict(
        **timing,
        reference_key=hashlib.sha256(key.encode()).hexdigest(),
        reference_words=len(ref),
        hypothesis_words=len(hyp),
        word_errors=len(edits),
        wer=len(edits) / len(ref) if ref else None,
        insertions=counts["insertion"],
        substitutions=counts["substitution"],
        deletions=counts["deletion"],
        matches=matches,
        missing_words=len(ref) - matches,
        omissions=[e["reference_index"] for e in edits if e["kind"] == "deletion"],
        tail_errors=tail_errors,
        edits=edits,
        endpoint_words=endpoints,
        untimed_reference_words=len(ref) - endpoints,
        timed_matches=len(pairs),
        missing_endpoints=endpoints - len(pairs),
        coverage=len(pairs) / endpoints if endpoints else None,
        reference_coverage=len(pairs) / len(ref) if ref else None,
        first_committed_word_ms=_ms(events[received[0]], origin_ns) if received else None,
        speech_end_to_final_ms=_ms(final, origin_ns, ends[-1]) if ends else None,
        latency_ms=quantiles(p["latency_ms"] for p in pairs),
        pairs=pairs,
    )


def _unit(rows, repeats):
    """One per-word median per speaker; no best-of-N or missing-repeat fallback."""
    if not isinstance(rows, (list, tuple)) or len(rows) != repeats:
        raise ValueError(f"expected {repeats} scores per speaker per arm")
    first = rows[0]
    for r in rows:
        if not r["complete"] or r["early_receipts"] or not r["pairs"]:
            raise ValueError("incomplete, unpaced or untimed session")
        if len(r["pairs"]) != r["timed_matches"] or len(r["edits"]) != r["word_errors"]:
            raise ValueError("inconsistent pair or edit count")
        if r["reference_key"] != first["reference_key"] or r["edits"] != first["edits"]:
            raise ValueError("reference or alignment changed between repeats")
    times = {}
    for group in zip(*(r["pairs"] for r in rows), strict=True):
        i = group[0]["reference_index"]
        if i in times or any(
            p["reference_index"] != i or not math.isfinite(p["latency_ms"]) for p in group
        ):
            raise ValueError("duplicate, changed or invalid timed endpoint")
        times[i] = median(p["latency_ms"] for p in group)
    return first, times


def _pool(units):
    # Count one transcript per speaker. Do not average per-clip WERs or p95s.
    fields = (
        "reference_words",
        "word_errors",
        "insertions",
        "substitutions",
        "deletions",
        "matches",
        "endpoint_words",
        "untimed_reference_words",
        "timed_matches",
        "missing_endpoints",
    )
    counts = {k: sum(row[k] for row, _ in units) for k in fields}
    return dict(
        **counts,
        wer=counts["word_errors"] / counts["reference_words"],
        coverage=counts["timed_matches"] / counts["endpoint_words"],
        reference_coverage=counts["timed_matches"] / counts["reference_words"],
        latency_ms=quantiles(ms for _, times in units for ms in times.values()),
    )


def paired(baseline, candidate, *, repeats=4, seed=20261227, draws=10_000):
    """Paired speaker bootstrap. Each arm maps speaker ID to a list of score() outputs."""
    if (
        type(draws) is not int
        or draws < 100
        or type(seed) is not int
        or type(repeats) is not int
        or repeats < 1
    ):
        raise ValueError("need an integer seed, positive repeats and >=100 draws")
    if len(baseline) < 2 or baseline.keys() != candidate.keys():
        raise ValueError("need at least two paired speakers or sessions")
    blocks = []
    common = 0
    for key in sorted(baseline):
        left, right = _unit(baseline[key], repeats), _unit(candidate[key], repeats)
        if left[0]["reference_key"] != right[0]["reference_key"]:
            raise ValueError(f"unmatched reference: {key}")
        common += len(left[1].keys() & right[1].keys())
        blocks.append((left, right))

    def estimate(sample):
        a, b = map(_pool, zip(*sample))
        saving = a["latency_ms"]["p95"] - b["latency_ms"]["p95"]
        change = (b["word_errors"] - a["word_errors"]) / a["reference_words"]
        return a, b, saving, change

    def interval(values):
        values.sort()
        return [values[math.ceil(q * draws) - 1] for q in (0.025, 0.975)]

    rng = random.Random(seed)
    savings, changes = [], []
    for _ in range(draws):
        _, _, saving, change = estimate(rng.choices(blocks, k=len(blocks)))
        savings.append(saving)
        changes.append(change)
    a, b, saving, change = estimate(blocks)
    x, y = a["latency_ms"]["p95"], b["latency_ms"]["p95"]
    return dict(
        units=len(blocks),
        repeats=repeats,
        seed=seed,
        draws=draws,
        common_endpoints=common,
        baseline=a,
        candidate=b,
        p95_saving_ms=saving,
        wer_delta=change,
        paired_95=dict(p95_saving_ms=interval(savings), wer_delta=interval(changes)),
        reduction=1 - y / x if min(x, y) > 0 else None,
        speedup=x / y if min(x, y) > 0 else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path, help="JSON array of words and end_sample")
    parser.add_argument("--run", required=True, type=Path, help="JSON object with client receipt events")
    args = parser.parse_args()
    try:
        raw = args.reference.read_bytes()
        run = json.loads(args.run.read_text(encoding="utf-8"))
        if not isinstance(run, dict) or run.get("clock", "paced") != "paced":
            raise ValueError("expected a paced run object, not a burst or upload")
        if "reference_sha256" in run and run["reference_sha256"] != hashlib.sha256(raw).hexdigest():
            raise ValueError("reference digest differs from run")
        result = score(json.loads(raw), run["events"], run["origin_ns"], run["final_text"], run["samples"])
        if run.get("complete", True) is not True or run.get("status", "COMPLETE") != "COMPLETE":
            result["complete"] = False
            result["incomplete_reasons"].append("incomplete_run")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["complete"] or result["early_receipts"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
