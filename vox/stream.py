"""Analyze a single serial stream, with an external clock independent of service time."""

import argparse
import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from .contract import TICK_MS, prompt, traffic


@dataclass(frozen=True)
class Frame:
    index: int
    ready_ms: float | None = None
    start_ms: float | None = None
    submitted_ms: float | None = None
    emit_ms: float | None = None
    decoder_gpu_ms: float | None = None
    gpu_active_ms: float | None = None


def quantiles(values):
    """Nearest rank, no interpolation. Empty means no observations, not zero latency."""
    xs = sorted(values)
    if not xs:
        return None
    return {f"p{p}": xs[(p*len(xs) + 99)//100 - 1] for p in (50, 95, 99)}


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _summarize(rows, paced):
    done = [r for r in rows if not r["dropped"]]
    out = {"ticks": len(rows), "dropped": len(rows) - len(done)}
    for key in ("decoder_gpu_ms", "scheduler_ms", "queue_ms", "service_ms", "ready_to_emit_ms"):
        out[key] = quantiles(r[key] for r in done)
    if paced:
        missed = sum(r["miss"] for r in rows)
        out.update(missed=missed, missed_pct=100 * missed / len(rows),
                   late_inputs=sum(r["late"] for r in done),
                   underflows=sum(r["stall"] > 0 for r in done),
                   underflow_ms=sum(r["stall"] for r in done),
                   tick_to_emit_ms=quantiles(r["age"] for r in done),
                   max_backlog_frames=max(r["backlog"] for r in rows),
                   max_overdue_ms=max([0] + [r["age"] - TICK_MS for r in done]))
    return out


def report(frames, *, expected, audio_seconds, first_position=len(prompt()),
           mode="paced", extra_gpu_ms=None):
    """First nominal availability at t=0. A row with only an index is an explicit drop."""
    if type(expected) is not int or expected <= 0 or mode not in ("paced", "burst"):
        raise ValueError("positive expected tick count and mode paced or burst required")
    if not _finite(audio_seconds) or audio_seconds <= 0:
        raise ValueError("real, unpadded audio duration in seconds required")
    if extra_gpu_ms is not None and (not _finite(extra_gpu_ms) or extra_gpu_ms < 0):
        raise ValueError("bad non-steady GPU time")
    paced = mode == "paced"
    pending = deque()
    rows = []
    last_emit = last_ready = -math.inf
    decoder_ms = active_ms = useful_bytes = 0
    active_observed = True
    for i, f in enumerate(frames):
        if type(f.index) is not int or f.index != i:
            raise ValueError("indices must start at 0 and be contiguous; mark drops explicitly")
        due = i * TICK_MS  # Never advance the clock from start, ready, or previous emit.
        while pending and pending[0] <= due:
            pending.popleft()
        backlog = len(pending)
        vals = (f.ready_ms, f.start_ms, f.submitted_ms, f.emit_ms, f.decoder_gpu_ms, f.gpu_active_ms)
        if all(v is None for v in vals):
            rows.append(dict(dropped=True, miss=True, backlog=backlog))
            continue
        if not all(map(_finite, vals[:-1])) or not (
            last_ready <= f.ready_ms <= f.start_ms <= f.submitted_ms <= f.emit_ms
            and last_emit <= f.start_ms and 0 < f.decoder_gpu_ms <= f.emit_ms - f.start_ms + 1e-3
            and (f.gpu_active_ms is None or (_finite(f.gpu_active_ms) and 0 < f.gpu_active_ms <= f.emit_ms - f.start_ms + 1e-3))
        ):
            raise ValueError(f"bad or non-serial timeline at tick {i}")
        if paced and f.start_ms < due:
            raise ValueError(f"early service at {i}: use burst mode, not paced deadlines")
        rows.append(dict(dropped=False, backlog=backlog, miss=f.emit_ms > due + TICK_MS,
                         age=f.emit_ms - due, late=f.ready_ms > due,
                         stall=max(0.0, f.ready_ms - max(due, last_emit)),
                         scheduler_ms=f.submitted_ms - f.start_ms,
                         queue_ms=f.start_ms - (max(due, f.ready_ms) if paced else f.ready_ms),
                         service_ms=f.emit_ms - f.start_ms, ready_to_emit_ms=f.emit_ms - f.ready_ms,
                         decoder_gpu_ms=f.decoder_gpu_ms))
        pending.append(f.emit_ms)
        last_ready, last_emit = f.ready_ms, f.emit_ms
        if f.gpu_active_ms is None: active_observed = False
        else: active_ms += f.gpu_active_ms
        decoder_ms += f.decoder_gpu_ms
        useful_bytes += traffic(first_position + i)["total"]
    if len(rows) != expected:
        raise ValueError(f"expected {expected} ticks, got {len(rows)}; do not truncate slow runs")
    summary = _summarize(rows, paced)
    per_hour = 3.6 / audio_seconds  # milliseconds × 3600 / (1000 × seconds)
    active_observed = active_observed and not summary["dropped"]
    summary.update(mode=mode, audio_seconds=audio_seconds,
                   decoder_event_s_per_audio_hour=decoder_ms * per_hour,
                   steady_active_gpu_s_per_audio_hour=active_ms * per_hour if active_observed else None,
                   total_active_gpu_s_per_audio_hour=(None if extra_gpu_ms is None or not active_observed else
                                                       (active_ms + extra_gpu_ms) * per_hour),
                   logical_decoder_GB_s=(useful_bytes / (decoder_ms * 1e6)
                                         if decoder_ms and not summary["dropped"] else None))
    per_min = 60000 // TICK_MS
    summary["by_audio_minute"] = [dict(minute=i//per_min + 1, **_summarize(rows[i:i+per_min], paced))
                                  for i in range(0, len(rows), per_min)]
    return summary


def word_error_rate(pairs):
    """Corpus Levenshtein WER on already normalized whitespace-delimited strings."""
    errors = words = 0
    for reference, hypothesis in pairs:
        ref, hyp = reference.split(), hypothesis.split()
        prev = list(range(len(hyp) + 1))
        for i, a in enumerate(ref, 1):
            row = [i]
            for j, b in enumerate(hyp, 1):
                row.append(min(row[-1] + 1, prev[j] + 1, prev[j-1] + int(a != b)))
            prev = row
        words += len(ref)
        errors += prev[-1]
    if not words:
        raise ValueError("empty reference corpus")
    return {"word_errors": errors, "reference_words": words, "wer": errors / words}


def example():
    # Synthetic late producer, then slow host; even quick follow-up steps can miss.
    return [Frame(0, 10, 10, 15, 30, 8, 12), Frame(1, 80, 80, 230, 245, 8, 12),
            Frame(2, 160, 245, 250, 265, 8, 12), Frame(3, 240, 265, 270, 285, 8, 12)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true")
    g.add_argument("--jsonl", type=Path)
    p.add_argument("--expected", type=int)
    p.add_argument("--audio-seconds", type=float)
    p.add_argument("--extra-gpu-ms", type=float)
    p.add_argument("--first-position", type=int, default=len(prompt()))
    p.add_argument("--mode", choices=["paced", "burst"], default="paced")
    args = p.parse_args()
    if args.demo:
        out = report(example(), expected=4, audio_seconds=0.32)
        out["source"] = "SYNTHETIC timeline; no GPU measurement"
    else:
        if args.expected is None or args.audio_seconds is None:
            p.error("--jsonl requires --expected and --audio-seconds")
        with args.jsonl.open() as file:
            frames = (Frame(**json.loads(line)) for line in file)
            out = report(frames, expected=args.expected, audio_seconds=args.audio_seconds,
                         first_position=args.first_position, extra_gpu_ms=args.extra_gpu_ms, mode=args.mode)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
