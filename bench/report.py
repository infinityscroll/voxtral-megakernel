"""Offline, evidence-bound tables, figures and summary. No Torch import."""

import argparse
import json
from pathlib import Path
from statistics import median

from vox.assets import ROOT, load
from . import figures, tuning, positions, explorer
from .evidence import ARMS, STUDY, collect, lines

NAMES = {
    "stock": "Stock HF eager",
    "graph": "159-node graph",
    "graph-layer": "26-kernel graph",
    "layerwise": "26 direct launches",
    "full": "Single launch",
}
CONTEXT = {"short": "Short", "medium": "Medium", "full-window": "Full window"}


def delta(stat):
    lo, hi = stat["paired_percentile_95"]
    return (1 - stat["full_over_graph_median"]) * 100, (1 - hi) * 100, (1 - lo) * 100


def ms(value):
    return f"{value:,.3f}"


def decoder_table(folder, data):
    d = data["decoder"]
    selected = d["selected"]
    s = d["paired"][selected]
    effect, lo, hi = delta(s)
    blocks = STUDY["blocks"]
    steps = STUDY["steps"]
    winners = all(min(t, key=lambda k: t[k]["median_ms"]) == "full" for t in d["contexts"].values())
    conclusion = (
        "The single launch had the lowest pooled median in all three contexts."
        if winners
        else "The single launch did not have the lowest pooled median everywhere."
    )
    text = [
        f"""# One cooperative launch vs a tuned CUDA Graph

**{data['identity']['device']} · Voxtral Mini 4B Realtime 2602 · BF16 · batch one.** {conclusion} Against the calibrated {NAMES[selected]}, the paired median event-time ratio was **{s['full_over_graph_median']:.5f}**, a **{effect:.2f}% reduction** (95% paired interval {lo:.2f}–{hi:.2f}%). That is the isolated step effect, not a service, quality or hardware-independent claim.

![Matched block savings on one PRO 6000](decoder.svg)

## What was measured

Each step starts with the previous ID and an already projected audio row. It ends with the updated 26-layer KV ring, all 131,072 BF16 logits and the next greedy ID. Input staging, prefill, audio computation, host readback and detokenization are outside this isolated measurement. The same-stream event pair spans the **entire** step, including all 26 calls when applicable. Event elapsed time includes device gaps, including any starvation by the host, and is not a sum of busy intervals.

{blocks} randomized blocks × {steps} changing positions × 3 contexts × {len(ARMS)} arms = **{d['measured_events']:,} timed steps**. Each block starts at its bucket's identical restored teacher prefix. Longer histories repeat real projected rows and reference IDs; they are synthetic continuations, not natural utterances. The tape is fixed across blocks. Every arm advances the position each tick. The [raw event log](../results/pro/decoder/events.jsonl) agreed on all teacher-forced IDs. The separate [calibration file](../results/pro/decoder/calibration.json) selected the graph on speaker 84 before evaluating a different speaker. Both graphs remain visible.

### Latency and traffic per tick

Each row pools {blocks*steps:,} events. Median averages the middle pair, p95/p99 are nearest rank. Useful GB/s is total modeled BF16 matrix, head and unique KV bytes divided by total event time (decimal units). Event s/h = sum of decoder event seconds scaled to 45,000 nominal 80 ms ticks. It is **not** the entire audio pipeline’s GPU usage.

| Context | Engine | Median ms | p95 ms | p99 ms | Useful GB/s | Event s/h |
|---|---|---:|---:|---:|---:|---:|"""
    ]
    for b, ctx in d["contexts"].items():
        start = STUDY["buckets"][b]
        for a, t in ctx.items():
            text.append(
                f"| {start:,}–{start+steps-1:,} | {NAMES[a]} | {ms(t['median_ms'])} | {ms(t['p95'])} | {ms(t['p99'])} | {t['useful_GB_s']:,.1f} | {t['event_seconds_per_audio_hour']:.1f} |"
            )
    text.append(
        """
### What did removing the layer boundaries buy?

Each paired observation divides the single-launch block median by that control’s block median. We report 1 minus the median of those ratios, not a ratio of pooled medians. Intervals resample whole matched blocks **within** each context, 10,000 draws, seed 1759. Only the calibrated graph comparison is primary; other rows are explanatory. The interval measures repeatability on this machine and input, not speaker, board or model variation.

| Control | Full faster in paired blocks | Paired reduction | 95% interval |
|---|---:|---:|---:|"""
    )
    for arm, stat in d["paired"].items():
        e, l, h = delta(stat)
        text.append(
            f"| {NAMES[arm]}{' (primary)' if arm==selected else ''} | {d['block_wins'][arm]}/{blocks*3} | {e:.2f}% | {l:.2f}–{h:.2f}% |"
        )
    pairs = lines(folder / "decoder/pairs.jsonl")
    savings = [
        median((median(r["graph_ms"]) - median(r["full_ms"])) * 1000 for r in pairs if r["bucket"] == b)
        for b in CONTEXT
    ]
    t = d["telemetry"]
    profile = data["profile"]
    text.append(
        f"""
Absolute paired median savings relative to the selected graph: **{savings[0]:.1f}, {savings[1]:.1f} and {savings[2]:.1f} µs** in the short, medium and full-window blocks. The 26-direct-call row uses exactly the same compiled range and intra-layer fusion as `full`. The much larger stock difference also includes the entire native implementation, cache representation, precomputed delay scales and host dispatch. It cannot be credited to crossing layers.

**Exception:** short-context p99 was {ms(d['contexts']['short']['full']['p99'])} ms for the single launch but {ms(d['contexts']['short']['graph']['p99'])} ms for the ordinary graph. Its nominal short-context event seconds per hour were also lower. The short tape crosses the 128-key local-attention boundary. A median win does not imply a tail or throughput win.

### Physical counters and run conditions

A separate, clock-unlocked Nsight Compute run at position 39 recorded **{int(profile['dram_reads']):,} DRAM bytes read and {int(profile['dram_writes']):,} written**, {profile['dram_peak']:.2f}% of the profiler’s peak sustained DRAM throughput and {profile['active_warps']:.2f}% active warps. Long-scoreboard and barrier stall metrics were {profile['long_scoreboard']:.2f}% and {profile['barrier']:.2f}% per active warp. These are not fractions of wall time that could simply be removed. [Counter export](../results/pro/profile/counters.csv) · [traffic definition](contract.md).

Across {t['observed']} between-block telemetry samples: SM clocks {t['sm_mhz'][0]:.0f}–{t['sm_mhz'][1]:.0f} MHz, memory {t['memory_mhz'][0]:.0f}–{t['memory_mhz'][1]:.0f} MHz, power {t['power_w'][0]:.0f}–{t['power_w'][1]:.0f} W, temperature {t['temperature_c'][0]:.1f}–{t['temperature_c'][1]:.1f} °C. No clock lock or assertion of exclusive host resources. Process-wide PyTorch high-water marks were {d['peak_allocated']/2**30:.2f} GiB allocated and {d['peak_reserved']/2**30:.2f} GiB reserved; sampled device memory reached {t['memory_mib'][1]/1024:.2f} GiB. These are not isolated per-engine peaks or proof of desktop compatibility."""
    )
    return "\n".join(text)


def file_table(data):
    f = data["files"]
    if not f:
        return "## Offline file-to-text\n\nNot measured in this snapshot."
    full = f["arms"]["full"]
    stat = f["status"]
    out = [
        f"""## Offline file-to-text and word errors

**{stat}** on {f['files']} validation clips from {f['files']} distinct speakers, {f['duration_s']:.2f} seconds of English LibriSpeech dev-clean. This is a within-corpus pilot, not LibriSpeech test-clean. One warmup and three rotated timed passes per engine and clip ({f['timed_files']} timed files). Each fresh request includes disk read, FLAC decode, feature computation, a common causal full-file encoder pass, adapter, text prefill, all greedy steps, stop checks and decoding to text. Synchronize before starting and after completion; file writes are out. Model initialization and packing are excluded. `stock` uses the original HF text modules inside this same driver, **not** the high-level streaming `generate` call.

Report the median across per-clip medians; tails use nearest rank over clips. The real-time factor is summed per-clip medians divided by summed audio time. Savings compare the two medians; brackets are exploratory paired speaker bootstrap intervals (10,000 resamples). Positive favors `full`. With 32 clips p99 is the slowest clip.

| Engine | Median ms | p95 ms | p99 ms | RTF | Word errors | WER | Full faster on | Full reduction [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|"""
    ]
    for name, r in f["arms"].items():
        opt = f["exploratory"].get(name)
        red = "—"
        if opt:
            low, high = opt["paired_95"]
            red = f"{100*opt['reduction']:+.2f}% [{100*low:+.2f}, {100*high:+.2f}]"
        wins = f"{r['clips_won_by_full']}/32" if opt else "—"
        out.append(
            f"| {NAMES[name]} | {ms(r['file_median_ms'])} | {ms(r['nearest_rank_ms']['p95'])} | {ms(r['nearest_rank_ms']['p99'])} | {r['real_time_factor']:.4f} | {r['word_errors']}/{r['reference_words']} | {100*r['wer']:.2f}% | {wins} | {red} |"
        )
    parity = (
        "Exact agreement across all timed repetitions, including control IDs and raw text."
        if not f["errors"]
        else f"{len(f['errors'])} transcript/ID mismatch records; do not promote."
    )
    out.append(
        f"""
{parity} The single-launch engine made {full['decisions']:,} decisions across one pass. Corpus WER sums Levenshtein word edits within utterances, then divides by the total reference words after NFKC, case-folding, curly-apostrophe conversion and word extraction with internal apostrophes. No number expansion. Without normalization the case- and punctuation-sensitive full-engine edit rate is {100*full['raw_wer']['wer']:.2f}%. [Raw texts, IDs and timings](../results/pro/files/timings.jsonl) · [checks](../results/pro/files/metrics.json)."""
    )
    return "\n".join(out)


def online_table(data):
    r = data["online"]
    out = [
        f"""## Separate online and device-activity checks

The high-level HF `generate()` call, stock controlled text and `full` agreed on all {r['decisions']} IDs for the short demo: “{r['text']}”. The model's incremental **audio** encoder raised a cuBLAS internal error with eager attention on this installation even without the extension. The online comparisons and separate high-level API check all use supported SDPA for the **audio encoder only**. Stock text remains eager. The offline file table instead uses one eager audio pass. These boundaries must not be mixed.

Below, burst uses 200 real online ticks (16 s of steady cyclic PCM) per arm with no sleep. A **different**, instrumented 200-tick replay unions the CUPTI kernel, copy and memset time intervals on the device, including the original frontend/encoder path, then scales their total to seconds per audio hour. This excludes the prefix, idle gaps and endpoint processing. It is neither an actual one-hour run nor a sum of overlapping event spans.

| Engine | Burst decoder p50 ms | Burst service p50 ms | Burst wall/audio | Pipeline active s/h |
|---|---:|---:|---:|---:|"""
    ]
    for arm, a in r["samples"]["burst"].items():
        out.append(
            f"| {NAMES[arm]} | {ms(a['decoder_ms']['p50'])} | {ms(a['service_ms']['p50'])} | {a['rtf']:.4f} | {data['active'][arm]:.1f} |"
        )
    out.append(
        "\nThe 159-node graph used slightly less GPU-active time than `full` in this separate diagnostic. [Unprofiled short trajectories](../results/pro/online-check.json) · [active intervals by frame](../results/pro/active.json)."
    )
    return "\n".join(out)


def stream_table(data):
    s = data["streams"]
    if not s:
        return "## Sustained online service\n\nNot measured in this snapshot. No sustained claim from a short burst."
    out = [
        """## Sustained online service

One serial, wall-paced 15-minute replay per arm on the same device. Each has 11,250 successive 80 ms deadlines. The two public development utterances repeat as PCM, **not** as precomputed features. The real processor, convolution state, encoder cache, text KV and absolute clock continue through repeats and the 8,192-position wrap. No queue reset, silence removal, skipped ticks or client-side transport. The scheduled arrival of the first cached row is zero. An ID available later than nominal arrival + 80 ms is a miss. The first 39-token prefill, the 480 ms configured model delay and final detokenization are outside steady tick-to-ID latency. This is not time to a visible word.

![Per-minute p99 tick-to-ID latency](stream.svg)

| Engine | Tick-to-ID p50 / p95 / p99 ms | Decoder p50 / p95 / p99 ms | Missed / 11,250 | Drops | Peak backlog | Event s/h | Useful GB/s | IDs vs stock |
|---|---:|---:|---:|---:|---:|---:|---:|---|"""
    ]

    def triplet(x):
        return " / ".join(f"{x[k]:.2f}" for k in ("p50", "p95", "p99"))

    for arm, a in s["arms"].items():
        p = s["parity"][arm]
        parity = "Same" if p["ids"] else "First difference " + str(p["first_difference"])
        out.append(
            f"| {NAMES[arm]} | {triplet(a['tick_to_emit_ms'])} | {triplet(a['decoder_gpu_ms'])} | {a['missed']} ({a['missed_pct']:.3f}%) | {a['dropped']} | {a['max_backlog_frames']} | {a['decoder_event_s_per_audio_hour']:.1f} | {a['logical_decoder_GB_s']:,.1f} | {parity} |"
        )
    match_note = (
        f"All {s['decisions']:,} decisions and text matched stock in every completed arm, without drops."
        if s["all_streams_match"]
        else "Streaming parity failed: do not make a matched serving claim."
    )
    out.extend(
        [
            "",
            match_note,
            "",
            "| Engine | Tick-to-ID p50: min 1 → 9 → 13 → 15 (ms) | Worst tick ms | Queue p99 ms | Host start-to-submit p50 ms | Initial work ms |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for arm, a in s["arms"].items():
        ages = " → ".join(
            f"{a['by_audio_minute'][m-1]['tick_to_emit_ms']['p50']:.2f}" for m in (1, 9, 13, 15)
        )
        out.append(
            f"| {NAMES[arm]} | {ages} | {a['max_age_ms']:.2f} | {a['queue_ms']['p99']:.3f} | {a['scheduler_ms']['p50']:.2f} | {a['initial_ms']:.2f} |"
        )
    out.append(
        """
The PCM feed is available on schedule by construction; this cannot measure live input starvation. Host start-to-submit includes preprocessing and launch work, not just a scheduler. CUDA events are elapsed decoder spans. No GPU activity subscriber was running during these paced measurements. [Time series](../results/pro/stream/) use nearest-rank quantiles without smoothing. The figure compares the four planned arms; an additional replay, if present, is listed in the table. With one run per arm, these are observations, not confidence intervals or a general serving win. This local test does not exercise the [vLLM issue](https://github.com/vllm-project/vllm/issues/58324)."""
    )
    return "\n".join(out)


def render(folder, data):
    m = data["identity"]
    q = data["checks"]
    proof = f"""## Qualification and limits

* Nsight Systems and a separate direct CUPTI capture agreed: 48 cached positions, **48 cooperative launches**, 1,248 direct layerwise kernels, 1,248 captured layer kernels and 7,632 ordinary graph nodes. Nsight warned about tracing the 13.5-capable driver with 13.2 tooling. The second activity run reported zero drops. [How we accounted for external work](trace.md).
* {q['steps']-q['chain']} real replay records plus {q['chain']} own-cache steps. Worst measured absolute error: hidden {q['numerical']['hidden']['max_abs']:g}, K {q['numerical']['key']['max_abs']:g}, V {q['numerical']['value']['max_abs']:g}, logit {q['numerical']['logits']['max_abs']:g}. Includes forced continuations, delays 6 and 30, two wraps and the last valid positions. Separate synthetic tests covered all 8,192 lengths, {q['ops']['scores']['elements']:,} attention scores and {q['ops']['attention']['elements']:,} weighted outputs. These samples are not a proof for arbitrary weights, inputs, compilers or other boards.
* Frozen comparison revision `{m['revision']}`; native SHA-256 `{m['binary_sha256']}`. [Runtime and compiler](../results/pro/environment.json) · [protocol](../manifests/study.json) · [calibration and rejected trials](optimization.md).
* Single GPU, English only, one checkpoint, greedy batch one. No data here qualifies the RTX 5090, establishes priority, compares every inference server or measures a production concurrency workload. No speed claim against unrelated published hardware or compressed models.

Rebuild from the checked-in evidence: `python3 -B -m bench.report`. The raw SQLite, profiler binaries and weights are deliberately excluded from Git."""
    return (
        "\n\n".join(
            [
                decoder_table(folder, data),
                file_table(data),
                positions.note(data["short_tape"]),
                online_table(data),
                stream_table(data),
                proof,
            ]
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "results/pro")
    parser.add_argument("--output", type=Path, default=ROOT / "docs")
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--partial", action="store_true", help="explicitly mark missing file/pace sections in a draft"
    )
    args = parser.parse_args()
    d = collect(args.input, partial=args.partial)
    d["short_tape"] = positions.summarize(args.input)
    generated = {
        "report.md": render(args.input, d),
        "decoder.svg": figures.decoder_svg(args.input, d),
        "positions.svg": positions.render(d["short_tape"]),
        "optimization.md": tuning.render(),
        "summary.json": json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    }
    if d["files"] and args.input.resolve() == (ROOT / "results/pro").resolve():
        generated["explorer.html"] = explorer.html(args.input, d)
    if d["streams"]:
        generated["stream.svg"] = figures.stream_svg(d)
    for file, value in generated.items():
        path = args.output / file
        if args.check:
            if path.read_text() != value:
                raise SystemExit(f"report not current: {file}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(value)
    print(
        "reconstructed",
        d["decoder"]["measured_events"],
        "events; selected",
        d["decoder"]["selected"],
        "quality-qualified decoder win:",
        d["decoder_win"],
        "paced arms:",
        len((d["streams"] or {}).get("arms", {})),
    )


if __name__ == "__main__":
    main()
