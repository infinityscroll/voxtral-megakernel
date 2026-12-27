"""Render the independent dev-other result without changing the first study."""

from pathlib import Path
import argparse
import json

from vox.assets import ROOT, load
from .cohort import DESIGN
from .evidence import STUDY, activity, decoder, online, profile, qualification, telemetry
from .retest_metrics import verify
from .report import NAMES, delta

LABELS = {
    **NAMES,
    "graph-compact": "Short graph (133/159 nodes)",
    "incumbent": "First single-launch binary",
    "full": "Retested single launch",
}
POLICIES = {
    "native": "native tensor checks only",
    "share": "use global scores for longer odd rows",
    "transpose": "padded transpose of strided dot partials",
    "vector": "padded transpose and vector loads for contiguous dots",
}


def analyze(folder, first):
    score, checks, selection = verify(folder, first)
    identity, _ = qualification(folder)
    data = dict(
        active=activity(folder, identity),
        online=online(folder, identity),
        profile=profile(folder, identity),
        score=score,
        checks=checks,
        choice=selection["selected"],
        calibration=selection["medians"],
        rejected=selection["rejected"],
        controls=LABELS,
        policies=POLICIES,
        telemetry=telemetry(folder, "files", DESIGN["speakers"]),
        memory=load(folder / "files/memory.json"),
    )
    data["decoder"] = None
    if (folder / "decoder/comparison.json").is_file():
        data["decoder"] = decoder(folder, identity)
        data["decoder"]["telemetry"] = telemetry(
            folder, "decoder", STUDY["blocks"] * len(STUDY["buckets"])
        )
    return data


def render(data):
    f = data["score"]
    winner = min(f["arms"], key=lambda n: f["arms"][n]["file_median_ms"])
    full = f["arms"]["full"]
    graph = f["arms"][DESIGN["primary_control"]]
    effect = f["effects"][DESIGN["primary_control"]]
    lo, hi = effect["paired_95"]
    decision = "Met" if f["primary_win"] else "Not met"
    sign = "lower" if effect["reduction"] > 0 else "higher"
    title = "Independent retest: short attention and host checks"
    out = [
        f"""# {title}

**{decision}: predeclared file test against the 159-node graph.** On 32 new LibriSpeech dev-other speakers, the retested single launch took **{full['file_median_ms']:.2f} ms** per file versus **{graph['file_median_ms']:.2f} ms** for that graph. Its median was {abs(effect['reduction'])*100:.2f}% {sign}. The paired 95% interval for **latency reduction** was [{lo*100:+.2f}%, {hi*100:+.2f}%]. {LABELS[winner]} had the lowest observed file median among all seven arms.

This is a **separate** experiment on the same RTX PRO 6000 Blackwell Server Edition. It does not overwrite the original [2.57 ms loss](report.md) or apply a fix retroactively to its paced results. The recordings, complexity and duration distributions differ. Compare engines within a cohort, not absolute milliseconds or WER from different cohorts.

## Fixed setup

[Study design](file-retest-design.md) · [locked protocol](../manifests/file-retest.json) · [cohort](../manifests/retest-audio.json) · [selection](../results/retest/selection.json) · [raw file rows](../results/retest/files/timings.jsonl).

The earlier diagnostic showed a loss on sums of 100 ticks despite a win on the block medians. The follow-up moved the original input checks into the native PyTorch tensor interface, preserving checks of current device, stream, shape, type, alignment, exact strides and nonaliasing. The extension does not retain raw pointers between calls. The only new mathematical scheduling choices concern small attention rows. Before holdout, the calibration speaker selected **{data['choice']}** ({POLICIES[data['choice']]}). The SHA-256 of the winner was fixed before qualification and evaluation.

| Calibration choice | Warm median ms | Eligibility |
|---|---:|---|
""".rstrip()
    ]
    for arm, value in data["calibration"].items():
        eligible = (
            "Rejected"
            if arm in data["rejected"]
            else ("Selected" if arm == data["choice"] else "Eligible")
        )
        out.append(f"| {POLICIES[arm]} | {value:.3f} | {eligible} |")
    out.append(
        f"""
One common 16 kHz causal encoder pass, text prefill and greedy driver per file. Identical BF16 weights and precision. One warmup and {DESIGN['file_passes']} measured rotated passes per clip per arm, {f['timed_files']:,} timed transcriptions, {f['seconds']:.2f} seconds of unique audio. The **incumbent** is the original, hash-checked single-launch extension reloaded with its original metadata checks. The compact graph captures 133 nodes through the 128-key short region and switches to the standard 159-node replay afterwards, without recapturing. The other 159-node graph always uses the original split.

## File-to-text results

Per-speaker medians across timed passes, then median and nearest-rank tails across speakers. RTF divides summed clip medians by total audio duration. Paired intervals resample 32 speakers 10,000 times using seed 1759. Positive percentages favor the new single launch; counts use strict wins. Intervals other than the 159-node comparison are secondary, not simultaneous inference.

| Engine | Median ms | p95 ms | p99 ms | RTF | Edits / words | WER | Full faster | Full reduction [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|"""
    )
    for mode, r in f["arms"].items():
        x = f["effects"].get(mode)
        val = count = "—"
        if x:
            l, h = x["paired_95"]
            val = f"{100*x['reduction']:+.2f}% [{l*100:+.2f}, {h*100:+.2f}]"
            count = f"{x['full_faster_clips']}/32"
        out.append(
            f"| {LABELS[mode]} | {r['file_median_ms']:.2f} | {r['nearest_rank_ms']['p95']:.2f} | {r['nearest_rank_ms']['p99']:.2f} | {r['total_corpus_ms']/1000/f['seconds']:.4f} | {r['word_errors']}/{r['reference_words']} | {r['wer']*100:.2f}% | {count} | {val} |"
        )
    first = f["effects"]["incumbent"]
    out.append(
        f"""
Full-vs-incumbent reduction on these same new files: **{100*first['reduction']:+.2f}%**. The new single launch made {full['decisions']:,} decisions in a single pass. Match status: **{f['status']}**, {len(f['errors'])} recorded discrepancies. The reference uses the same pinned normalization and edit count as the original report. The follow-up is one combined intervention, not a causal attribution to one instruction.

## Requalification

{data['checks']['steps']-data['checks']['chain']} real replay records and {data['checks']['chain']} consecutive own-cache steps. Largest measured absolute logit error {data['checks']['numerical']['logits']['max_abs']:g}; largest separate relative V error {data['checks']['numerical']['value']['rel_l2']:.6f}. See [recorded numerics](../results/retest/correctness.json), [trace inventory](../results/retest/control-inventory.json), [independent counter](../results/retest/cupti.json) and [runtime](../results/retest/environment.json). The first release's Nsight version caveat also applies here.

| Engine | Kernels per cached demo tick | Recorded kernels | Speech ticks |
|---|---:|---:|---:|"""
    )
    for key, val in data["checks"]["controls"].items():
        out.append(f"| {LABELS[key]} | {val['per_tick']} | {val['total']:,} | {val['ticks']} |")
    m = data["memory"]
    cap = data["checks"]["capacity"]
    counters = data["profile"]
    out.append(
        f"""
The retest used {cap['grid']} resident CTAs of {cap['threads']} threads, {cap['registers']} registers per thread, {cap['shared_bytes']:,} bytes static shared memory per CTA and {cap['local_bytes']} local bytes per thread. The first binary used eight local bytes per thread. A separate [Nsight Compute profile at position 39](../results/retest/profile/counters.csv) measured {counters['dram_reads']:,.0f} bytes read and {counters['dram_writes']:,.0f} bytes written at DRAM, {counters['dram_peak']:.2f}% of peak sustained throughput. This profile is not a latency sample.

File-process PyTorch high-water marks: {m['peak_allocated_bytes']/2**30:.2f} GiB allocated, {m['peak_reserved_bytes']/2**30:.2f} GiB reserved. They include shared setup and all arms, not per-engine peaks. [Between-clip telemetry](../results/retest/files/telemetry.jsonl) has {data['telemetry']['observed']} samples. Clocks were not locked.

### Separate short online diagnostics

The high-level API, stock text and the new single launch agreed on {data['online']['decisions']} demo IDs with SDPA for the incremental audio encoder only. A 200-tick unpaced burst and a **separate** instrumented 200-tick CUPTI run used the five original engine types. Active s/h is the union of device kernel, copy and clear intervals across the online pipeline, scaled from 16 seconds of steady audio. It is not a wall-clock hour or a decoder event total. [Online samples](../results/retest/online-check.json) · [Activity counts](../results/retest/active.json).

| Engine | Burst decoder p50 ms | Burst service p50 ms | Active s/h |
|---|---:|---:|---:|"""
    )
    for name, sample in data["online"]["samples"]["burst"].items():
        out.append(
            f"| {LABELS[name]} | {sample['decoder_ms']['p50']:.3f} | {sample['service_ms']['p50']:.3f} | {data['active'][name]:.2f} |"
        )
    if data["decoder"]:
        d = data["decoder"]
        selected = d["selected"]
        e, l, h = delta(d["paired"][selected])
        out.append(
            f"""
## Secondary five-arm replay

After completing the protected file comparison, we repeated the original three-context protocol for the new build. This supplementary test does **not** add the incumbent or compact graph to the five-arm tape. Paired reduction versus the separately selected {LABELS[selected]}: **{e:+.2f}%** [{l:+.2f}, {h:+.2f}]. Same 60 randomized blocks of 100 steps per arm, {d['measured_events']:,} timed steps in total. All controlled IDs matched. [Event records](../results/retest/decoder/events.jsonl) · [Control selection](../results/retest/decoder/calibration.json) · [Short-step sums and host submission times](short-attention.md).

The interval above resamples paired blocks within each context, as in the [first protocol](report.md). These are **decoder CUDA events**, not file timings. The longer contexts use repeated teacher inputs. Each row pools 2,000 steps; p95 and p99 use nearest rank. Useful GB/s divides modeled BF16 traffic by event duration. Event seconds per audio hour scale the total event time to 45,000 nominal ticks, not a measured GPU busy time.

| Text positions | Engine | Median ms | p95 ms | p99 ms | Useful GB/s | Event s/h |
|---|---|---:|---:|---:|---:|---:|"""
        )
        for bucket, table in d["contexts"].items():
            start = STUDY["buckets"][bucket]
            for arm, row in table.items():
                out.append(
                    f"| {start:,}–{start+99:,} | {LABELS[arm]} | {row['median_ms']:.4f} | {row['p95']:.4f} | {row['p99']:.4f} | {row['useful_GB_s']:,.1f} | {row['event_seconds_per_audio_hour']:.2f} |"
                )
        out.append(
            """
| Paired control | Block medians won by one launch | Latency reduction [95%] |
|---|---:|---:|"""
        )
        for name, stat in d["paired"].items():
            est, low, high = delta(stat)
            out.append(
                f"| {LABELS[name]} | {d['block_wins'][name]}/60 | {est:+.2f}% [{low:+.2f}, {high:+.2f}] |"
            )
    else:
        out.append(
            "\nSecondary five-arm decoder replay: not run. No sustained latency inference for the new build."
        )
    out.append(
        f"""
There is no second wall-paced deployment claim. The original long-run evidence belongs only to the first engine. All results describe one device and one split, not a universal comparison with other serving stacks.

Execution revision `{f['revision']}`. Retested extension SHA-256 `{f['runner_binary']}`; original `{f['incumbent_binary']}`.

Recheck locally: `python3 -B -m bench.retest_metrics` and `python3 -B -m bench.file_report --check`."""
    )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=ROOT / "results/retest")
    ap.add_argument("--first", type=Path, default=ROOT / "results/pro")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    result = analyze(args.folder, args.first)
    for f, t in [
        ("file-retest.md", render(result)),
        ("file-retest.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
    ]:
        path = ROOT / "docs" / f
        if args.check:
            if path.read_text() != t:
                raise SystemExit("stale report: " + f)
        else:
            path.write_text(t)
    print(
        "retest file primary win:",
        result["score"]["primary_win"],
        "lowest median:",
        result["score"]["lowest_median"],
    )
