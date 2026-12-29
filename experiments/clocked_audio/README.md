# Packet phase on the installed Ordered4 client

Separate **development diagnostic**, not a change to V5, the shipped client or its defaults. One LibriSpeech dev-clean debug recording, `1673-143396-0006` (254,720 mono samples at 16 kHz, 15.92 s). No speaker holdout, word timings, WER, microphone or network claims.

[Measured results and limitations](RESULTS.md) · [Pull live audio in phase](capture.md) · [Archived clocks](../../results/clocked_audio/clocked/)

From this checkout, CPU-only with Python 3.12 and NumPy 2.2.6: `python -B -m experiments.clocked_audio.verify`. This checks the exact published inventory, including the installed demo and 480 + 48 strict replay. Use the separate `clocked.py --check` command below for a fresh run.

## Fixed protocol

- Same resident Ordered4 v1 graph, BF16 model, cached CPU frontend, 480 ms delay and direct `full` decoder, factor/file policy 3. One ordinary `bench.live_replay.Client`; no changes to `Session`, callbacks, word markers or decoder. As in audio.sass `experiments/ordered4/paced.py`, warm up with two full untimed bursts, resetting before the second and each paced visit. Here both bursts use Ordered4. Six pairs in order **NA, AN, AN, NA, AN, NA**. No retuning, trial removal or replacement of slow visits.
- N = 320 samples per packet (796 packets); A = first 200, then 320, last 120 (797). Both end at real EOF. The spawned producer, adapted from [live_next](../live_next/source.py), waits until `origin + exclusive_end × 62,500 ns` **before** each PCM read. It never rebases or waits for decoder acknowledgements. Bounded 256-message queue, nonblocking PCM puts. This controls release to the client, not OS or codec read-ahead. It requires control at the sender; splitting a packet after arrival cannot do this.
- **Primary:** host ID availability minus the *required sample's* scheduled time. Report nearest-rank p50/p95/p99 and whether p99 is strictly below 15 ms per visit and pooled separately by arm. Count ticks below, at or above, and strictly over 80 ms. Exclude prefill and drain: 191 steady decisions per visit. Required exclusive end for index `i ≥ 1` is `(7 + i) × 1280 + 200`, so N has 7.5 ms of steady packet rounding, A zero. That is arithmetic, **not** a measured speedup. Prefill is at 9,000 samples; 17 drain decisions follow EOF.
- Secondary: 48 nonempty, non-draining **commit callbacks** per visit. Time at `Client.receive` minus (a) sender ready just before enqueue, (b) required sample due or (c) enabling packet due. Include real queue and compute delays. These are decision-relative, **not acoustic word-end latency**. Also report sender jitter (ready minus packet due), transport, service, delivery, visible text, finalization and drops.
- Effects are pooled N minus pooled A, in ms; positive favors A. At p95 and p99 resample six **whole pairs** with replacement, pool again with multiplicity, use nearest-rank 2.5/97.5 percentiles of 10,000 shared multinomial draws (`numpy.random.default_rng(20261227)`, as in `audio_sass.statistics.paired`). Intervals describe repeat variation here, not generalization across speakers or machines.

## Run

First run the [Ordered4 install and demo](https://github.com/infinityscroll/audio.sass/tree/72df841fa3889948d9cf30df1926ae997c407693/experiments/ordered4#install-and-replay-on-the-measured-hardware-class) with `AUDIO_SASS_WHEELS` pointing to the [two released wheels](https://github.com/infinityscroll/audio.sass/releases/tag/ordered4-v0.1.0.dev1), not locally repacked ZIPs. Keep the printed `O4_ROOT` and `VOX_DATA` exports, installed `install_check.py` demo receipt, native build, local model and both public debug FLACs. This requires Linux x86-64, one RTX PRO 6000 Blackwell Server Edition, Torch `2.15.0+cu132`, the patched `d6dbb708a17232048d2476b2d3917b0732c4cb13` Voxtral export and its standard decoder and audio-ops builds. The two released wheels (`audio_sass` `1.0.0.dev6`, `audio_sass_ordered4` `0.1.0.dev1`) must be installed inside that venv. Do **not** add this repository or any audio.sass source tree to `PYTHONPATH`. Only `clocked.py` needs to be staged.

```bash
# In the public source checkout; use the absolute script path after staging.
probe="$PWD/experiments/clocked_audio/clocked.py"
V="$O4_ROOT/vox"                       # prepared patched export, NOT this checkout
export VOX_DATA=/absolute/verified-data # contains model/ and audio/
export VOX_ROLE=development VOX_LIVE=1 VOX_PHASES=0 VOX_FILE_POLICY=3 VOX_FACTOR=3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$V:$V/.build/current" PYTHONNOUSERSITE=1
export USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
out=/absolute/fresh-clocked-directory
"$V/.venv/bin/python" -BuP "$probe" --build "$O4_ROOT/native" \
  --installed "$O4_ROOT/receipts/demo.json" --out "$out"

# Offline: Python 3.12 and NumPy (reference version 2.2.6); no Voxtral, model or GPU.
python -BuP "$probe" --check --out "$out"
python -BuP "$(dirname "$probe")/test_clocked.py" -v
# Optional ~33 s real-clock CPU smoke, with SoundFile, NumPy, both debug files
# and the patched export on PYTHONPATH as above. Real Client and Session;
# deterministic fake decisions only, no Torch or device claims, writes no results.
python -BuP "$(dirname "$probe")/test_clocked.py" --smoke
```

Expect roughly 3½–4 minutes on a prepared machine (191.04 s of input alone). A fresh directory is mandatory. `plan.json` pins script, design, demo, binary and package digests. `warmup.json` and `visits.jsonl` retain graph counts, cursors and output digests, **not** text, IDs, PCM or machine identifiers. At runtime compare the actual IDs, callbacks, text and stop to the burst, check released output digests, both PCM hashes, every packet, binding and replay coverage. Any disagreement, input loss or failed check invalidates the attempt; do not publish an incomplete directory. A slow valid result is **not** an integrity failure.

`summary.json` binds the three inputs by hash. `--check` recomputes clocks, gates and paired statistics from them; this checks consistency, not independent authentication of the machine or re-decoding from hashes. Preserve the exact script and raw files. Time columns are integer ns relative to each source origin; `origin_offset_ns` is relative to the start of the visit series. Array columns:

- `packets`: exclusive end, due, before read, ready, dequeued.
- `ticks`: index, required end, draining, required due, packet due, ready, dequeued, begin, host ID, delivered. The four source times are null on drain.
- `events`: index, kind, nonempty, draining, real samples, host ID time, receipt. The last tail commit and final event follow the last tick callback.
