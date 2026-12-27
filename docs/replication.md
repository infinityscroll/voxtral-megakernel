# Independent Voxtral file replication

Rebuild **both** public revisions on one desktop RTX 5090. This is a new experiment on 32 *previously evaluated* dev-other speakers, not a fresh holdout or a live-client measurement. The [archive gate](file-retest-reproduction.md#run-the-full-comparison) still requires the exact original binary. The replica never calls that gate with a substitute.

**Status:** CPU archive dry run and synthetic gate tests exercised. GPU builds, qualification, file timings and verification of a complete new GPU run are **untested**. No hardware is provisioned.

## Commands

From outside a full Git clone, with Python 3.12 and Git:

```bash
repo=/absolute/path/to/voxtral-megakernel
work=$(mktemp -d)
"$repo/scripts/replicate.sh" plan "$work/preview"
cat "$work/preview/plan.json"
```

`plan` exports and hashes both sources and checks the manifests. No installation, network, CUDA or model. A missing commit fails rather than using HEAD. `plan` and `run` each require a **new** directory name under an existing parent outside the clone.

For `run`, use an authorized, dedicated RTX 5090 and the [Linux x86-64 stack and profiler permissions](reproduction.md#clean-gpu-path): Python 3.12 with PyTorch 2.15.0+cu132, `uv`, CUDA 13.2.2 (`nvcc` V13.2.86), C++20, CUPTI, Compute Sanitizer, Nsight Compute and Nsight Systems **2025.6.3.541**. Start in the base image without activating another project. Allow roughly 25 GB beyond the image including 9.5 GB of public inputs, and tens of minutes plus downloads (estimates). Four trials compile concurrently. The [historic file process](file-retest.md) reserved 16.43 GiB on a different GPU, not a bound on qualification memory.

```bash
out=/mnt/experiments/voxtral-replica-01  # persistent path, no spaces or colon
"$repo/scripts/replicate.sh" run "$out"
"$repo/scripts/replicate.sh" verify "$out"     # CPU only; never loads the binaries
cat "$out/files/metrics.json"
```

Default cache: `$out/data`. To reuse complete inputs read-only, append `--data /path/to/cache` to `run`: `model/` (six pinned files including HF `model.safetensors`), `audio/` (35 dev-clean FLACs), `dev-other/` (32 FLACs). Missing or mismatched cached inputs fail. Setup can still download Python dependencies. On failure retain the directory and inspect the named stage log. Do not resume into it, replace a failed winner or retune on these files.

## What the gate checks

1. `git archive` exports only `bench`, `cuda`, `manifests`, `scripts` and `vox` at [public revisions](source-map.md) `e40d57a` and `9e7adab`. Each has a separate `.revision`, `.venv`, `.build` and `run/`. `plan.json` pins full commit IDs, source and driver hashes. No historical file is patched.
2. The first `scripts/qualify.sh` builds and qualifies the incumbent. The candidate's `scripts/file-retest.sh build` builds four policies. **Before candidate calibration**, `design.json` pins the new incumbent and trial digests, model, factor 3 and order. `cohort.json` binds the new design hash, retaining every clip. The unchanged `select` subroutine records its own historical template digest. The replica checks that digest, the calibration clip, policy order, eligibility and median choice. Only the selected bytes are requalified. Vector is not assumed.
3. `files/manifest.json` binds both proofs, selection, design and cohort before timing. Checks include physical board and software identity, actual loaded plans, residency, replay, caches, sanitizer logs, raw Nsight hashes, independent CUPTI counts and the compact control. All arms use the candidate's archived `Study`, weights and workspace. Time includes file read through text and synchronization. Setup and graph capture are separate in `files/runtime.json`.
4. `files/timings.jsonl` includes 224 warmups (`rep = -1`) and 1,120 timed files. Seeded seven-arm cycles use six different strides per speaker with a common final arm per speaker. Including cross-pass predecessors, each directed pair occurs **26 or 27 times** (incumbent → full: 26, historically 138). The gate checks actual order, IDs, stops, positions, audio bounds and text. It recomputes normalized WER, the median of 32 within-file medians of five passes, and 10,000 paired speaker resamples. Primary win: exact parity and lower 95% endpoint of `1 − full / 159-node graph` above zero. Speedup is `control / full`. Verification does not require a win.

Keep raw output **private**: historical profiler tools record machine IDs and process environments. Copy hidden files and symlinks intact; completed build links are relative. `data/` and both `.venv/` directories are unnecessary for offline `verify`. Verify the transferred copy with the same driver before removing the machine.
