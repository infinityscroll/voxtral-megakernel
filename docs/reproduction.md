# Reproducing the experiment

Use the checked-in results to audit the arithmetic and statistics without a GPU. Use an existing, authorized Linux GPU machine for a fresh hardware measurement. None of these scripts rents a device or publishes anything.

## CPU only

Python 3.12, standard library, no CUDA import, network or checkpoint:

```bash
scripts/cpu.sh
python3 -B -m vox.contract --position 8191 --minutes 15
python3 -B -m vox.oracle
python3 -B -m bench.report --check
```

For the [follow-up](file-retest-reproduction.md) use `python3 -B -m bench.retest_metrics`, `python3 -B -m bench.file_report --check`, `python3 -B -m bench.retest_explorer --check` and `python3 -B -m bench.short_replay --check`. These use only the read-only result records in this checkout. Run the report commands from the current evidence tree, not a historical CUDA checkout.

`bench.report` with no `--check` rewrites the Markdown, SVG and JSON summaries in `docs/`. It checks recorded identities, numerical gates, event counts and block order, graph selection, paired arrays, file passes, transcripts and per-tick accounting. This is not hardware validation. Re-parsing actual profiler exports requires the separate raw capture bundle, as described in [trace.md](trace.md).

## Clean GPU path

The first experiment ran at `e40d57a20d716ab6bf08d4491f5f0abe2b62565a`; the follow-up ran at `7f9c9db3be98c0c1d314f98d4ac9db659faddddd`. For the matching public source, use the [revision map](source-map.md): the first build is `e40d57a` and the follow-up is `9e7adab`. Use a clean worktree at the corresponding **public** revision. The current tree ships both schedules and additional reporting tools. A rebuilt module is a new binary, even on the same hardware, unless its SHA-256 matches. A plain source tarball does not include Git history.

One visible SM 120 NVIDIA GPU. The tested machine was **one RTX PRO 6000 Blackwell Server Edition**, Linux x86-64, driver 620.70.10. Use the study’s image `docker.io/pytorch/pytorch:2.15.0-cuda13.2-cudnn9-devel` with CUDA 13.2.2, PyTorch 2.15.0+cu132 and Python 3.12.3. The tag alone is not a guarantee against upstream image drift; compare the [observed environment](../results/pro/environment.json). Provide `uv` (tested 0.13.6), `nvcc`, `cuobjdump`, a C++17 host compiler, CUDA headers, CUPTI, Compute Sanitizer, Nsight Systems and Compute with access to performance counters. The loader uses the image’s PyTorch and [version-pinned additional packages](../manifests/linux.lock). `uv` installs them into an isolated project virtual environment with access to the base image. No runtime downloads of vendor model code or third-party replacement kernels.

Allow at least 15 GB of free disk **in addition to the container**, and enough time for the wall-paced sessions. The 32 GB consumer card is not validated by the server-card run. A different GPU or library may choose different reduction orders. Stop if a gate fails; never transplant an evidence file into a different build.

```bash
# From a clean Git checkout, at the repository root
export VOX_RUN="$PWD/.runs/independent"
scripts/reproduce.sh
```

This wrapper runs the steps below. The study used the steps separately to allow inspection and off-machine copies between them. Do **not** run both sets of instructions into one directory.

```bash
export VOX_RUN="$PWD/.runs/independent"
scripts/setup.sh
source scripts/env.sh
python -m vox.assets model
python -m vox.assets audio
scripts/qualify.sh
scripts/evaluate.sh decoder
scripts/evaluate.sh files
scripts/evaluate.sh stream
```

The [pinned model](../manifests/study.json) is the HF `model.safetensors` conversion, not `consolidated.safetensors`. Download the 8,859,446,848-byte checkpoint from Hugging Face **on that host**. The assets command verifies all six model-side files, including SHA-256 `e745e4902df6a4c48f29f2f8dc1f6d0fb4cc73c7156bc45923451a5bcdfcd1d6` for the weights. It refuses a changed local file. The [audio manifest](../manifests/audio.json) pins the dev-clean archive and 35 selected public FLACs; only the listed audio files are unpacked. The three tuning/debug speakers and 32 validation speakers are disjoint. Run `python -m vox.assets metadata` for only the processor files, not the checkpoint.

`VOX_RUN` is the output directory, `VOX_DATA` defaults to `.data`, and both should be absolute when overridden. Git supplies the runtime revision; the source-only GPU deployment used `git archive` of the benchmark, kernels, tests, manifests and scripts and a `.revision` file containing that archive’s commit. Never reuse `.revision` after editing. Leave the build, reference, wall-clock policy and device unchanged through all comparisons.

### Demo and controls

The qualification script does a fresh build, checks both synthetic shapes, executes the real teacher and free rollouts, saves a demo, captures four traces, repeats their counts via CUPTI and runs short smoke and diagnostic jobs. The first demo produces `demo/full.json`, including every ID and the actual stop reason. To repeat only the demo on an already qualified build, use a fresh output directory:

```bash
source scripts/env.sh
source scripts/selected.sh
VOX_RUN="$PWD/.runs/extra-demo" python -m bench.demo --mode full --factor "$VOX_FACTOR"
```

Available demo modes: `stock`, `graph`, `graph-layer`, `layerwise`, `full`, `hf-generate`. The high-level `hf-generate` check uses a different incremental audio execution and is not a substitute for the controlled `stock` file measurement. A free-form speech file can be decoded through the controlled Python driver when the pinned environment is active:

```python
import torch
from vox.runtime import Study

with torch.inference_mode():
    session = Study(factor=3)  # explicitly requested and checked; not a device claim
    result = session.run('full', path='/path/to/public-mono-16k.flac')
    print(result['text'], result['ids'], result['stop'])
```

This example expects the short, mono, 16 kHz file regime used here. It is not a server. Use `bench.streaming` for the separate PCM-chunk experiment.

### Evaluation and evidence

`decoder` runs 20 paired blocks of 100 steps per context per arm, plus warmups and graph calibration. `files` runs 32 clips × five arms × three measured passes after one warmup each. `stream` runs four **sequential** 15-minute sessions: `full`, the selected graph, `stock` and `layerwise`. To measure the additional nonselected graph, run a separate command after those four, substituting its actual mode:

```bash
python -m bench.streaming --mode graph --factor 3 --pace --ticks 11250
```

`graph` is the additional mode only if `graph-layer` won calibration. Each session requires 900 seconds of scheduled audio time plus setup. There is no reset at clip boundaries. The two-minute-equivalent fast replay and short bursts are diagnostics, not substitutes for the 80 ms clock.

To render a fresh completed study separately from the shipped tables, use `python3 -B -m bench.report --input "$VOX_RUN" --output "$PWD/.runs/my-report"`. The development-history table still describes this repository’s historical calibration data. The offline checker accepts raw `*.json` or archival `*.json.gz` streaming files. A new stochastic timing result is not expected to reproduce the same decimals or even the winner. Regenerate the evidence from scratch if the board, model, precision, scheduler or binary changes.

The public checkout excludes downloaded weights, recordings, virtual environments, raw profiler reports and builds. Before removing a transient machine, move every needed output and log to durable storage and verify individual hashes against the original machine. The locally kept private archive is described in [results](../results/README.md).
