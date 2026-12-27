# Replaying the independent file study

The [second design](file-retest-design.md) is a new comparison on new speakers. Keep the original `dev-clean` run, its code and all its output immutable. In particular, do not use the new build to re-score or tune on those 32 speakers. The main experiment and the follow-up have different measured revisions and slightly different questions.

## Data separation

`manifests/file-retest.json` fixes the deterministic speaker selection, eligibility, policy choice, arm order and statistic. `manifests/retest-audio.json` records the resulting 32 `dev-other` files (210.15 s). The predeclared selection uses only the sample count in the FLAC header, IDs and a fixed SHA-256 ordering; labels and content are not used to rank clips. SHA-256 of the independent archive: `12661c48e8c3fe1de2c1caa4c3e135193bfb1811584f11f569dd12645aa84365`. Both sets are from [OpenSLR](https://www.openslr.org/12/), CC BY 4.0. The two lists have no speakers in common. The three original development files supply calibration and debug checks; `test-clean` is not used.

```bash
# Check only the frozen manifest, without retrieving any speech.
python3 -B -c 'from bench.cohort import frozen; print(len(frozen()["clips"]))'
# Optional data preparation on the GPU host; writes only listed public FLACs.
python -m bench.cohort
```

Do not invoke the one-time `--freeze` command on an existing manifest. The lab verified the publisher’s checksum and independently pinned SHA-256 before any model evaluation. The GPU loader rechecks the archive and each selected file.

## Two worktrees, one device

Use the [same Linux SM 120 environment](reproduction.md) for both. Use a fresh build directory for the follow-up. PyTorch’s native tensor metadata interface is version-specific and needs **C++20** for the host translation unit on this stack. `nvcc` still compiles the CUDA unit as C++17. The build reads the installed PyTorch ABI flag, uses the current stream and validates each input’s size, placement, stride, type, alignment and aliasing on every invocation. No code reads or modifies an authenticated user workspace.

### Run the new kernel without the original binary

The follow-up implementation and cohort were fixed at `7f9c9db3be98c0c1d314f98d4ac9db659faddddd`. Check out `9e7adab5accd2596de669c04cb08e30653a9db59` for that [public revision](source-map.md). The current tree also contains that CUDA source. Use a clean, separate Linux worktree and output directory, not the first study’s directory. The following commands reproduce **calibration, qualification and one full-launch demo** without needing any private binary or test-cohort recordings. A new calibration can legitimately choose a different schedule.

```bash
export VOX_RUN="$PWD/.runs/new-qualification"
scripts/setup.sh
source scripts/env.sh
python -m vox.assets model
python -m vox.assets audio
for stage in build select qualify; do scripts/file-retest.sh "$stage"; done
cat "$VOX_RUN/demo/full.json"
```

To try just the specific vectorized schedule measured here, use the following **instead of** the loop, after the same setup in a clean worktree. It does not claim a full study or substitute for the qualification suite.

```bash
source scripts/selected.sh
VOX_FILE_POLICY=3 scripts/build.sh
python -m bench.device_smoke
python -m bench.demo --mode full --factor "$VOX_FACTOR"
```

### Run the full comparison

For the first build, use `git worktree add --detach ../voxtral-first e40d57a20d716ab6bf08d4491f5f0abe2b62565a` from the Git repository and run the [original setup and qualification](reproduction.md) there. Keep that checkout intact. The archive path in the following example is the keeper's already verified, trusted original study. Do not load a shared library from an untrusted source.

```bash
# The first binary and its successful run must be preserved before proceeding.
export VOX_INCUMBENT_RUN=/path/to/first/.runs/release
export VOX_INCUMBENT_SO=/path/to/first/.build/current/_vox.cpython-312-x86_64-linux-gnu.so
export VOX_RUN="$PWD/.runs/file-retest"
# Use fully verified public inputs. No model downloads are needed if shared.
export VOX_DATA=/path/to/verified/public/data
scripts/setup.sh
source scripts/env.sh
scripts/file-retest.sh all
# Optional, separately reported five-arm decoder measurement:
scripts/file-retest.sh decoder
```

`all` runs `build`, `select`, `qualify` and `files` in order. Individual stages are also accepted. The measured run invoked those same stages separately. Building can compile the four trial binaries concurrently, never time them concurrently. Each trial uses the same matrix packets and the selected BF16 reference reduction orders. `select` measures the original calibration recording only. Selection is written to a fresh directory, then a symlink selects the actual winning bytes. `qualify` verifies the digest, reruns the checks and additionally exercises short attention at all lengths 1–128 and a compact graph that changes from 133 to 159 nodes after key count 128. Production sanitizer positions include 39, 64, 126, 127, 128 and 8193. A changed decision, missed bound, dropped event or trace mismatch does not earn a passing result.

The designated incumbent for this experiment is the original first study’s hash-verified library, not a recompilation or a reimplementation of its schedule. This is intentional: do not substitute another module to make this test pass. On a new machine, make a separately identified replication: generate and qualify your own first binary at the exact first revision, pin its digest in a **new copy** of the comparison design before calibration, and regenerate the dependent manifest hash while retaining the cohort. The checked-in experiment must remain tied to its original binary. No original `.so` is shipped in Git.

`bench.retest_metrics` reconstructs the calibration choice, effective hashes and time order, requires all seven arms × 32 speakers × five measured passes, then resamples speakers, not individual timing repetitions. This CPU audit requires only the transferred result records. No retest wall-clock streaming outcome should be inferred from the first binary’s 15-minute runs.
