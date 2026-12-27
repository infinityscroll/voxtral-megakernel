# Voxtral long text cache: CPU-only source audit

No indexing mismatch found for the expected complete prefix. **One malformed-input gap:** the unmodified `Native.start` host method accepted a synthetic 25-layer prefix reporting length 39 and advanced to position 39 without touching layer index 25 ([evidence.txt](evidence.txt)). `vox/runtime.py:321–346` validates per-tensor shape and length, not layer count. A reused workspace could expose stale history in the absent layer. This is not evidence that ordinary pinned HF prefill produces a malformed prefix. Future hardening: validate `len(cache.layers)==L` before copies, validate all shapes before mutating the workspace, and reject missing layers in a CPU regression. No candidate edits.

## Reproduce

```sh
cd /path/to/voxtral-megakernel
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python3 -BS experiments/text-ring/check.py
python3 -BS -m unittest -v tests.test_layout tests.test_oracle tests.test_stream
```

[evidence.txt](evidence.txt) includes source hashes, 17 probes, dispatch and injected failures. 24 CPU development tests passed, including packet layout, small-model recomputation through wraps and stream accounting. No checkpoint, speech, external service, GPU, build, or timing used. No direct execution of C++/CUDA. `check.py` extracts just selected real `Native` methods by AST, supplying symbolic tensor slices, cursor cells, and dispatch spies. Device operations are **modeled**, with selected source-string anchors, not automatically translated. Fake planes check time slices, not torch strides/copy behavior. Arithmetic checks are not BF16 parity.

## Source and invariants

- `cuda/decoder.h`, `decoder.cu:40–58,147–185,254–281,308–396,417–456`, `bindings.cpp:29–49`, `attention.cuh:84–125,219–390` are the relevant path, not the `step.cuh` smoke implementation. Modes 0/1/4 use one, 26 or 13 cooperative ranges covering layers 0..25, respectively. Embedding only at first=0, selection only at end=26 (block 0, thread 0 publishes token and increments cursor). Project precedes attention through cooperative publication or same-stream node order. Captured layer/pair reuse modes 1/4. Ordinary graph mode 2 has 3 + 6×26=159 nodes. Optional compact policy mode 3 uses 3 + 5×26=133 only at p<128, then host selects ordinary graph; not available with file policy −1. Graph tests mock capture and replay, not launch proof.
- `vox/runtime.py:140–148,224–230,266–375` materializes absolute RoPE rows; `p & 131071` is identity for legal p. Host checks sequence order and exhaustion, not synchronized device cursor equality. `bindings.cpp` validates host p for direct submission, not a device/host equality check. Injected device drift is rejected by the independent checker, **not** by `Native.step`. Graph controls read a pointer, not the position passed at capture. `vox/contract.py` and `stream.py:53,99`: default 39-token prefix includes p=38; p=39 is first ordinary cached input. Position 131071 is legal at native level, not necessarily reached under offline `can_generate`'s total-length stop.
- Import last min(p,8191) rows; append at p mod 8192. Each projected K half-pair and adjacent V pair owns distinct columns. Per-layer `[K,V]` planes are disjoint. K offset `slot*1024+c`, V `((c//8)*8192+slot)*8+c%8` for stripe 1. Query head h uses group h//4. The full-window MMA warp produces 16×4 valid scores; each of 512 eight-column context tiles reads the appropriate V stripe. The checker factors time tags, layer/plane base, column mapping and tile ownership instead of allocating the cache. Independent chronological expectations match sequential tag updates through p=131071 and cold imports at probes, including [1,8192], [8193,16384] and [122880,131071]. Corrupt stale/future K and V, missing denominator work, duplicate PV work, modulo RoPE and out-of-order positions were caught.
- There is **no stored split-LSE** in this decoder. The denominator uses 32 chains up to 2048 entries, otherwise 1024 logical chains reduced via 32 warps' partials. At n=8192 each virtual worker owns eight scores; 32 PV workers per column take four-row packets every 128 rows. Coverage checked independently for each probe (schedule specialized to probe lengths), plus FP64 stable split-logsumexp identity on synthetic scores. This does not establish actual reduction rounding, synchronization, race freedom, graph replay, logits, or model quality.

## Future traffic hypothesis only

At n=8192 one BF16 plane across all layers is `26*8192*1024*2` = 416 MiB. `traffic()` counts 832 MiB useful KV read and 104 KiB append per step. Full-window MMA source loads K once across four siblings, but PV tiles request V separately for each sibling. Thus **2,080 MiB logical KV loads** (416 + 4×416), not measured DRAM. A future full-window-only paired-sibling tile could load each V scalar once for two distinct BF16 probability rows and keep two independent FP32 FFMA chains with identical per-head reduction order: **1,248 MiB** (416 + 2×416), saving 832 MiB logical loads, unchanged 104 KiB KV writes. No need to change scores, KV layout or cursor. This would require two 16 KiB shared probability rows plus reduction storage instead of one, more registers, and halve PV tile count; occupancy or existing L2 reuse could erase any benefit. Validate separately with bitwise layer/score/logit checks around wrap and measured occupancy, L2, DRAM and end-to-end timings; not an application speedup claim. No implementation proposed for the frozen study.



## Reject malformed history before the first workspace write

This is a separate hardening experiment. The recorded replay check pins `vox/runtime.py`. The measured inference path and historical inputs have **not** been rewritten. All actual model prefixes in this study come from the pinned processor and prefill, not from user-provided caches. Do not import unchecked caches through the low-level research API. A newly qualified release should include [the atomic validation patch](prefix.patch).

The added CPU regression uses the real host method, 26 layers, a shortened ring and BF16 tensors. Its negatives cover short/extra layer lists, late wrong K/V shapes, a missing field, meta tensors, wrong length and invalid cursors. It checks preflight rejection before any write, **not** rollback after a runtime device error. Valid, wrapped and empty prefixes are also checked.

```bash
# Run from the clean repository root with the pinned Python dependencies.
set -euo pipefail
work=$(mktemp -d)
git archive HEAD vox tests manifests | tar -xf - -C "$work"
patch="$PWD/experiments/text-ring/prefix.patch"
(cd "$work"; git apply --no-index "$patch"; OMP_NUM_THREADS=1 python -B -m unittest -v tests.test_native_prefix)
```

Three tests must run and pass, not skip. Repeat all model, cache, launch and paired timing checks on a newly authorized device with a **new** source lock before using this patched copy for any release. Do not reissue old results under the patched source digest.
