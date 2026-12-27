# Board B encoder: one candidate for a future study

**Test a direct ring view during fill only.** It removes 4,768 layer gathers in the 200 steady decisions and presents the same chronological BF16 K/V elements and exact attention width on CPU. This changes head stride and is not a proven CUDA optimization or a replacement for the frozen encoder.

Reproduce from the checkout root. Use the pinned CPU PyTorch environment for the second command:

```bash
python3 -BS experiments/direct-fill/analyze.py /new/path/to/ticks.csv
OMP_NUM_THREADS=1 python -B experiments/direct-fill/check_layout.py
```

 [evidence.txt](evidence.txt) gives input hashes, counts and means. [ticks.csv](ticks.csv) pairs width and graph ID with encoder phase time and estimated logical gather bytes. Read-only chosen development data, full decoder and cached frontend matched, no new runs of the model. Exclude prefix and 17 drain decisions. Graph IDs are local to each trace; each arm has **149 distinct fill graphs and a separate full graph used 51 times**.

## Recorded time, not kernel attribution

Mean milliseconds per decision in instrumented live profiles. “Wall” divides window wall time by decisions, including gaps. Encoder host time overlaps GPU work; do not add it. Resident numbers are separate 12-block medians of window mean decision times, not encoder measurements.

|Arm/window|Encoder GPU union|of which kernels|Encoder host|Decoder GPU union|Wall|Resident|
|---|---:|---:|---:|---:|---:|---:|
|Exact fill|5.154|5.125|0.393|4.866|10.776|10.613|
|Fused fill|3.949|3.926|0.294|4.882|9.414|9.191|
|Exact full|5.754|5.731|0.459|4.980|11.773|11.344|
|Fused full|4.529|4.507|0.225|4.997|10.100|9.864|

The encoder GPU difference is 1.205 ms fill and 1.225 ms full. Fused fill rises from 3.534 to 3.790 to 4.091 to 4.416 ms across widths 160–308, 312–460, 464–612, 616–752 (38/38/38/35 ticks). Width and time advance together; this doesn't isolate the effect of width.

|Width|Ticks|Exact → fused encoder kernel count per tick|Net reduction|
|---|---:|---:|---:|
|160–744, divisible by 8|74|1737 → 865|872|
|164–748, 4 modulo 8|74|1801 → 865|936|
|752|1|1739 → 867|872|
|753|51|1802 → 867|935|

* Both independent `audio-graph-trace.json` reports corroborate the full count. Each arm still has 64 memsets and 2,048 B H2D per tick. Fused encoder memset time averages ~0.022 ms. Empty D2D memcpy lists do not count copy **kernels**. Nsight reports driver compatibility and possible partial collection warnings.
* The width-independent reduction accounts for most of the eliminated count. The 64 extra kernels at alternate widths disappear, consistent with prealigned additive bias in `bias_for`, not proof of specific kernel names. `vox/fused_graph.py` and `cuda/audio_ops.cu` show one kernel per custom RMS (65), joint Q/K RoPE (32), and SiLU × up gate (32) instead of composing those operations; bias is prepared outside replay. The profiles do **not** expose individual encoder kernel names/times. Neither a split of the 872 by operation nor a ranked time bottleneck is identifiable.
* Remaining source calls per tick include 224 layer projections (7 × 32), 129 custom ops, 64 residual adds, 64 indexed K/V writes, 32 chronological gathers, 32 SDPA calls, plus embedding, rotary tables, adapter and state updates. These are not one-to-one trace node counts. The +2 at 752 is consistent with the first slot add/remainder. Both gather and SDPA scale with width; neither has a measured time here.

## Logical payload, not DRAM counters or predicted milliseconds

`_State.update` packs both planes every layer. Counting reads and writes gives `2 × 2 planes × 32 layers × 32 heads × 64 lanes × 2 bytes × cols = 0.5 MiB × cols` per tick: fill 228 MiB mean (35,622,223,872 B total), full 376.5 MiB (20,134,232,064 B total). Four-row append is an additional 2 MiB per tick. Excludes indices, transaction effects, SDPA itself, and other operations. Even complete elimination of fill packing would leave full packing and append intact, and backend repacking could undo savings.

## Experimental sketch and limits

`sketch.py` supplies a mixin for `class ExperimentalState(DirectFill, FusedState)`. Prefix restores identity slots. Widths 160…752 write the last four positions directly; only **after** the 752 attention call does `forward` rotate by three. The 753 view then needs slots 3…752,0…2 and subsequent rotations by four, so keep the original gather there. Synthetic setup can have rotated slots before fill; direct fill ignores these and does not rely on a synthetic identity. Runtime requires the normal prefix seed. No padding, new graphs, masking or rotary changes.

`check_layout.py` extracts actual `_State.forward/update/ordered` via AST, probes one layer with all heads/lanes using CPU raw BF16 patterns, compares packed reference, direct view and independent chronological stream, checks backing ring, cursors and transition, then reseeds stale storage. Passed 200 and 217 continuations. This is an indexing test, not model parity. `_State.forward` intentionally packs to HF contiguous layout; the new head stride is 48,192 rather than `64 × cols`. If contiguous strides are mandatory, reject this variant. A future authorized study must check dispatch, hidden copies, every-width bit parity through encoder/adapter and cache, capture/replay/reset correctness and separate uninstrumented timings. No speed claim or locked-source changes.
