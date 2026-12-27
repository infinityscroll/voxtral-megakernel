# Source with bash. Fixed before decoder/file evaluation on the PRO 6000.
# Three is a requested policy, never an assumed occupancy or SM count.
export VOX_MIN_CTA=3 VOX_FACTOR=3 VOX_PREFETCH=5 VOX_STRIPE=1
export VOX_DOT_UNROLL=4 VOX_VALUE_GROUPS=32 VOX_VALUE_UNROLL=4
export VOX_HOIST=1 VOX_SHARED=2 VOX_WEIGHT_POLICY=2 VOX_WARP_ROUND=2
export VOX_HEAD=0 VOX_SPILL=0 VOX_PHASES=0
unset VOX_TRIAL
