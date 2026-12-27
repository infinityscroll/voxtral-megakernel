"""Real token and transcript log, optionally a dedicated Nsight capture."""

import argparse
import torch
from vox.assets import RUN, cases, identity, save
from vox.runtime import Study, MODES


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=(*MODES, "hf-generate", "graph-compact"), default="full")
    ap.add_argument("--factor", type=int, default=1)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--steps", type=int)
    args = ap.parse_args()
    if args.trace and args.mode in ("stock", "hf-generate"):
        ap.error("native modes only for launch audit")
    dest = (
        RUN / ("profile" if args.profile else "traces" if args.trace else "demo") / (args.mode + ".json")
    )
    if dest.exists():
        raise FileExistsError(dest)
    # Keep the standard HF text model eager. Use the supported SDPA audio
    # backend for the high-level incremental encoder, as in all online runs.
    s = Study(args.factor, audio_attention="sdpa" if args.mode == "hf-generate" else "eager")
    if args.mode.startswith("graph"):
        s.native.capture(args.mode)
    row, path = next(cases("debug"))
    if args.trace:
        s.run(args.mode, path, limit=2)
    log = (
        s.stock(path)
        if args.mode == "hf-generate"
        else s.run(args.mode, path, trace=args.trace, limit=args.steps)
    )
    torch.cuda.synchronize()
    log.update(
        **identity(),
        graph_limit=s.native.graph_limit,
        audio_attention=s.audio_attention,
        clip=row["id"],
        clip_sha256=row["sha256"],
        factor=args.factor,
        reference=row["text"]
    )
    save(dest, log)
    print(log)


if __name__ == "__main__":
    main()
