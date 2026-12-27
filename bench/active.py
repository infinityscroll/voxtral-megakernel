"""Separate instrumented audio-path measurement, not the comparison timer."""

import argparse
import ctypes as c

import numpy as np
import torch

from vox.assets import RUN, cases, digest, identity, save
from vox.runtime import MODES, Study, pcm
from .compare import gate
from .streaming import run


class Sample(c.Structure):
    _fields_ = [
        (k, c.c_uint64) for k in ("kernels", "copies", "memsets", "dropped", "busy_ns", "summed_ns")
    ]


class Activity:
    def __init__(self, library):
        self.lib = c.CDLL(str(library))
        rc = self.lib.start_activity()
        if rc:
            raise RuntimeError(f"CUPTI start {rc}")
        self.samples = []

    def __call__(self):
        torch.cuda.synchronize()
        raw = Sample()
        rc = self.lib.drain_activity(c.byref(raw))
        if rc:
            raise RuntimeError(f"CUPTI drain {rc}")
        if raw.dropped or raw.busy_ns > raw.summed_ns:
            raise ValueError("invalid activity interval union")
        self.samples.append({k: getattr(raw, k) for k, _ in Sample._fields_})
        return raw.busy_ns / 1.0e6


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--factor", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    meta = dict(**identity(), factor=args.factor) if args.smoke else gate(args.factor)
    n = 5 if args.smoke else 200
    out = RUN / ("active-smoke.json" if args.smoke else "active.json")
    if out.exists():
        raise FileExistsError(out)
    source = np.resize(np.concatenate([pcm(path) for _, path in cases("debug")]), (n + 10) * 1280)
    s = Study(args.factor, audio_attention="sdpa")
    s.capture()
    for mode in MODES:
        run(s, mode, source, 5, False)
    torch.cuda.synchronize()
    library = RUN / "activity.so"
    collector = Activity(library)
    record = dict(
        **meta,
        scope="diagnostic burst, CUDA kernels/copies/memsets interval union on one device; excludes idle gaps",
        ticks=n,
        tool_sha256=digest(library),
        audio_attention="sdpa",
        modes={},
        status="INCOMPLETE",
    )
    expected = None
    for mode in MODES:
        collector()
        collector.samples.clear()
        data = run(s, mode, source, n, False, activity=collector)
        if len(collector.samples) != n + 1 or not data["complete"]:
            raise ValueError("incomplete activity measurement")
        if expected is None:
            expected = data["ids"]
        record["modes"][mode] = dict(
            ids=data["ids"],
            prefix=collector.samples[0],
            ticks=collector.samples[1:],
            active_seconds_per_audio_hour=data["summary"]["steady_active_gpu_s_per_audio_hour"],
        )
        save(out, record)
        if expected != data["ids"]:
            raise ValueError("changed IDs")
        print(mode, n, record["modes"][mode]["active_seconds_per_audio_hour"], flush=True)
    save(out, dict(record, status="PASS"))


if __name__ == "__main__":
    main()
