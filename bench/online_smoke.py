"""Short real-PCM comparison prior to any sustained stream. No simulated clock."""

import argparse
import time
import numpy as np
import torch

from vox.assets import RUN, cases, save
from vox.runtime import MODES, Study, pcm
from .compare import gate
from .streaming import run


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--factor", type=int, required=True)
    options = parser.parse_args()
    meta = gate(options.factor)
    inputs = list(cases("debug"))
    study = Study(options.factor, audio_attention="sdpa")
    study.capture()
    source = np.resize(np.concatenate([pcm(path) for _, path in inputs]), 210 * 1280)
    out = RUN / "online-check.json"
    if out.exists():
        raise FileExistsError(out)
    report = dict(
        **meta,
        status="INCOMPLETE",
        audio_attention=study.audio_attention,
        text_attention="eager",
        streams={},
        api=[],
        errors=[],
        clips=[c["id"] for c, p in inputs],
    )
    clip, path = inputs[0]
    for mode in ["hf-generate", "stock", "full"]:
        call = study.stock if mode == "hf-generate" else lambda path: study.run(mode, path)
        torch.cuda.synchronize()
        start = time.monotonic_ns()
        data = call(path)
        torch.cuda.synchronize()
        data["wall_ms"] = (time.monotonic_ns() - start) * 1e-6
        data["clip"] = clip["id"]
        report["api"].append(data)
        if data["ids"] != report["api"][0]["ids"]:
            report["errors"].append([mode, "different API IDs"])
        save(out, report)
        print("API", mode, len(data["ids"]), data["text"], flush=True)
    for pace, ticks in [(False, 200), (True, 32)]:
        expected = None
        for mode in MODES:
            run(study, mode, source, 5, False)
            result = run(study, mode, source, ticks, pace)
            tag = f"{mode}-{'paced' if pace else 'burst'}-{ticks}"
            if not result["complete"]:
                report["errors"].append([tag, "early EOS"])
            if expected is None:
                expected = result["ids"]
            if expected != result["ids"]:
                report["errors"].append([tag, "different ID sequence"])
            report["streams"][tag] = result
            print(tag, result["complete"], result["summary"]["decoder_gpu_ms"], flush=True)
            save(out, report)
    report["status"] = "PASS" if not report["errors"] else "FAIL"
    save(out, report)
    if report["errors"]:
        raise AssertionError(report["errors"])


if __name__ == "__main__":
    main()
