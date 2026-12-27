"""Real PCM + tokenizer + DSP checks. Replayed decisions, NOT model inference."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from vox.assets import ROOT, cases, load, save
from vox.live import Layout, Session


def check(show=False):
    import numpy as np
    import torch
    from vox.incremental import chunk, process_window
    from vox.live_features import Features
    from vox.online import configured_processor
    from vox.runtime import pcm

    meta, path = next(cases("debug"))
    example = load(ROOT / "results/retest/demo/full.json")
    if meta["sha256"] != example["clip_sha256"]:
        raise ValueError("recorded IDs are bound to a different fixture")
    samples = pcm(path)
    out = {
        "kind": "CPU DSP and recorded token replay only; no model inference or latency claim",
        "clip": meta["id"],
        "sha256": meta["sha256"],
        "samples": len(samples),
        "checks": [],
    }
    for delay in (480, 400, 320, 240):
        p = configured_processor(delay)
        l = Layout(delay)
        padded = np.pad(samples, (0, l.padded(len(samples)) - len(samples)))
        cached = Features(p, "cached")
        errors = []
        events = []
        offset = 0

        class Replay:
            piece = p.tokenizer.tokenizer.instruct_tokenizer.tokenizer.id_to_byte_piece

            def step(self, window, i):
                raw = np.frombuffer(window, dtype=np.float32)
                if i:
                    start = (p.num_mel_frames_first_audio_chunk + (i - 1) * 8) * 160 - 200
                else:
                    start = 0
                if not np.array_equal(raw, padded[start : start + len(raw)]):
                    raise ValueError("bad overlap or flush")
                ref = chunk(p, padded, i - 1)
                current = process_window(p, raw, i == 0)
                fast = cached(raw, i == 0)
                for test in (current, fast):
                    if not torch.equal(test.input_features, ref.input_features):
                        raise ValueError("mel or chunk mismatch")
                errors.append(float((fast.input_features - ref.input_features).abs().max()))
                return example["ids"][i]

            def close(self):
                pass

        def receive(e):
            events.append(asdict(e))
            if show and delay == 480:
                print("recorded", e.kind, e.audio_samples, repr(e.text))

        with Session(Replay(), delay_ms=delay, on_text=receive) as stream:
            for n in [3, 8996, 1, 500, 10001, 327, 1280] * 4:
                data = samples[offset : offset + n]
                if not len(data):
                    break
                stream.accept_audio(data)
                stream.decode()
                offset += len(data)
            if offset != len(samples):
                raise ValueError("incomplete test input")
            partial = stream.get_result()
            result = stream.finish()
        if (
            result.text != example["text"]
            or not partial.committed
            or result.decisions != len(example["ids"])
        ):
            raise ValueError("fixture text or count mismatch")
        out["checks"].append(
            dict(
                delay_ms=delay,
                prefix=l.prefix,
                windows=len(errors),
                first_samples=l.first,
                max_mel_abs=max(errors),
                first_commit=next(x["audio_samples"] for x in events if x["kind"] == "commit"),
                before_drain=partial.committed,
                final=result.text,
            )
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--show", action="store_true")
    a = p.parse_args()
    if a.out and a.out.exists():
        raise FileExistsError(a.out)
    report = check(a.show)
    if a.out:
        save(a.out, report)
    print(json.dumps(report, ensure_ascii=False))
