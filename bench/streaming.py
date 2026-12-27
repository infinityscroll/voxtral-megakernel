"""One paced, real autoregressive stream. Never simulate timing with an event duration."""

import argparse
from dataclasses import asdict
import time
import numpy as np
import torch

from vox.assets import RUN, save, cases, identity
from vox.contract import EOS, TICK_MS
from vox.runtime import Study, MODES, B, CACHED, pcm, prefill, reference
from vox.stream import Frame, report
from .compare import gate


def chunk(proc, audio, index):
    if index < 0:
        raw = audio[: proc.num_samples_first_audio_chunk]
    else:
        frame = proc.num_mel_frames_first_audio_chunk + index * proc.audio_length_per_tok
        start = frame * proc.feature_extractor.hop_length - proc.feature_extractor.win_length // 2
        raw = audio[start : start + proc.num_samples_per_audio_chunk]
        if len(raw) != proc.num_samples_per_audio_chunk:
            raise ValueError("incomplete frame")
    return proc(
        raw, sampling_rate=16000, is_streaming=True, is_first_audio_chunk=index < 0, return_tensors="pt"
    )


def encoded(model, batch, previous=None):
    x = batch.input_features.to(device=model.device, dtype=B)
    out = model.model.get_audio_features(
        input_features=x,
        cache=previous.cache if previous else None,
        padding_cache=previous.padding_cache if previous else None,
        use_cache=True,
        return_dict=True,
    )
    return out


def run(study, mode, source, ticks, pace, *, activity=None):
    # The raw PCM is prepared ahead of time. No projected row or encoder output
    # after prefill is produced until its independent 80 ms due time.
    processor = study.processor
    start = time.monotonic_ns()
    enc = encoded(study.model, chunk(processor, source, -1))
    if enc.pooler_output.shape != (1, CACHED, 3072):
        raise RuntimeError("bad streaming prefix")
    state = prefill(study.model, enc.pooler_output, study.t_cond)
    next_id = state.logits.argmax()
    ids = [int(next_id)]
    if mode != "stock":
        study.native.start(state.cache, ids[0], CACHED)
    torch.cuda.synchronize()
    if activity is not None:
        activity()
    first = (time.monotonic_ns() - start) / 1e6
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(ticks)
    ]
    origin = time.monotonic_ns()
    rows = []

    def now():
        return (time.monotonic_ns() - origin) / 1e6

    for i, (a, b) in enumerate(events):
        if ids[-1] == EOS:
            break
        due = TICK_MS * i if pace else 0.0
        if pace:
            while (delay := due - now()) > 0:
                time.sleep(delay / 1000)
        begin = now()
        enc = encoded(study.model, chunk(processor, source, i), enc)
        x = enc.pooler_output
        if x.shape != (1, 1, 3072):
            raise RuntimeError("bad continuation")
        if mode == "stock":
            token = next_id.view(1, 1)
            a.record()
            state = reference(study.model, token, x, study.t_cond, state.cache)
            next_id = state.logits.argmax()
        else:
            study.native.stage(x[0, 0])
            a.record()
            study.native.step(mode, CACHED + i)
            next_id = study.native.ctrl[0]
        b.record()
        submitted = now()
        ids.append(int(next_id.item()))
        emit = now()
        active = activity() if activity is not None else None
        rows.append(Frame(i, due, begin, submitted, emit, a.elapsed_time(b), active))
        if pace and (i + 1) % 750 == 0:
            print(
                "completed audio minute",
                (i + 1) // 750,
                "last position",
                CACHED + i,
                "elapsed ms",
                round(emit, 2),
                flush=True,
            )
    if not rows:
        raise RuntimeError("no cached tick")
    text = study.text(ids)
    elapsed = now()
    result = report(
        rows, expected=len(rows), audio_seconds=len(rows) * 0.08, mode="paced" if pace else "burst"
    )
    return dict(
        mode=mode,
        requested_ticks=ticks,
        complete=len(rows) == ticks,
        ended_by="eos" if ids[-1] == EOS else "limit",
        text=text,
        ids=ids,
        initial_ms=first,
        steady_elapsed_ms=elapsed,
        summary=result,
        frames=[asdict(r) for r in rows],
    )


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--factor", type=int, default=1)
    ap.add_argument("--ticks", type=int, default=100)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--pace", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.ticks <= 131072 - CACHED:
        ap.error("invalid absolute tick count")
    meta = gate(args.factor)
    out = RUN / "stream" / f"{args.mode}-{'paced' if args.pace else 'burst'}-{args.ticks}.json"
    if out.exists():
        raise FileExistsError(out)
    source = np.concatenate([pcm(p) for _, p in cases("debug")])
    source = np.resize(source, (args.ticks + 10) * 1280)
    study = Study(args.factor, audio_attention="sdpa")
    if args.mode.startswith("graph"):
        study.native.capture(args.mode)
    run(study, args.mode, source, min(5, args.ticks), False)
    r = run(study, args.mode, source, args.ticks, args.pace)
    save(
        out,
        dict(
            **meta,
            result=r,
            audio_attention=study.audio_attention,
            text_attention="eager",
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            stimulus="cyclic public PCM, continuous caches; no endpoint padding",
        ),
    )
    print(r["complete"], r["summary"]["decoder_gpu_ms"], r["summary"].get("missed_pct"))
    if not r["complete"]:
        raise SystemExit("early EOS; incomplete session, do not promote")


if __name__ == "__main__":
    main()
