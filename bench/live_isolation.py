"""Serial interleaving on one device is an isolation test, not a capacity result."""

import argparse
from contextlib import ExitStack
from pathlib import Path

from vox.assets import cases, digest, identity, save
from bench.evidence import require
from bench.live_replay import Client


def spans(s):
    backend = s.backend
    n = backend.native
    tensors = [n.audio, n.ctrl, n.kv, n.scores, n.scratch, n.logits]
    if backend.audio_graph is not None:
        a = backend.audio_graph._state
        tensors.extend((a.kv, a.work, a.slots, a.positions, a.features, *a.padding.buffers.values()))
    return sorted((x.data_ptr(), x.data_ptr() + x.nbytes) for x in tensors)


def memory():
    import torch

    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    require(total - free < 30 * 2**30, "development device budget")
    return dict(
        used=total - free, allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved()
    )


def run(args, doc):
    import numpy as np
    import torch
    from vox.online import LiveTranscriber
    from vox.runtime import pcm

    meta = identity()
    engine = LiveTranscriber(
        audio=args.audio,
        decoder=args.decoder,
        frontend=args.frontend,
        experimental_sessions=2,
        delay_ms=args.delay_ms,
    )
    data = [pcm(p) for _, p in cases("debug")]
    rng = np.random.default_rng(2602)
    data.extend(
        (
            np.zeros(1, np.float32),
            rng.standard_normal(21889, dtype=np.float32) * 0.002,
            np.zeros(11240, np.float32),
        )
    )
    doc.update(**meta, memory=[memory()], cases=[], repeats=[])
    saved = (engine.audio, engine.mode, engine.frontend)
    engine.audio, engine.mode, engine.frontend = "eager", "stock", "processor"
    for x in data:
        c = Client(engine, "burst")
        try:
            r = c.burst(x)
            doc["cases"].append(
                dict(
                    ids=r["ids"],
                    stop=r["stop_reason"],
                    text=r["final_text"],
                    pcm_f32le_sha256=r["pcm_f32le_sha256"],
                    samples=len(x),
                )
            )
        finally:
            c.close()
    engine.audio, engine.mode, engine.frontend = saved
    doc["memory"].append(memory())
    with ExitStack() as stack:
        s = []
        for j in range(2):
            s.append(stack.enter_context(engine.create_streaming_session()))
            doc["memory"].append(memory())
        first, second = map(spans, s)
        union = sorted(first + second)
        require(all(a[1] <= b[0] for a, b in zip(union, union[1:])), "aliased writable storage")
        require(s[0].backend.native.weights is s[1].backend.native.weights, "duplicated weight pack")
        try:
            stack.enter_context(engine.create_streaming_session())
        except RuntimeError as e:
            require("capacity" in str(e), "unexpected admission error")
        else:
            raise RuntimeError("capacity not enforced")
        s[0].accept_audio(data[0][:15577], 16000)
        s[0].decode()
        s[0].cancel()
        require(s[0].finish().stop_reason == "cancelled", "cancellation was not latched")
        for left, right in [(0, 1), (1, 0), (2, 3), (4, 0), (0, 1)]:
            for stream in s:
                stream.reset()
                require(not stream.ids and not stream.stop_reason, "dirty reset")
            pos = [0, 0]
            for _ in range(10000):
                for j, k in enumerate((left, right)):
                    x, stream = data[k], s[j]
                    if pos[j] == len(x):
                        continue
                    end = min(len(x), pos[j] + int(rng.integers(1, 3901)))
                    stream.accept_audio(x[pos[j] : end], 16000)
                    stream.decode()
                    pos[j] = end
                if pos == [len(data[left]), len(data[right])]:
                    break
            for j, k in enumerate((left, right)):
                result = s[j].finish()
                expected = doc["cases"][k]
                require(result == s[j].finish() and result == s[j].get_result(), "non-idempotent finish")
                require(
                    not result.unconsumed_samples
                    and s[j].ids == expected["ids"]
                    and result.text == expected["text"]
                    and result.stop_reason == expected["stop"],
                    f"session {j} mismatch on case {k}",
                )
                require(
                    int(s[j].backend.native.ctrl[1].item()) == engine.layout.prefix + len(s[j].ids) - 1,
                    "stale cursor",
                )
            require(spans(s[0]) == first and spans(s[1]) == second, "workspace moved")
            doc["repeats"].append(dict(left=left, right=right, memory=memory()))
        doc["peak_allocated"] = torch.cuda.max_memory_allocated()
    require(not engine._count, "session leak")
    doc["memory"].append(memory())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", default="eager")
    parser.add_argument("--decoder", default="full")
    parser.add_argument("--frontend", default="processor")
    parser.add_argument("--delay-ms", type=int, default=480)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    doc = dict(
        status="INCOMPLETE",
        scope=__doc__,
        driver_sha256=digest(Path(__file__)),
        audio=args.audio,
        decoder=args.decoder,
        frontend=args.frontend,
        delay_ms=args.delay_ms,
    )
    try:
        run(args, doc)
    except BaseException as exc:
        save(args.out, dict(doc, status="FAIL", error=repr(exc)))
        raise
    save(args.out, dict(doc, status="PASS"))
    print("ten interleaved utterances equal to serial HF, cancellation + admission + reset checked")
