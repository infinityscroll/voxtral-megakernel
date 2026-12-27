"""Paced local speech. Read a 20 ms packet only after its nominal last sample."""

import argparse
from dataclasses import asdict
import json
import time

from vox.pcm_source import source


def play(engine, path, *, cold=False, packet=320, require_commit=False):
    start = time.monotonic_ns()
    commits = []
    origin = None

    def receive(event):
        now = time.monotonic_ns()
        if origin is None:
            return  # Optional warmup uses only generated silence, not future speech.
        if event.kind == "commit" and event.text.strip():
            commits.append(now)
        print(
            json.dumps(dict(**asdict(event), receipt_ms=(now - origin) / 1e6), ensure_ascii=False),
            flush=True,
        )

    with engine.create_streaming_session(on_text=receive) as session:
        if not cold:
            import numpy as np

            session.accept_audio(np.zeros(16000, dtype=np.float32), 16000)
            session.decode()
            session.finish()
            session.reset()
        print(
            json.dumps(
                dict(
                    kind="ready",
                    setup_and_warmup_ms=(time.monotonic_ns() - start) / 1e6,
                    delay_ms=engine.layout.delay_ms,
                    decoder=engine.mode,
                    audio=engine.audio,
                    frontend=engine.frontend,
                )
            ),
            flush=True,
        )
        with source(path, packet_size=packet) as packets:
            _, origin, samples = next(packets)
            seen = 0
            for msg in packets:
                if msg[0] == "end":
                    _, total, sent, dropped, pcm_hash = msg
                    if dropped or seen != sent or total != samples or total != sent:
                        raise RuntimeError("incomplete PCM delivery")
                    break
                _, offset, due, available, chunk = msg
                if offset != seen or available < due:
                    raise RuntimeError("missing or early PCM")
                if session.stop_reason:
                    raise RuntimeError("model stopped before last source packet")
                session.accept_audio(chunk, 16000)
                session.decode()
                seen += len(chunk)
            result = session.finish()
            if result.unconsumed_samples:
                raise RuntimeError("model left audio unprocessed")
            before = sum(t < origin + samples * 62500 for t in commits)
            print(
                json.dumps(
                    dict(
                        kind="complete",
                        samples=samples,
                        source_sha256=pcm_hash,
                        commits_before_source_end=before,
                        decisions=result.decisions,
                        stop=result.stop_reason,
                    )
                ),
                flush=True,
            )
            if require_commit and not before:
                raise RuntimeError("no committed word reached the client before acoustic EOF")
            return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("--cold", action="store_true")
    p.add_argument("--packet", type=int, default=320)
    p.add_argument("--require-commit", action="store_true")
    p.add_argument("--delay-ms", type=int, default=480, choices=[480, 400, 320, 240])
    p.add_argument("--audio", choices=["eager", "graph", "exact", "fused"])
    p.add_argument(
        "--decoder",
        default="full",
        choices=[
            "full",
            "graph-layer",
            "graph-compact",
            "graph",
            "layerwise",
            "layer-pair",
            "graph-pair",
            "stock",
        ],
    )
    p.add_argument("--frontend", choices=["processor", "cached"])
    a = p.parse_args()
    from vox.application import load_live

    play(
        load_live(delay_ms=a.delay_ms, decoder=a.decoder, audio=a.audio, frontend=a.frontend),
        a.path,
        cold=a.cold,
        packet=a.packet,
        require_commit=a.require_commit,
    )
