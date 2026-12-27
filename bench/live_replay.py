"""Local 16 kHz client replay. No recognition in the independent clock process."""

from dataclasses import asdict
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import time

from vox.assets import ROOT, digest, identity, save, cases, load
from vox.live import RATE
from vox.pcm_source import source
from vox.stream import quantiles


SPEC = ROOT / "manifests/live-study.json"


def describe(values):
    return (
        {"n": len(values), "mean": mean(values), "max": max(values), **quantiles(values)}
        if values
        else None
    )


def metrics(r):
    steady = [x for x in r["ticks"] if x["index"] and not x["draining"]]
    m = {
        "ticks": len(steady),
        "service_ms": describe([(x["delivered_ns"] - x["begin_ns"]) / 1e6 for x in steady]),
        "id_service_ms": describe([(x["id_ns"] - x["begin_ns"]) / 1e6 for x in steady]),
        "drain_decisions": sum(x["draining"] for x in r["ticks"]),
        "first_partial_ms": next(
            ((e["received_ns"] - r["origin_ns"]) / 1e6 for e in r["events"] if e["kind"] == "partial"),
            None,
        ),
        "first_commit_ms": next(
            (
                (e["received_ns"] - r["origin_ns"]) / 1e6
                for e in r["events"]
                if e["kind"] == "commit" and e["text"].strip()
            ),
            None,
        ),
    }
    if r["clock"] == "paced":
        times = [(x["id_ns"] - x["due_ns"]) / 1e6 for x in steady]
        m.update(
            scheduled_to_id_ms=describe(times),
            late_ticks=sum(t > 80 for t in times),
            late_fraction=sum(t > 80 for t in times) / len(times) if times else None,
            scheduled_to_delivery_ms=describe([(x["delivered_ns"] - x["due_ns"]) / 1e6 for x in steady]),
            queue_ms=describe([(x["begin_ns"] - x["ready_ns"]) / 1e6 for x in steady]),
            backlog=max([0] + [(x["begin_ns"] - x["due_ns"]) // 80_000_000 for x in steady]),
            packet_jitter_ms=describe([(p["ready_ns"] - p["due_ns"]) / 1e6 for p in r["packets"]]),
            finalization_ms=(r["final_ns"] - r["origin_ns"] - r["samples"] * 62500) / 1e6,
        )
    return m


class Client:
    def __init__(self, engine, clock="paced", show=False):
        self.engine = engine
        self.show = show
        self.data = {
            "clock": clock,
            "events": [],
            "ticks": [],
            "packets": [],
            "delay_ms": engine.layout.delay_ms,
        }
        start = time.monotonic_ns()
        self.session = engine.create_streaming_session(on_text=self.receive, on_tick=self.tick)
        self.data["session_setup_ms"] = (time.monotonic_ns() - start) / 1e6
        self._last = None

    def reuse(self, clock="paced"):
        """Reset a completed session without capturing the bank a second time."""
        if clock not in ("burst", "paced") or not self.data.get("complete"):
            raise RuntimeError("only a complete, idle client may be reused")
        start = time.monotonic_ns()
        self.session.reset()
        self._last = None
        self.data = dict(
            clock=clock,
            events=[],
            ticks=[],
            packets=[],
            reused=True,
            delay_ms=self.engine.layout.delay_ms,
            session_setup_ms=(time.monotonic_ns() - start) / 1e6,
        )

    def receive(self, event):
        # The first instruction at the local application boundary, NOT a CUDA completion timestamp.
        now = time.monotonic_ns()
        record = dict(received_ns=now, **asdict(event))
        self.data["events"].append(record)
        if self.show:
            print(
                f"{(now-self.data['origin_ns'])/1e6:9.2f} ms  audio {1000*event.audio_samples/RATE:9.2f} ms "
                + f"{'drain' if event.draining else 'input':>5}  {event.kind:7} {event.text!r}",
                flush=True,
            )

    def tick(self, row):
        if self.data["clock"] == "paced" and not row["draining"]:
            row.update(
                due_ns=self.data["origin_ns"] + row["required"] * 62500,
                packet_due_ns=self._last["due_ns"],
                ready_ns=self._last["ready_ns"],
                dequeued_ns=self._last["dequeued_ns"],
            )
        phases = self.session.backend.phases
        if phases:
            row["phases"] = phases
        self.data["ticks"].append(row)

    def feed(self, pcm):
        if not self.session.stop_reason:
            self.session.accept_audio(pcm, 16000)
            self.session.decode()

    def paced(self, path, packet_size=320, start_ns=None):
        r = self.data
        with source(path, packet_size=packet_size, start_ns=start_ns) as packets:
            label, r["origin_ns"], r["samples"] = next(packets)
            if label != "start":
                raise RuntimeError("missing sender metadata")
            received = 0
            for item in packets:
                deq = time.monotonic_ns()
                if item[0] == "end":
                    _, total, sent, dropped, r["pcm_f32le_sha256"] = item
                    if dropped or total != sent or total != received or total != r["samples"]:
                        raise RuntimeError(
                            f"incomplete session: total={total}, delivered={received}, dropped={dropped}"
                        )
                    self.finish()
                    return r
                _, offset, due, ready, pcm = item
                if offset != received or ready < due:
                    raise RuntimeError(f"input gap or early read at {offset} after {received}")
                received += len(pcm)
                self._last = dict(end_sample=received, due_ns=due, ready_ns=ready, dequeued_ns=deq)
                r["packets"].append(self._last)
                self.feed(pcm)
        raise RuntimeError("missing sender completion")

    def burst(self, samples):
        r = self.data
        r.update(
            samples=len(samples),
            pcm_f32le_sha256=sha256(samples.tobytes()).hexdigest(),
            origin_ns=time.monotonic_ns(),
        )
        # Exactly one new decision's worth of available input per pass, never read ahead in the backend.
        offset = 0
        while offset < len(samples) and not self.session.stop_reason:
            end = min(self.session.next_sample, len(samples))
            self.feed(samples[offset:end])
            offset = end
        self.finish()
        return r

    def finish(self):
        r = self.data
        r["eof_ns"] = time.monotonic_ns()
        result = self.session.finish()
        r["final_ns"] = time.monotonic_ns()
        r["ids"] = self.session.ids
        r["final_text"] = result.text
        complete = (
            result.stop_reason in ("eos", "audio-cap")
            and not result.unconsumed_samples
            and result.samples == r["samples"]
        )
        r.update(
            complete=complete,
            stop_reason=result.stop_reason,
            unconsumed=r["samples"] - self.session.consumed,
            peak_pending_samples=self.session.high_water,
            audio=self.session.backend.audio_stats(),
            decoder_capture_ms=self.session.backend.capture_ms,
        )
        # Independent full decode is a post-timer correctness check only.
        raw = self.engine.proc.batch_decode([self.session.ids], skip_special_tokens=True)[0].strip()
        if (
            result.text != raw
            or result.text != "".join(e["text"] for e in r["events"] if e["kind"] == "commit").strip()
        ):
            raise AssertionError("incremental text disagrees with final detokenization")
        r["summary"] = metrics(r)
        if not complete:
            raise RuntimeError("early termination or unread input")

    def close(self):
        self.session.close()


def tape(ticks, layout):
    import numpy as np
    from vox.runtime import pcm

    if not 1 <= ticks <= 131000:
        raise ValueError("invalid burst length")
    base = np.concatenate([pcm(path) for _, path in cases("debug")])
    return np.resize(base, layout.bounds(ticks)[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=Path, nargs="?")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--packet", type=int, default=320)
    ap.add_argument("--burst", type=int, help="repeated debug audio, specified steady ticks")
    ap.add_argument("--decoder", default="full")
    ap.add_argument("--audio", choices=["eager", "graph", "exact", "fused"], default="eager")
    ap.add_argument("--frontend", choices=["processor", "cached", "cuda"], default="processor")
    ap.add_argument("--delay-ms", type=int, default=480)
    ap.add_argument("--profile", choices=["none", "events", "trace"], default="none")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--warmup", action="store_true")
    args = ap.parse_args()
    if bool(args.file) == bool(args.burst) or (args.reference and not args.file):
        ap.error("use a real file OR --burst N")
    if args.out.exists():
        raise FileExistsError(args.out)
    before = time.monotonic_ns()
    import torch
    from vox.online import LiveTranscriber

    engine = LiveTranscriber(
        decoder=args.decoder,
        audio=args.audio,
        frontend=args.frontend,
        delay_ms=args.delay_ms,
        profile=args.profile,
        diagnostic_features=args.frontend == "cuda",
    )
    init_ms = (time.monotonic_ns() - before) / 1e6
    if args.warmup or args.profile == "trace":
        warm = Client(engine, "burst")
        try:
            warm.burst(tape(200, engine.layout))
        finally:
            warm.close()
    client = Client(engine, "paced" if args.file else "burst", args.show)
    r = client.data
    r.update(
        **identity(),
        status="INCOMPLETE",
        init_ms=init_ms,
        plan=client.session.backend.plan,
        protocol=digest(SPEC),
        mode=args.decoder,
        encoder=args.audio,
        frontend=args.frontend,
        profile=args.profile,
        printing=args.show,
        warmup=args.warmup or args.profile == "trace",
    )
    try:
        if args.profile == "trace":
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
        try:
            if args.file:
                client.paced(args.file, args.packet)
            else:
                client.burst(tape(args.burst, engine.layout))
        finally:
            if args.profile == "trace":
                torch.cuda.synchronize()
                torch.cuda.profiler.stop()
        if args.reference:
            from .word_score import score

            r["score"] = score(
                load(args.reference), r["events"], r["origin_ns"], r["final_text"], r["samples"]
            )
            r["reference_sha256"] = digest(args.reference)
        r.update(
            status="COMPLETE",
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
    except BaseException as exc:
        r["failure"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save(args.out, r)
        client.close()
    print(json.dumps(r["summary"]))


if __name__ == "__main__":
    main()
