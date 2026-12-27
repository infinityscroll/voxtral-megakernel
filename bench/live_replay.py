"""Local 16 kHz client replay. No recognition in the independent clock process."""

from dataclasses import asdict
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import multiprocessing as mp
from pathlib import Path
import queue
from statistics import mean
import time

from vox.assets import ROOT, digest, identity, save, cases, load
from vox.live import Layout, RATE
from vox.stream import quantiles


SPEC = ROOT / "manifests/live-study.json"


def _sender(path, packets, packet_size, stop, start):
    """Read *only* released PCM. Never wait for consumer acknowledgements."""
    import soundfile as sf

    try:
        with sf.SoundFile(path) as f:
            if f.samplerate != RATE or f.channels != 1 or not f.frames:
                raise ValueError("expected nonempty mono 16 kHz recording")
            origin = start if start is not None else time.monotonic_ns() + 100_000_000
            packets.put(("start", origin, f.frames))
            dropped = sent = offset = 0
            h = sha256()
            while offset < len(f):
                if stop.is_set():
                    return
                count = min(packet_size, len(f) - offset)
                due = origin + (offset + count) * 62500
                left = due - time.monotonic_ns()
                if left > 0:
                    time.sleep(left / 1e9)
                data = f.read(count, dtype="float32")
                if data.size != count:
                    raise IOError("short read")
                h.update(data.tobytes())
                try:
                    packets.put_nowait(("pcm", offset, due, time.monotonic_ns(), data))
                    sent += count
                except queue.Full:
                    dropped += count
                offset += count
            packets.put(("end", offset, sent, dropped, h.hexdigest()))
    except BaseException as exc:
        packets.put(("error", repr(exc)))


@contextmanager
def source(path, *, packet_size=320, depth=256, start_ns=None):
    if type(packet_size) is not int or not 1 <= packet_size <= 16000 or not 1 <= depth <= 4096:
        raise ValueError("invalid sender capacity")
    ctx = mp.get_context("spawn")
    q = ctx.Queue(depth)
    stop = ctx.Event()
    p = ctx.Process(target=_sender, args=(str(path), q, packet_size, stop, start_ns))
    p.start()

    def receive():
        while True:
            try:
                msg = q.get(timeout=30)
            except queue.Empty as exc:
                raise TimeoutError(f"sender lost (exit {p.exitcode})") from exc
            if msg[0] == "error":
                raise RuntimeError(msg[1])
            yield msg
            if msg[0] == "end":
                return

    try:
        yield receive()
    finally:
        stop.set()
        p.join(2)
        if p.is_alive():
            p.terminate()
            p.join()
        q.close()
        q.join_thread()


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
    ap.add_argument("--audio", choices=["eager", "graph", "padded", "exact"], default="eager")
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
