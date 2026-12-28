"""Separate paced development test. Does not open the protected speaker or meeting groups."""

import argparse
from bisect import bisect_left
from dataclasses import asdict
from itertools import chain
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic_ns as clock
from types import SimpleNamespace
import gzip
import json

from bench import live_matrix, live_replay, live_speakers as sp, word_score
from bench.evidence import require
from vox.assets import cases, digest, load
from vox.live import Layout, Update
from .source import ends, source
from .boundaries import Boundaries

HERE = Path(__file__).resolve().parent
SPEC = HERE / "protocol.json"
PIN = "55dd8c694f3b67c2ce5586e5030854b54408433dad2f6269fa3f9bc55a3fdcdb"
PLAN = load(SPEC)
TICK_NS = 80_000_000
SAMPLE_NS = 62_500


def schedule():
    require(digest(SPEC) == PIN, "changed separate trial design")
    rows = live_matrix.balance(PLAN["cells"], PLAN["blocks"], seed=PLAN["seed"])
    return list(chain.from_iterable(rows))


def identity(lock):
    require(digest(lock) == PLAN["lock_sha256"], "different study lock")
    record = load(lock)
    require(
        record["identity"]["revision"] == PLAN["revision"]
        and record["identity"]["device"] == PLAN["device"]
        and record["selection"]["selected"] == PLAN["arm"],
        "different application",
    )
    return dict(
        spec=PIN,
        lock=digest(lock),
        engine=record["identity"],
        sources={p: digest(HERE / p) for p in ("source.py", "boundaries.py", "trial.py")},
        order=schedule(),
    )


def replay_events(raw, adjusted):
    """Replay decisions only; the downstream receipt times stay the actual ones."""
    out = []
    emit = Boundaries(out.append) if adjusted else out.append
    for row in raw:
        event = Update(**{k: v for k, v in row.items() if k != "observed_ns"})
        n = len(out)
        emit(event)
        for i in range(n, len(out)):
            out[i] = dict(asdict(out[i]), observed_ns=row["observed_ns"])
    return out


def clocks(r):
    """Use the actual packet that makes a window ready, not floor(t / 20 ms)."""
    aligned = r["cell"].startswith("aligned-")
    require(
        r["cell"] in PLAN["cells"]
        and r["complete"]
        and r["status"] == "COMPLETE"
        and r["delay_ms"] == 480
        and r["clock"] == "paced"
        and r["dropped"] == r["unconsumed"] == 0
        and r["sender_total"] == r["sender_sent"] == r["samples"],
        "lost or incomplete input",
    )
    n, origin, packets, ticks = r["samples"], r["origin_ns"], r["packets"], r["ticks"]
    layout = Layout(480)
    expected = list(ends(n, aligned=aligned))
    previous = due = origin
    for end, p in zip(expected, packets, strict=True):
        require(
            p["end_sample"] == end
            and p["due_ns"] == origin + end * SAMPLE_NS
            and p["due_ns"] <= p["ready_ns"] <= p["dequeued_ns"]
            and previous <= p["dequeued_ns"]
            and due <= p["ready_ns"],
            "bad packet or early source",
        )
        previous, due = p["dequeued_ns"], p["ready_ns"]
    sp.validate_ids(r["ids"])
    require(
        previous <= r["eof_ns"] <= r["final_ns"]
        and len(ticks) == len(r["ids"]) == layout.decisions(n)
        and r["stop_reason"] == "audio-cap"
        and sp.EOS not in r["ids"],
        "wrong stop or decision count",
    )
    previous = origin
    for i, t in enumerate(ticks):
        end = layout.bounds(i)[1]
        require(
            t["index"] == i
            and t["position"] == layout.prefix + i - 1
            and t["token"] == r["ids"][i]
            and t["required"] == end
            and t["samples"] == min(n, end)
            and t["draining"] is (end > n)
            and previous <= t["begin_ns"] <= t["id_ns"] <= t["delivered_ns"] <= r["final_ns"],
            "bad tick",
        )
        if end <= n:
            idx = bisect_left(expected, end)
            p = packets[idx]
            limit = packets[idx + 1]["dequeued_ns"] if idx + 1 < len(expected) else r["eof_ns"]
            require(
                t["due_ns"] == origin + end * SAMPLE_NS
                and t["packet_due_ns"] == p["due_ns"]
                and t["ready_ns"] == p["ready_ns"]
                and t["dequeued_ns"] == p["dequeued_ns"]
                and t["dequeued_ns"] <= t["begin_ns"] <= t["delivered_ns"] <= limit,
                "wrong packet attribution",
            )
        else:
            require(t["begin_ns"] >= r["eof_ns"], "early drain")
        previous = t["delivered_ns"]
    expected_events = replay_events(r["upstream"], r["cell"].endswith("-separators"))
    for expected, delivery in zip(expected_events, r["events"], strict=True):
        observed = expected.pop("observed_ns")
        t = ticks[expected["index"]]
        bound = r["final_ns"] if t["index"] == len(ticks) - 1 else t["delivered_ns"]
        require(
            delivery == dict(expected, received_ns=delivery["received_ns"])
            and expected["draining"] is t["draining"]
            and expected["audio_samples"] == t["samples"]
            and t["id_ns"] == delivery["id_ns"] <= observed <= delivery["received_ns"] <= bound,
            "backdated or altered application event",
        )
    require(r["summary"] == live_replay.metrics(r), "changed tick statistics")


class Client(live_replay.Client):
    def __init__(self, engine):
        self.sink = None
        super().__init__(engine, "burst")

    def receive(self, event):
        stamp = clock()
        if self.sink is None:
            return super().receive(event)
        self.data["upstream"].append(dict(observed_ns=stamp, **asdict(event)))
        self.sink(event)  # the real receipt is timestamped inside Client.receive

    def timed(self, path, cell, proof, clip):
        import torch
        from bench.compare import telemetry

        gpu = torch.cuda
        start = clock()
        self.reuse("paced")
        self.sink = Boundaries(super().receive) if cell.endswith("-separators") else super().receive
        r = self.data
        r.update(
            cell=cell,
            upstream=[],
            start_ns=start,
            session_ready_ns=clock(),
            status="INCOMPLETE",
            mode="full",
            encoder="fused",
            frontend="cached",
            arm=PLAN["arm"],
            telemetry=telemetry(),
            identity=proof["identity"],
            clip_id=clip["id"],
            reference_sha256=clip.get("reference_sha256"),
        )
        gpu.synchronize()
        gpu.reset_peak_memory_stats()
        with source(path, aligned=cell.startswith("aligned-")) as packets:
            label, r["origin_ns"], r["samples"] = next(packets)
            require(label == "start" and r["samples"] == clip["samples"], "wrong file duration")
            received = 0
            for msg in packets:
                now = clock()
                if msg[0] == "end":
                    _, total, sent, dropped, h = msg
                    r.update(sender_total=total, sender_sent=sent, dropped=dropped, pcm_f32le_sha256=h)
                    require(
                        sent == total == received == r["samples"]
                        and not dropped
                        and h == clip["pcm_f32le_sha256"],
                        "missing or different PCM",
                    )
                    self.finish()
                    break
                _, offset, due, ready, pcm = msg
                require(
                    received == offset and due <= ready <= now and not self.session.stop_reason,
                    "missing or early PCM",
                )
                received += len(pcm)
                self._last = dict(end_sample=received, due_ns=due, ready_ns=ready, dequeued_ns=now)
                r["packets"].append(self._last)
                self.feed(pcm)
            else:
                raise RuntimeError("sender ended without a checksum")
        gpu.synchronize()
        b = self.session.backend
        require(int(b.native.ctrl[1].item()) == b.native.position, "cache cursor drift")
        r.update(
            status="COMPLETE",
            cursor=b.native.position,
            end_ns=clock(),
            plan=b.plan,
            decoder_graphs=sorted(b.native.graphs),
            peak_allocated=gpu.max_memory_allocated(),
            peak_reserved=gpu.max_memory_reserved(),
            telemetry_end=telemetry(),
        )
        return r


def check(r, cell, lock, ref):
    clocks(r)
    sp.validate_identity(
        r,
        dict(
            cell=cell,
            identity=lock["identity"],
            encoder="fused",
            mode="full",
            frontend="cached",
            arm=PLAN["arm"],
        ),
        lock,
    )
    a = r["audio"]
    require(
        a["captures"] == a["setup_replays"] == 150
        and a["setup_device_cursor_check"]
        and a["eager_fill_ticks"] == 0
        and not a["failed"]
        and a["replays"] == len(r["ids"]) - 1
        and a["fill_replays"] == min(149, a["replays"])
        and r["peak_reserved"] < 30 * 2**30
        and all(0 < r[k]["memory_mib"] < 30 * 1024 for k in ("telemetry", "telemetry_end")),
        "changed graph or memory ceiling",
    )
    if ref is None:
        return
    require(
        r["clip_id"] == "ami-IN1001-A"
        and r["samples"] == 256000
        and r["pcm_f32le_sha256"] == sp.DEV_PCM,
        "not the development excerpt",
    )
    s = word_score.score(ref, r["events"], r["origin_ns"], r["final_text"], r["samples"])
    require(
        s["reference_words"] == 45 and s["complete"] and not s["revisions"] and not s["early_receipts"],
        "invalid application delivery",
    )
    return s


def audit(folder, lock_path):
    require(not (folder / "failure.json").exists(), "attempt failed")
    lock, plan = load(lock_path), identity(lock_path)
    require(plan == load(folder / "plan.json"), "changed experiment or plan")
    grouped = {name: [] for name in PLAN["cells"]}
    previous, common = 0, None
    ref = load(folder / "reference.json")
    logs = {}
    for i, cell in enumerate(["aligned-separators", *plan["order"]]):
        f = folder / f"{i:02d}.json.gz"
        r = json.loads(gzip.decompress(f.read_bytes()))
        logs[f.name] = digest(f)
        require(r["start_ns"] >= previous, "reordered or overlapping sessions")
        previous = r["end_ns"]
        score = check(r, cell, lock, ref if i else None)
        if not i:
            require(
                r["samples"] == 49600
                and r["pcm_f32le_sha256"]
                == "3cb0969c9a99f0124d8f9a7eacfaedbc3ed641dfbffc29a176e039caa680d086",
                "wrong smoke",
            )
            continue
        require(
            r["reference_sha256"] == digest(folder / "reference.json") and r["score"] == score,
            "changed development words",
        )
        signature = (r["ids"], r["final_text"], r["stop_reason"], score["edits"])
        common = common or signature
        require(common == signature, "changed token, edit, stop or final text")
        grouped[cell].append(r)
    require(set(logs) == {p.name for p in folder.glob("*.json.gz")}, "unexpected replay")
    table = {}
    for cell, rows in grouped.items():
        word = word_score._pool([word_score._unit([r["score"] for r in rows], PLAN["blocks"])])
        ticks = [t for r in rows for t in r["ticks"] if t["index"] and not t["draining"]]
        ms = lambda k, before: live_replay.describe([(t[k] - t[before]) / 1e6 for t in ticks])
        table[cell] = dict(
            words=word,
            packets=len(rows[0]["packets"]),
            service_ms=ms("delivered_ns", "begin_ns"),
            packet_rounding_ms=ms("packet_due_ns", "due_ns"),
            scheduled_to_id_ms=ms("id_ns", "due_ns"),
            scheduled_to_delivery_ms=ms("delivered_ns", "due_ns"),
            late_ids=sum(t["id_ns"] - t["due_ns"] > TICK_NS for t in ticks),
            late_deliveries=sum(t["delivered_ns"] - t["due_ns"] > TICK_NS for t in ticks),
            dropped_samples=sum(r["dropped"] for r in rows),
            first_partial_ms=median(r["score"]["first_partial_ms"] for r in rows),
            first_word_ms=median(r["score"]["first_committed_word_ms"] for r in rows),
            finalization_ms=median(r["score"]["finalization_ms"] for r in rows),
            revisions=sum(r["score"]["revisions"] for r in rows),
            peak_reserved=max(r["peak_reserved"] for r in rows),
        )
    return dict(
        scope=PLAN["scope"],
        plan=digest(folder / "plan.json"),
        logs=logs,
        timings=table,
        matched_ids_text_stops_edits=True,
        release=False,
    )


def run(args):
    from vox.online import LiveTranscriber
    from bench.live_replay import tape

    lock, plan = load(args.lock), identity(args.lock)
    study = args.lock.parent
    gate = SimpleNamespace(
        proof=study / "qualification",
        doctor=study / "qualification/doctor.json",
        audio_proof=study / "graph",
        exact_proof=study / "exact",
        fused_proof=study / "fused",
        calibration=study / "resident",
    )
    require(lock == sp.freeze(gate, []), "stale qualifications")
    sp.gpu_gate(gate, lock)
    sp.write(args.out / "plan.json", plan)
    with TemporaryDirectory() as tmp:
        base, (clip,) = sp.inputs(args.corpus, sp.SMOKE, Path(tmp))
        ref = sp.reference(base, clip)
        sp.write(args.out / "reference.json", ref)
        debug, debug_path = next(cases("debug"))
        preview = {
            **debug,
            "pcm_f32le_sha256": "3cb0969c9a99f0124d8f9a7eacfaedbc3ed641dfbffc29a176e039caa680d086",
        }
        start = clock()
        c = Client(LiveTranscriber(audio="fused", decoder="full", frontend="cached"))
        try:
            warm = c.burst(tape(200, c.engine.layout))
            require(
                warm["ids"] == lock["debug"]["ids"]
                and warm["final_text"] == lock["debug"]["final_text"],
                "wrong warmup",
            )
            sp.write(
                args.out / "startup.json",
                dict(
                    load_build_warm_ms=(clock() - start) / 1e6, session_setup_ms=warm["session_setup_ms"]
                ),
            )
            common = None
            for i, cell in enumerate(["aligned-separators", *plan["order"]]):
                try:
                    r = c.timed(
                        base / clip["file"] if i else debug_path, cell, lock, clip if i else preview
                    )
                    value = check(r, cell, lock, ref if i else None)
                    if i:
                        r["score"] = value
                        signature = (r["ids"], r["final_text"], r["stop_reason"], value["edits"])
                        common = common or signature
                        require(common == signature, "text, edits, stop or ID drift")
                finally:
                    sp.write(args.out / f"{i:02d}.json.gz", c.data)
                print(i, cell, r["summary"]["scheduled_to_id_ms"]["p99"], flush=True)
        finally:
            c.close()
    sp.write(args.out / "report.json", audit(args.out, args.lock))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    if a.check:
        verified = audit(a.out, a.lock)
        require(verified == load(a.out / "report.json"), "changed result")
        print(json.dumps(verified["timings"], indent=2))
    else:
        require(a.corpus is not None, "need the verified development group")
        a.out.mkdir(parents=True, exist_ok=False)
        try:
            run(a)
        except BaseException as exc:
            sp.write(a.out / "failure.json", dict(status="INCOMPLETE", failure=repr(exc)))
            raise
