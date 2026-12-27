"""Secondary loopback experiment. A one-speaker measurement adapter, not a serving framework.

The two GPU servers run in separate visits. The client, sender, EOF convention,
WebSocket framing and whitespace commit policy are shared. No performance result
from this program is a native host-ID or a decoder-launch measurement.
"""

import argparse
from array import array
import asyncio
import base64
import codecs
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
import signal
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic_ns
from uuid import uuid4

from bench import live_speakers as speakers, vllm_live as wire
from bench.evidence import require
from bench.word_score import score, paired
from vox.assets import digest, load
from vox.live import Layout, RATE, STREAM_PAD, WORD, EOS

STUDY = Path(__file__).resolve().parents[1] / "manifests/wire-study.json"
PLAN = load(STUDY)
NATIVE = "native"
VLLM = "vllm"


def visits():
    rng = random.Random(PLAN["seed"])
    row = [NATIVE, VLLM]
    rng.shuffle(row)
    return [*row, *reversed(row)] * 2


def ordered(clips, visit):
    rows = sorted(clips, key=lambda r: r["id"])
    random.Random(PLAN["seed"] + visit // 2).shuffle(rows)
    return rows


class Pieces:
    """One delta per decision even for blanks and split UTF-8. Never emit marker commits."""

    def __init__(self, piece):
        self.piece = piece
        self.decoder = codecs.getincrementaldecoder("utf-8")("strict")
        self.parts = []

    def push(self, token):
        text = "" if token in (EOS, STREAM_PAD, WORD) else self.decoder.decode(self.piece(token))
        self.parts.append(text)
        return text

    def final(self, expected):
        text = "".join(self.parts) + self.decoder.decode(b"", final=True)
        require(text.strip() == expected, "decoder and delta text disagree")
        return text


def message(ws):
    data = json.loads(ws.recv(timeout=40))
    require(isinstance(data, dict) and type(data.get("type")) is str, "invalid event")
    return data


def respond(ws, kind, **fields):
    ws.send(json.dumps(dict(type=kind, **fields), ensure_ascii=False))


class NativeServer:
    """One connection at a time, bounded frame size, synchronous callbacks on the executing thread."""

    def __init__(self, engine, alias):
        self.lock = Lock()
        self.session = engine.create_streaming_session(on_tick=self.tick)
        self.alias = alias
        self.peer = None

    def tick(self, row):
        require(row["index"] == len(self.pieces.parts), "missing tick")
        respond(self.peer, "transcription.delta", delta=self.pieces.push(row["token"]))

    def __call__(self, ws):
        if ws.request.path != "/v1/realtime" or not self.lock.acquire(False):
            ws.close(1008, "wrong route or busy")
            return
        try:
            self.peer = ws
            s = self.session
            s.reset()
            self.pieces = Pieces(s.backend.piece)
            respond(ws, "session.created", id=uuid4().hex)
            first = message(ws)
            require(first["type"] == "session.update" and first["model"] == self.alias, "unknown model")
            require(message(ws) == {"type": "input_audio_buffer.commit"}, "missing start commit")
            while True:
                packet = message(ws)
                if packet == {"type": "input_audio_buffer.commit", "final": True}:
                    break
                require(
                    packet["type"] == "input_audio_buffer.append" and not s.stop_reason, "early stop"
                )
                raw = base64.b64decode(packet["audio"], validate=True)
                require(0 < len(raw) <= 2560 and len(raw) % 2 == 0, "bad PCM16 packet")
                x = array("f", (t / 32768 for t in array("h", raw)))
                s.accept_audio(x, RATE)
                s.decode()
            result = s.finish()
            require(
                not result.unconsumed_samples and result.decisions == len(self.pieces.parts),
                "incomplete session",
            )
            text = self.pieces.final(result.text)
            n = s.layout.prefix
            respond(
                ws,
                "transcription.done",
                text=text,
                usage=dict(
                    prompt_tokens=n,
                    completion_tokens=result.decisions,
                    total_tokens=n + result.decisions,
                ),
            )
        finally:
            self.peer = None
            self.lock.release()


def serve(opts):
    import torch
    from websockets.sync.server import serve as listen
    from vox import doctor
    from vox.online import LiveTranscriber

    locked = load(opts.lock)
    ready = speakers.card(doctor.diagnose(role="development"))
    require(ready == locked["identity"], "native build identity changed")
    config = locked["selection"]["selected"]
    audio, decoder, frontend = speakers.arm(config)
    start = monotonic_ns()
    engine = LiveTranscriber(audio=audio, decoder=decoder, frontend=frontend)
    alias = "native-" + uuid4().hex
    handler = NativeServer(engine, alias)
    if audio == "fused":
        require(
            handler.session.backend.audio_graph.stats()["audio_binary_sha256"]
            == locked["proof_sha256"]["audio_binary_sha256"],
            "unverified audio binary",
        )
    torch.cuda.synchronize()
    with listen(
        handler, "127.0.0.1", opts.port, compression=None, max_size=8192, max_queue=16, close_timeout=5
    ) as server:
        signal.signal(signal.SIGTERM, lambda *_: server.shutdown())
        speakers.write(
            opts.record,
            dict(
                alias=alias,
                port=opts.port,
                identity=ready,
                config=config,
                lock_sha256=digest(opts.lock),
                init_ms=(monotonic_ns() - start) / 1e6,
                driver=digest(__file__),
            ),
        )
        try:
            server.serve_forever()
        finally:
            handler.session.close()


def ordinal(r):
    """End-to-end packet-scheduled wire timestamps only. Never infer a server acknowledgment."""
    layout = Layout(PLAN["delay_ms"])
    n = r["samples"]
    count = layout.decisions(n)
    require(
        r["status"] == "COMPLETE"
        and r["complete"]
        and r["round_eof"]
        and r["sent_samples"] == n
        and r["pcm_f32le_sha256"] == r["decoded_f32le_sha256"]
        and not r["dropped_samples"]
        and r["eof_padding_samples"] == (-n % 1280)
        and len(r["packets"]) == (n + 319) // 320,
        "incomplete or different input",
    )
    for j, p in enumerate(r["packets"], 1):
        end = min(320 * j, n)
        require(
            p["end_sample"] == end
            and p["due_ns"] == r["origin_ns"] + end * 62500
            and p["due_ns"] <= p["ready_ns"] <= p["dequeued_ns"] <= p["send_ns"] <= p["sent_ns"],
            "incorrect packet timeline",
        )
    require(
        len(r["deltas"]) == count
        and r["usage"]
        == dict(
            prompt_tokens=layout.prefix, completion_tokens=count, total_tokens=count + layout.prefix
        ),
        "delta ordinal unavailable",
    )
    values = []
    last = r["origin_ns"]
    for i, row in enumerate(r["deltas"]):
        end = layout.bounds(i)[1]
        receipt = row["received_ns"]
        packet = r["packets"][(min(end, n) - 1) // 320]
        require(
            min(end, n) <= row["sent_samples"] <= n
            and max(last, packet["sent_ns"], r["origin_ns"] + min(end, n) * 62500)
            <= receipt
            <= r["final_ns"],
            "early or misordered wire event",
        )
        last = receipt
        if i and end <= n:
            values.append((receipt - r["origin_ns"] - end * 62500) / 1e6)
    require(values, "no non-drain ordinal")
    return values


def one(launch, arm, path, out, clip=None, ref=None):
    r = wire.new_run(True)
    r.update(
        samples=clip["samples"] if clip else 49600,
        mode=arm + "-websocket",
        spec=digest(STUDY),
        client_sha256=digest(__file__),
        transport_sha256=digest(wire.__file__),
        clip_id=clip["id"] if clip else "174-84280-0009",
        alias=launch["alias"],
    )
    try:
        asyncio.run(wire.transport(path, r, launch, 60))
        r.update(status="COMPLETE", complete=True)
        r["summary"] = wire.summarize(r)
        if clip:
            require(
                r["pcm_f32le_sha256"] == clip["pcm_f32le_sha256"] and digest(path) == clip["wav_sha256"],
                "wrong wire sample",
            )
            r["score"] = score(ref, r["events"], r["origin_ns"], r["final_text"], r["samples"])
            require(r["score"]["complete"] and not r["score"]["early_receipts"], "missing or early text")
        r["wire_ordinal_ms"] = ordinal(r)
        print(r["clip_id"], len(r["deltas"]), r["summary"]["finalization_ms"], flush=True)
    except BaseException as exc:
        r.update(status="FAIL", complete=False, error=repr(exc))
        raise
    finally:
        speakers.write(out, r)
    return r


def validate_server(launch, name, lock):
    if name == VLLM:
        wire.check_launch(launch)
        require(
            not launch.get("trace")
            and not launch["metrics"]
            and launch["hardware_role"] == "development",
            "profiled or wrong server",
        )
    else:
        require(
            launch["lock_sha256"] == digest(lock)
            and launch["identity"] == load(lock)["identity"]
            and launch["driver"] == digest(__file__)
            and launch["config"] == load(lock)["selection"]["selected"],
            "native server identity changed",
        )


def telemetry():
    # Keep both transport clients free of CUDA, torch and any vendor model imports.
    fields = "clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used"
    raw = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,nounits,noheader"],
            timeout=5,
            text=True,
        )
        .strip()
        .split(",")
    )
    return dict(
        zip(
            ("sm_mhz", "memory_mhz", "power_w", "temperature_c", "memory_mib"),
            map(float, raw),
            strict=True,
        )
    )


def visit(opts):
    out = opts.out
    out.mkdir(parents=True, exist_ok=False)
    launch = load(opts.record)
    arm = opts.arm if opts.short else visits()[opts.visit]
    require(arm == opts.arm, "order changed")
    validate_server(launch, arm, opts.lock)
    receipt = dict(
        status="OPEN",
        server=launch,
        arm=arm,
        visit=opts.visit,
        short=opts.short,
        start=monotonic_ns(),
        plan=digest(STUDY),
        records=[],
    )
    speakers.write(out / "plan.json", receipt)
    try:
        warm = one(launch, arm, opts.clip, out / "warm.json.gz")
        require(
            warm["pcm_f32le_sha256"]
            == "3cb0969c9a99f0124d8f9a7eacfaedbc3ed641dfbffc29a176e039caa680d086",
            "wrong warmup recording",
        )
        with TemporaryDirectory() as temp:
            base, rows = speakers.inputs(
                opts.corpus, speakers.SMOKE if opts.short else speakers.FULL, Path(temp)
            )
            for c in ordered(rows, opts.visit):
                path = out / (c["id"] + ".json.gz")
                before = telemetry()
                r = one(launch, arm, base / c["file"], path, c, speakers.reference(base, c))
                receipt["records"].append(
                    dict(file=path.name, sha256=digest(path), before=before, after=telemetry())
                )
                require(
                    before and 0 < before["memory_mib"] < 30720, "incomplete telemetry or memory limit"
                )
        receipt.update(status="COMPLETE", end=monotonic_ns())
    except BaseException as exc:
        receipt.update(status="FAILED", error=repr(exc))
        raise
    finally:
        speakers.write(out / "receipt.json", receipt)


def report(opts):
    """Repeat every score from the immutable acoustic references and raw receipts."""
    base, rows = speakers.inputs(opts.corpus, speakers.FULL, None)
    units = {k: defaultdict(list) for k in (NATIVE, VLLM)}
    timing = {k: [] for k in units}
    before = {}
    ids = {}
    modes = set()
    end = 0
    for i, name in enumerate(visits()):
        d = opts.out / str(i) / "wire"
        receipt = load(d / "receipt.json")
        validate_server(receipt["server"], name, opts.lock)
        if name == VLLM:
            modes.add(receipt["server"]["graph_request"])
        require(
            receipt["status"] == "COMPLETE"
            and not receipt["short"]
            and receipt["arm"] == name
            and receipt["visit"] == i
            and receipt["plan"] == digest(STUDY)
            and end <= receipt["start"] < receipt["end"],
            "wrong visit, clock or study",
        )
        end = receipt["end"]
        for c, item in zip(ordered(rows, i), receipt["records"], strict=True):
            path = d / (c["id"] + ".json.gz")
            require(
                item["file"] == path.name and digest(path) == item["sha256"],
                "changed recording or order",
            )
            r = json.loads(gzip.decompress(path.read_bytes()))
            require(
                r["spec"] == digest(STUDY)
                and r["mode"] == name + "-websocket"
                and r["alias"] == receipt["server"]["alias"]
                and r["client_sha256"] == digest(__file__)
                and r["transport_sha256"] == digest(wire.__file__)
                and r["pcm_f32le_sha256"] == c["pcm_f32le_sha256"]
                and r["clip_id"] == c["id"],
                "changed engine or input",
            )
            seq = ordinal(r)
            require(seq == r["wire_ordinal_ms"] and r["summary"] == wire.summarize(r), "timing drift")
            ref = speakers.reference(base, c)
            result = score(ref, r["events"], r["origin_ns"], r["final_text"], r["samples"])
            require(
                result == r["score"] and result["complete"] and not result["early_receipts"],
                "score changed",
            )
            sp = c["speaker"]
            require(ids.setdefault((name, sp), r["final_text"]) == r["final_text"], "unstable repeat")
            units[name][sp].append(result)
            timing[name].extend(seq)
            before.setdefault(name, []).append(item["before"])
    require(len(modes) == 1, "mixed vLLM configurations")
    words = paired(units[VLLM], units[NATIVE], repeats=4, seed=PLAN["seed"], draws=10000)
    service = {
        name: dict(wire.describe(v), over_80ms=sum(x > 80 for x in v)) for name, v in timing.items()
    }
    return dict(
        scope=PLAN["scope"],
        mode=next(iter(modes)),
        order=visits(),
        words=words,
        wire_ordinal_ms=service,
        native_p95_ordinal_reduction=1 - service[NATIVE]["p95"] / service[VLLM]["p95"],
        max_sampled_mib={
            name: max(row["memory_mib"] for row in records) for name, records in before.items()
        },
        eligible_server_id_comparison=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("serve", "client", "audit", "order"))
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--short", action="store_true")
    p.add_argument("--arm", choices=(VLLM, NATIVE))
    p.add_argument("--visit", type=int, choices=range(8), default=0)
    for key in ("record", "clip", "corpus", "out", "lock"):
        p.add_argument("--" + key, type=Path)
    opts = p.parse_args()
    require(
        digest(wire.SPEC) == PLAN["live_study_sha256"]
        and speakers.live_corpus.MANIFEST_SHA256 == PLAN["corpus_sha256"],
        "protocol changed",
    )
    if opts.operation == "serve":
        serve(opts)
    if opts.operation == "client":
        visit(opts)
    if opts.operation == "order":
        print(*visits())
    if opts.operation == "audit":
        print(json.dumps(report(opts), indent=2))


if __name__ == "__main__":
    main()
