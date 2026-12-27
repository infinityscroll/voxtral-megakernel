"""Local audio.cpp streaming pipe control; NOT a matched BF16 live-study arm."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
from time import monotonic_ns as now

from bench.live_replay import describe, source
from bench.metrics import normalize
from vox.assets import FILES, ROOT, digest, load, save
from vox.contract import REV
from vox.live import Layout
from vox.stream import word_error_rate
from .build import CLI, GGUF, MANIFEST, PIN, gpu

READY = b"audio_input=stdin format=f32le rate=16000 channels=1\n"
SUMMARY = [b"family=voxtral_realtime\n", b"task=asr\n", b"mode=streaming\n"]
PACKET = 320
LAYOUT = Layout(480)


def command(work, diagnostic):
    # A real pipe selects the flushed, labelled, delta-only renderer. No PTY.
    args = ["stdbuf", "-oL", str(work / CLI), "--task", "asr", "--family", "voxtral_realtime",
            "--model", str(work / GGUF), "--model-spec-override", "embedded", "--backend", "cuda",
            "--device", "0", "--threads", "4", "--mode", "streaming", "--do-sample", "false", "--seed", "1234",
            "--audio", "-", "--input-format", "f32le", "--input-rate", "16000", "--input-channels", "1"]
    for option in ("weight_type=bf16", "stream_decode_cache_steps=8192", "stream_batch_tokens=1"):
        args.extend(["--session-option", "voxtral_realtime." + option])
    return args + (["--log-file", "engine.log"] if diagnostic else [])


def upload(path):
    import soundfile as sf

    audio, rate = sf.read(path, dtype="float32")
    if rate != 16000 or audio.ndim != 1 or not len(audio):
        raise ValueError("expected nonempty mono 16 kHz recording")
    checksum = sha256(audio).hexdigest()
    yield "start", now(), len(audio)
    for pos in range(0, len(audio), PACKET):
        yield "pcm", pos, None, None, audio[pos:pos + PACKET]
    yield "end", len(audio), len(audio), 0, checksum


def feed(fd, packets, r):
    label, origin, samples = next(packets)
    if label != "start" or not samples or (r["tail"] == "native" and samples < LAYOUT.first):
        raise ValueError("missing input or too short for native CLI prefill (9000 samples)")
    r.update(origin_ns=origin, samples=samples, packets=[], written_samples=0)
    checksum = sha256()
    for item in packets:
        dequeued = now()
        if item[0] == "end":
            _, total, sent, dropped, expected_sha = item
            r.update(real_eof_ns=dequeued, dropped_samples=dropped, pcm_f32le_sha256=checksum.hexdigest())
            if dropped or not total == sent == r["written_samples"] == samples or expected_sha != checksum.hexdigest():
                raise RuntimeError("dropped, damaged or incomplete PCM")
            # Explicit adapter after *real* EOF only. No EOS handling change inside audio.cpp.
            pad = LAYOUT.padded(samples) - samples if r["tail"] == "layout" else 0
            r["pad_samples"] = pad
            for i in range(0, pad, PACKET):
                block = bytes(4 * min(PACKET, pad - i))
                if os.write(fd, block) != len(block):
                    raise IOError("short padding write")
                checksum.update(block)
            r["wire_f32le_sha256"] = checksum.hexdigest()
            return
        _, offset, due, ready, pcm = item
        n = len(pcm)
        if item[0] != "pcm" or offset != r["written_samples"] or n != min(PACKET, samples - offset):
            r["first_gap_samples"] = offset - r["written_samples"]
            raise ValueError(f"PCM gap or wrong packet size at {offset}")
        if r["clock"] == "paced" and (due != origin + (offset + n) * 62500 or not due <= ready <= dequeued):
            raise ValueError("bad PCM clock or early input")
        data = memoryview(pcm)
        if data.format != "f" or data.ndim != 1 or not all(map(math.isfinite, data)):
            raise ValueError("expected finite mono float32 PCM")
        before = now()
        if os.write(fd, data) != n * 4:
            raise IOError("short PCM write")
        written = now()
        checksum.update(data)
        r["written_samples"] += n
        r["packets"].append(dict(end_sample=offset + n, due_ns=due, ready_ns=ready, dequeued_ns=dequeued,
                                 write_ns=before, written_ns=written))
    raise RuntimeError("missing sender completion")


def parse(lines, r):
    if len(lines) < 5 or lines[0] != READY or lines[-4:-1] != SUMMARY:
        raise ValueError("missing or unexpected CLI stream summary")
    deltas = []
    for i, line in enumerate(lines[1:-4], 1):
        if not line.startswith(b"partial_text=") or not line.endswith(b"\n"):
            raise ValueError("unexpected, truncated or multiline delta")
        deltas.append(dict(received_ns=r["line_ns"][i], text=line[len(b"partial_text="):-1].decode()))
    text = "".join(d["text"] for d in deltas)
    if lines[-1] != b"text_output=" + text.encode() + b"\n":
        raise ValueError("missing final or deltas disagree with text_output")
    final = r["line_ns"][-1]
    if final < r["close_begin_ns"] or (deltas and deltas[0]["received_ns"] < r["origin_ns"]):
        raise ValueError("early CLI output")
    r.update(deltas=deltas, final_text=text, final_ns=final)
    first = next((d["received_ns"] for d in deltas if d["text"].strip()), None)
    origin = r["origin_ns"]
    ms = dict(process_to_ready=(r["ready_ns"] - r["launch_ns"]) / 1e6,
              first_visible_delta=(first - origin) / 1e6 if first else None,
              final_line=(final - origin) / 1e6, process_to_final_line=(final - r["launch_ns"]) / 1e6,
              final_after_real_eof=(final - r["real_eof_ns"]) / 1e6)
    if r["clock"] == "paced":
        end = origin + r["samples"] * 62500
        ms["final_after_scheduled_end"] = (final - end) / 1e6
        ms["sender_jitter"] = describe([(p["ready_ns"] - p["due_ns"]) / 1e6 for p in r["packets"]])
        r["visible_before_scheduled_end"] = bool(first and first < end)
    else:
        r["upload_to_final_rtf"] = (final - origin) / (r["samples"] * 62500)
    r["ms"] = ms


def drive(out, cmd, packet_source, r, timeout):
    """Timestamp complete lines on a dedicated reader; never wait for EOF to read deltas."""
    lines, stamps = [], []
    ready = threading.Event()

    def read():
        try:
            for line in proc.stdout:
                stamps.append(now())
                lines.append(line)
                ready.set()
        finally:
            ready.set()  # wake the producer on startup failure too

    def expire():
        if proc.poll() is None:
            r["timed_out"] = True
            proc.kill()  # also releases a blocked pipe writer

    with (out / "stderr.log").open("xb") as err, ThreadPoolExecutor(1) as pool:
        r.update(command=cmd, timeout_s=timeout, launch_ns=now())
        with subprocess.Popen(cmd, cwd=out, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err) as proc:
            watch = threading.Timer(timeout, expire)
            watch.start()
            reader = pool.submit(read)
            try:
                ready.wait()
                if not lines or lines[0] != READY:
                    raise RuntimeError("no valid PCM readiness header; check stderr.log")
                r["ready_ns"] = stamps[0]
                with packet_source as packets:
                    feed(proc.stdin.fileno(), packets, r)
                    r["close_begin_ns"] = now()
                    proc.stdin.close()
                    r["stdin_closed_ns"] = now()
                if proc.wait():
                    raise RuntimeError(f"CLI exit {proc.returncode}; check stderr.log")
            finally:
                if proc.poll() is None:
                    proc.kill()
                r.update(returncode=proc.wait(), exit_observed_ns=now())
                watch.cancel()
                watch.join()
                reader.result()
                (out / "stdout.log").write_bytes(b"".join(lines))
                r["line_ns"] = stamps
                if r.get("timed_out"):
                    raise TimeoutError("audio.cpp CLI timed out")
    parse(lines, r)


def counters(path, wire_samples):
    # The optional framework log contains aggregate measurements, not per-ID timestamps.
    required = {"text_decoder.decode_cache_steps": 8192, "text_decoder.stream.begin.prompt_tokens": 39,
                "text_decoder.stream.begin.audio_tokens": 39}
    keys = set(required) | {"session.stream.steps_processed", "text_decoder.stream.steps"}
    observed = {}
    for line in path.read_text().splitlines():
        match = re.fullmatch(r"\[TIMING ts=[^]]+\] voxtral_realtime\.(\S+) (\d+)", line)
        if match and match[1] in keys:
            if match[1] in observed:
                raise ValueError("repeated engine counter: " + match[1])
            observed[match[1]] = int(match[2])
    if observed.keys() != keys or not required.items() <= observed.items():
        raise ValueError("missing or incompatible engine counters")
    n = observed["session.stream.steps_processed"]
    if (n < 1 or observed["text_decoder.stream.steps"] != n - 1
            or not LAYOUT.bounds(n - 1)[1] <= wire_samples < LAYOUT.bounds(n)[1]):
        raise ValueError("measured steps disagree with wire length or decoder count")
    return observed


def preflight(work, r):
    meta = load(work / "build.json")
    if (meta["status"] != "BUILT" or meta["source"] != PIN["revision"] or meta["input_sha256"] != FILES
            or meta["model_revision"] != REV or meta["manifest_sha256"] != digest(MANIFEST)
            or not meta["verified_bf16_tensors"]):
        raise ValueError("stale or incomplete audio.cpp build")
    r.update(build_sha256=digest(work / "build.json"), binary_sha256=digest(work / CLI),
             gguf_sha256=digest(work / GGUF), gpu_before=gpu())
    if r["binary_sha256"] != meta["sha256"][CLI] or r["gguf_sha256"] != meta["sha256"][GGUF]:
        raise ValueError("changed CLI or GGUF")
    devices = json.loads(subprocess.check_output([work / CLI, "--list-devices", "--json"], cwd=work, timeout=30))
    cards = [d for d in devices["devices"] if d["backend"] == "cuda"]
    if len(cards) != 1 or cards[0]["index"] != 0 or cards[0]["description"] != r["gpu_before"]["name"]:
        raise RuntimeError("CLI does not see the same single CUDA device")
    r["cli_device"] = cards[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="new directory for this invocation")
    ap.add_argument("--clock", required=True, choices=["paced", "upload"])
    ap.add_argument("--tail", required=True, choices=["native", "layout"])
    ap.add_argument("--diagnostic", action="store_true", help="instrumented CLI log, not clean latency")
    ap.add_argument("--timeout", type=int, default=1200, help="child wall limit in seconds, includes pacing")
    args = ap.parse_args()
    if args.timeout < 1:
        ap.error("--timeout must be positive")
    path, work, out = args.file.resolve(), args.work.resolve(), args.out.resolve()
    out.mkdir(parents=True)
    r = dict(schema="vox.audio-cpp.cli.1", status="INCOMPLETE", eligible=False, reason=PIN["reason"],
             utc=datetime.now(timezone.utc).isoformat(), runner_sha256=digest(__file__),
             source=PIN["revision"], model_revision=REV, delay_ms=480, clock=args.clock, tail=args.tail,
             diagnostic=args.diagnostic, settings=PIN["settings"], boundary="local-cli-pipe", file=path.name)
    try:
        preflight(work, r)
        # Avoid importing NumPy on the timed path when unpickling the first paced packet.
        import numpy as np
        import soundfile as sf

        r.update(numpy=np.__version__, soundfile=sf.__version__, libsndfile=sf.__libsndfile_version__,
                 environment={k: os.getenv(k) for k in ("CUDA_VISIBLE_DEVICES", "CUDA_LAUNCH_BLOCKING",
                              "CUDA_MODULE_LOADING", "GGML_CUDA_DISABLE_GRAPHS", "OMP_NUM_THREADS")},
                 sender_sha256=digest(ROOT / "bench/live_replay.py"), layout_sha256=digest(ROOT / "vox/live.py"))
        packets = source(path, packet_size=PACKET, depth=256) if args.clock == "paced" else nullcontext(upload(path))
        drive(out, command(work, args.diagnostic), packets, r, args.timeout)
        r["gpu_after"] = gpu()
        if args.diagnostic:
            r["measured"] = counters(out / "engine.log", r["samples"] + r["pad_samples"])
        r["file_sha256"] = digest(path)
        for clip in load(ROOT / "manifests/audio.json")["clips"]:
            if clip["split"] == "debug" and r["file_sha256"] == clip["sha256"]:
                r["debug_score"] = word_error_rate([(normalize(clip["text"]), normalize(r["final_text"]))])
        r["status"] = "PIPE_COMPLETE"
    except BaseException as exc:
        r["failure"] = repr(exc)
        raise
    finally:
        r["logs_sha256"] = {p.name: digest(p) for p in out.glob("*.log")}
        save(out / "trace.json", r)
    print(json.dumps({k: r.get(k) for k in ("status", "eligible", "ms", "debug_score", "final_text")}))
    print(digest(out / "trace.json"), out / "trace.json")


if __name__ == "__main__":
    main()
