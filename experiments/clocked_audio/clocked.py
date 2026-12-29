"""Development diagnostic: change only packet phase on the installed Ordered4 v1 client.

Run as an absolute script with -BuP. The spawned sender must not import the model.
--check requires only Python and NumPy; no Voxtral checkout or hardware.
"""

import argparse
from bisect import bisect_left
from contextlib import closing, contextmanager
from hashlib import sha256
from importlib import metadata, util
import json
import math
import multiprocessing as mp
from pathlib import Path
import queue
import re
import sys
from time import monotonic_ns as clock

ARMS = ("normal", "aligned")
# The two-arm balance used in audio.sass/experiments/ordered4/paced.py, with
# normal in the control slot. Publish the actual rows, not just an RNG seed.
ORDER = [list(ARMS[::step]) for step in (1, -1, -1, 1, -1, 1)]
SEED, DRAWS = 20261227, 10_000
CLIP, SAMPLES, NS = "1673-143396-0006", 254_720, 62_500
FLAC = "c505126094ba9bfc874b2a34994cf7426ff926e33681046a0eeaa27567dfad72"
PCM = "2b366761d08ef6fe579a8d604a414f12e2bbe63fb4727f847d545c5f9262f3d8"
VOX = "d6dbb708a17232048d2476b2d3917b0732c4cb13"
MODEL = "8160ae27f7475eb76809dc4ac296817a05fc60e8"
CHECKPOINT = "e745e4902df6a4c48f29f2f8dc1f6d0fb4cc73c7156bc45923451a5bcdfcd1d6"
IMAGE = "cf0a33aabd8154d2d12e7c672cc33bb9da7089da840a9459d45991efa0a8d2a7"
KIND = "experimental:ordered4:v1"
# SHA256 of sorted relative source-file digests, as in Ordered4 bind_install.py.
PACKAGES = {
    "audio_sass": ("1.0.0.dev6", "c1f0e48c6ab89d05f453265a42733796053aeb7bba58028e013d500b2ab767bc"),
    "audio_sass_ordered4": (
        "0.1.0.dev1",
        "a4a4d49331d0f939de3b882cf6dfe71726ac7269346755d1570ede971f2a7229",
    ),
}
# Timing-free pins from the released Ordered4 public debug visits, not targets
# chosen from the new runs. Hash the same JSON payloads as paced.record.
OUTPUT = dict(
    ids_sha256="cbf4d41441e923488375aa8bb9457d15d97630f9b9e681fab23a631acbd041a4",
    text_sha256="8b98c09bd53b8accd9e297ffb98714f350b25926c2f6746b85758dbfef45a2c6",
    callbacks_sha256="c23b1e30e3692f9c32be1a61b381bc89b79d33c88d9ffd1dea1b4e1f5fdc2f5b",
    stop="audio-cap",
    decisions=209,
    pcm_sha256=PCM,
)
EVENT_SHAPE = "857c1ba6dc020ea8f852d13347613277c4da96df4f5559fe755887b294eab837"
GRAPH = dict(
    kind=KIND,
    captures=1,
    replays=208,
    fill_replays=149,
    eager_fill_ticks=0,
    encoder_positions=988,
    device_next=[988, 989, 990, 991],
    decoder_host=247,
    decoder_device=247,
    decoder_graphs=0,
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False, sort_keys=True)


def digest(value):
    return sha256(compact(value).encode()).hexdigest()


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as fp:
        print(json.dumps(value, sort_keys=True, allow_nan=False, indent=2), file=fp)


def ends(arm):
    require(arm in ARMS, "unknown phase")
    return [*range(320 if arm == "normal" else 200, SAMPLES, 320), SAMPLES]


# Adapted from ../live_next/source.py (d929256). Keep the spawn, bounded
# nonblocking producer and absolute waits; specialize to this clip and also
# timestamp immediately BEFORE SoundFile.read. No repo added to sys.path.
def _sender(path, arm, packets, stop):
    try:
        import soundfile as sf

        with sf.SoundFile(path) as f:
            require((f.samplerate, f.channels, f.frames) == (16000, 1, SAMPLES), "wrong source")
            origin = clock() + 100_000_000
            packets.put(("start", origin, f.frames))
            h = sha256()
            offset = sent = dropped = 0
            for end in ends(arm):
                due = origin + end * NS
                while (left := due - clock()) > 0:
                    if stop.wait(left / 1e9):
                        return
                if stop.is_set():
                    return
                read = clock()
                data = f.read(end - offset, dtype="float32")
                require(
                    data.size == end - offset and all(map(math.isfinite, memoryview(data))), "bad PCM"
                )
                h.update(data.tobytes())
                try:
                    packets.put_nowait(("pcm", offset, due, read, clock(), data))
                    sent += data.size
                except queue.Full:
                    dropped += data.size
                offset = end
            packets.put(("end", offset, sent, dropped, h.hexdigest()))
    except BaseException as exc:
        packets.put(("error", type(exc).__name__))


@contextmanager
def source(path, arm):
    ctx = mp.get_context("spawn")
    q, stop = ctx.Queue(256), ctx.Event()
    p = ctx.Process(target=_sender, args=(str(path), arm, q, stop))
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


def paced(client, path, arm):
    """Same Client.feed, tick, receive and finish; only the packet source differs."""
    r = client.data
    require(
        r["clock"] == "paced"
        and r.get("reused") is True
        and not client.show
        and not client.session.ids
        and client.session.received == 0
        and not client.session.stop_reason,
        "expected a reset, quiet paced client",
    )
    received, h = 0, sha256()
    expected = iter(ends(arm))
    with source(path, arm) as packets:
        label, r["origin_ns"], r["samples"] = next(packets)
        require(label == "start" and r["samples"] == SAMPLES, "wrong duration")
        for msg in packets:
            now = clock()
            if msg[0] == "end":
                _, total, sent, dropped, sender = msg
                r.update(
                    total=total,
                    sent=sent,
                    dropped=dropped,
                    receiver_sha256=h.hexdigest(),
                    pcm_f32le_sha256=sender,
                )
                require(
                    total == sent == received == SAMPLES
                    and dropped == 0
                    and next(expected, None) is None
                    and sender == h.hexdigest() == PCM,
                    "dropped or changed PCM",
                )
                client.finish()
                return r
            label, offset, due, read, ready, pcm = msg
            end = received + len(pcm)
            require(
                label == "pcm"
                and received == offset
                and end == next(expected, None)
                and r["origin_ns"] + end * NS == due <= read <= ready <= now
                and not client.session.stop_reason,
                "gap, wrong phase or early packet",
            )
            h.update(pcm)
            received = end
            client._last = dict(
                end_sample=end, due_ns=due, read_ns=read, ready_ns=ready, dequeued_ns=now
            )
            r["packets"].append(client._last)
            client.feed(pcm)
    raise RuntimeError("missing sender completion")


def signature(r):
    callbacks = [
        [e[k] for k in ("index", "kind", "text", "draining", "audio_samples")] for e in r["events"]
    ]
    require(
        r["complete"]
        and r["delay_ms"] == 480
        and r["samples"] == SAMPLES
        and not r["unconsumed"]
        and len(r["ticks"]) == len(r["ids"])
        and all(
            t["token"] == token
            and t["position"] == 38 + i
            and t["samples"] == min(t["required"], SAMPLES)
            for i, (t, token) in enumerate(zip(r["ticks"], r["ids"]))
        ),
        "incomplete decisions",
    )
    return dict(
        ids_sha256=digest(r["ids"]),
        text_sha256=digest(r["final_text"]),
        callbacks_sha256=digest(callbacks),
        stop=r["stop_reason"],
        decisions=len(r["ids"]),
        pcm_sha256=r["pcm_f32le_sha256"],
    )


def timings(r):
    origin = r["origin_ns"]

    def stamps(row, *keys):
        return [row[k] - origin if k in row else None for k in keys]

    return dict(
        packets=[
            [p["end_sample"], *stamps(p, "due_ns", "read_ns", "ready_ns", "dequeued_ns")]
            for p in r["packets"]
        ],
        ticks=[
            [
                t["index"],
                t["required"],
                t["draining"],
                *stamps(
                    t,
                    "due_ns",
                    "packet_due_ns",
                    "ready_ns",
                    "dequeued_ns",
                    "begin_ns",
                    "id_ns",
                    "delivered_ns",
                ),
            ]
            for t in r["ticks"]
        ],
        events=[
            [
                e["index"],
                e["kind"],
                bool(e["text"].strip()),
                e["draining"],
                e["audio_samples"],
                *stamps(e, "id_ns", "received_ns"),
            ]
            for e in r["events"]
        ],
        eof_ns=r["eof_ns"] - origin,
        final_ns=r["final_ns"] - origin,
        high_water=r["peak_pending_samples"],
        total=r["total"],
        sent=r["sent"],
        dropped=r["dropped"],
        receiver_sha256=r["receiver_sha256"],
    )


def integers(*xs):
    return all(type(x) is int for x in xs)


def measure(row):
    """Reconstruct each enabling packet independently; all observations in integer ns."""
    packets, ticks, events = row["packets"], row["ticks"], row["events"]
    eof, final = row["eof_ns"], row["final_ns"]
    expected = ends(row["arm"])
    require(
        integers(eof, final, row["total"], row["sent"], row["dropped"], row["high_water"])
        and row["sent"] == row["total"] == SAMPLES
        and row["dropped"] == 0
        and row["receiver_sha256"] == PCM
        and len(packets) == len(expected)
        and row["high_water"] == expected[bisect_left(expected, 9000)]
        and len(ticks) == 209
        and eof <= final,
        "lost input or decisions",
    )
    times = {
        k: []
        for k in (
            "scheduled_to_id",
            "ready_to_id",
            "scheduled_to_delivery",
            "ready_to_delivery",
            "id_service",
            "packet_rounding",
            "sender_jitter",
            "queue_transport",
            "ready_to_text",
            "ready_to_commit",
            "required_to_commit",
            "packet_due_to_commit",
        )
    }
    previous_ready = previous_dequeue = 0
    for want, (end, due, read, ready, deq) in zip(expected, packets, strict=True):
        require(
            integers(end, due, read, ready, deq)
            and end == want
            and due == end * NS
            and max(previous_ready, due) <= read <= ready <= deq <= eof
            and previous_dequeue <= deq,
            "wrong phase, reordered or early PCM",
        )
        previous_ready, previous_dequeue = ready, deq
        times["sender_jitter"].append(ready - due)
        times["queue_transport"].append(deq - ready)
    previous = 0
    for i, (idx, end, draining, due, pdue, ready, deq, begin, host, delivered) in enumerate(ticks):
        require(
            integers(idx, end, begin, host, delivered)
            and idx == i
            and end == (9000 if not i else (7 + i) * 1280 + 200)
            and draining is (end > SAMPLES)
            and previous <= begin <= host <= delivered <= final,
            "decision clock",
        )
        previous = delivered
        if draining:
            require((due, pdue, ready, deq) == (None,) * 4 and eof <= begin, "early drain")
            continue
        k = bisect_left(expected, end)
        _, scheduled, _, released, arrived = packets[k]
        limit = packets[k + 1][-1] if k + 1 < len(packets) else eof
        require(
            integers(due, pdue, ready, deq)
            and due == end * NS
            and (pdue, ready, deq) == (scheduled, released, arrived)
            and deq <= begin <= delivered <= limit,
            "wrong enabling packet",
        )
        if i:
            times["scheduled_to_id"].append(host - due)
            times["ready_to_id"].append(host - ready)
            times["scheduled_to_delivery"].append(delivered - due)
            times["ready_to_delivery"].append(delivered - ready)
            times["id_service"].append(host - begin)
            times["packet_rounding"].append(pdue - due)
    require(digest([e[:4] for e in events]) == EVENT_SHAPE, "changed callback sequence")
    previous = 0
    for idx, kind, visible, draining, samples, event_id, received in events:
        _, end, drain, due, pdue, ready, _, _, host, delivered = ticks[idx]
        # On audio-cap the tail commit and final follow the last on_tick.
        lo, hi = (delivered, final) if idx == 208 else (host, delivered)
        require(
            integers(samples, event_id, received)
            and samples == min(end, SAMPLES)
            and drain is draining
            and host == event_id
            and max(previous, lo) <= received <= hi,
            "mistimed text callback",
        )
        previous = received
        if not draining and visible and kind != "final":
            times["ready_to_text"].append(received - ready)
            if kind == "commit":
                times["ready_to_commit"].append(received - ready)
                times["required_to_commit"].append(received - due)
                times["packet_due_to_commit"].append(received - pdue)
    require(len(times["scheduled_to_id"]) == 191 and len(times["ready_to_commit"]) == 48, "coverage")
    times["finalization"] = [final - SAMPLES * NS]
    times["prefill_to_id"] = [ticks[0][-2] - ticks[0][3]]
    return times


def quantile(xs, p):
    return xs[(p * len(xs) + 99) // 100 - 1]


def describe(values):
    xs = sorted(values)
    return dict(n=len(xs), max=xs[-1] / 1e6, **{f"p{p}": quantile(xs, p) / 1e6 for p in (50, 95, 99)})


def deadlines(values):
    return dict(
        p99_lt_15ms=quantile(sorted(values), 99) < 15_000_000,
        under_80ms=sum(v < 80_000_000 for v in values),
        at_least_80ms=sum(v >= 80_000_000 for v in values),
        over_80ms=sum(v > 80_000_000 for v in values),
    )


def paired(blocks):
    """Same multinomial paired-block draws as audio_sass.statistics.paired.

    Pool with multiplicities before taking each rank. Only 462 distinct
    multiplicity patterns for six pairs, so sort each just once per endpoint.
    """
    import numpy as np

    n = len(ORDER)
    weights = np.random.default_rng(SEED).multinomial(n, [1 / n] * n, size=DRAWS)
    draws, counts = np.unique(weights, axis=0, return_counts=True)
    effects = {}
    for key in (
        "scheduled_to_id",
        "ready_to_id",
        "scheduled_to_delivery",
        "ready_to_commit",
        "required_to_commit",
        "packet_due_to_commit",
    ):

        def savings(w):
            a, b = [
                sorted(
                    v
                    for block, repeat in zip(blocks[arm], w, strict=True)
                    for _ in range(repeat)
                    for v in block[key]
                )
                for arm in ARMS
            ]
            return [quantile(a, p) - quantile(b, p) for p in (95, 99)]

        observed = savings([1] * n)
        sampled = np.repeat([savings(w) for w in draws], counts, axis=0)
        sampled.sort(axis=0)
        effects[key] = {
            f"p{p}": dict(
                saving_ms=observed[i] / 1e6,
                paired_95_ms=[float(sampled[j, i]) / 1e6 for j in (249, 9749)],
            )
            for i, p in enumerate((95, 99))
        }
    return effects


def plan(installed_sha256, decoder_sha256, audio_sha256):
    for value in (installed_sha256, decoder_sha256, audio_sha256):
        require(re.fullmatch("[0-9a-f]{64}", value), "invalid provenance")
    return dict(
        scope="Development: one public debug clip repeated on one board. Not word-end latency or WER.",
        primary="Steady required-sample deadline to host ID: p99 <15 ms per visit and pooled per arm.",
        clip=CLIP,
        clip_sha256=FLAC,
        samples=SAMPLES,
        rate=16000,
        first=dict(normal=320, aligned=200),
        packet=320,
        model_revision=MODEL,
        checkpoint_sha256=CHECKPOINT,
        order=ORDER,
        seed=SEED,
        paired_draws=DRAWS,
        warmup_bursts=2,
        expected=OUTPUT,
        device="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        torch="2.15.0+cu132",
        vox=VOX,
        decoder="full",
        factor=3,
        frontend="cached",
        delay_ms=480,
        kind=KIND,
        installed_sha256=installed_sha256,
        decoder_sha256=decoder_sha256,
        audio_sha256=audio_sha256,
        packages={k: list(v) for k, v in PACKAGES.items()},
        image_sha256=IMAGE,
        source_sha256=file_hash(__file__),
    )


def summarize(folder):
    require(not (folder / "failure.json").exists(), "incomplete run")
    design = json.loads((folder / "plan.json").read_text())
    want = plan(design["installed_sha256"], design["decoder_sha256"], design["audio_sha256"])
    require(compact(design) == compact(want), "different plan or source")
    warm = json.loads((folder / "warmup.json").read_text())
    require(compact(warm) == compact([dict(output=OUTPUT, graph=GRAPH)] * 2), "wrong warmup")
    logs = (folder / "visits.jsonl").read_text().splitlines()
    require(len(logs) == 2 * len(ORDER), "wrong visit count")
    blocks, visits, previous, dropped = {a: [] for a in ARMS}, [], 0, 0
    for k, line in enumerate(logs):
        i, j = divmod(k, 2)
        arm = ORDER[i][j]
        row = json.loads(line)
        fixed = dict(pair=i, slot=j, arm=arm, output=OUTPUT, graph=GRAPH)
        require(
            compact({key: row[key] for key in fixed}) == compact(fixed)
            and set(row)
            == set(fixed)
            | {
                "packets",
                "ticks",
                "events",
                "total",
                "sent",
                "dropped",
                "receiver_sha256",
                "high_water",
                "origin_offset_ns",
                "eof_ns",
                "final_ns",
            }
            and compact(row) == line
            and integers(row["origin_offset_ns"])
            and row["origin_offset_ns"] >= previous,
            "mismatched or overlapping visit",
        )
        values = measure(row)
        previous = row["origin_offset_ns"] + row["final_ns"]
        blocks[arm].append(values)
        dropped += row["dropped"]
        visits.append(
            dict(
                pair=i,
                slot=j,
                arm=arm,
                dropped_samples=row["dropped"],
                scheduled_to_id=describe(values["scheduled_to_id"]),
                **deadlines(values["scheduled_to_id"]),
            )
        )
    pooled = {}
    for arm, rows in blocks.items():
        series = {key: [v for row in rows for v in row[key]] for key in rows[0]}
        pooled[arm] = dict(
            metrics={key: describe(values) for key, values in series.items()},
            all_visits_p99_lt_15ms=all(v["p99_lt_15ms"] for v in visits if v["arm"] == arm),
            **deadlines(series["scheduled_to_id"]),
        )
    return dict(
        scope=design["scope"],
        units="ms",
        pairs=len(ORDER),
        visits=visits,
        pooled=pooled,
        saving="normal minus aligned",
        effects=paired(blocks),
        dropped_samples=dropped,
        sha256={
            name: file_hash(folder / name) for name in ("plan.json", "warmup.json", "visits.jsonl")
        },
    )


def check(folder):
    summary = summarize(folder)
    saved = (folder / "summary.json").read_text()
    require(
        saved == json.dumps(summary, sort_keys=True, allow_nan=False, indent=2) + "\n",
        "changed report or logs",
    )
    return summary


def preflight(receipt):
    """Refuse a source checkout shadowing either of the two released wheels."""
    demo = json.loads(receipt.read_text())
    require(
        demo["status"] == "PASS"
        and demo["kind"] == KIND
        and demo["frontend"] == "cached"
        and demo["installed"] == [v[0] for v in PACKAGES.values()]
        and demo["sha256"] == "db1a1c6b4e45ca6e1dea983a3a68bdfd8a4d1e96b5d274749d5f31e059629b81"
        and demo["driver_sha256"] == "7ce585a9771a6490325bc1ce3e23fb021ab180402dceab2294e076ff4c642987"
        and demo["demo_sha256"] == "886bf44ea1824718becb76722efb0c13b2980631780245feddfe1786d3401ee3"
        and demo["ids_sha256"] == "9ca98a44eaf9940aeecb8348d7dbb8fff7800abbcca8957b24c28ef23340abfc"
        and demo["text_sha256"] == "88e44e641e6b1174780ff087a24505424465e295428157b9edf74f7b93a7c71c"
        and re.fullmatch("[0-9a-f]{64}", demo["proof_sha256"])
        and demo["image_sha256"] == IMAGE
        and demo["decisions"] == 49
        and all(demo[k] is True for k in ("same_on_reuse", "same_on_reopen", "concurrent_rejected")),
        "need a passing installed v1 demo",
    )
    for name, (version, payload) in PACKAGES.items():
        dist = metadata.distribution(name)
        base = Path(dist.locate_file(name)).resolve(strict=True)
        spec = util.find_spec(name)
        require(
            sys.prefix != sys.base_prefix
            and base.is_relative_to(Path(sys.prefix).resolve())
            and dist.version == version
            and spec
            and Path(spec.origin).resolve() == base / "__init__.py",
            "shadowed or wrong wheel",
        )
        files = {
            p.relative_to(base).as_posix(): file_hash(p)
            for p in base.rglob("*")
            if p.is_file() and p.parent.name != "__pycache__"
        }
        require(
            sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() == payload,
            "installed package differs from release",
        )


def run(args):
    preflight(args.installed)
    import torch
    import audio_sass_ordered4 as installed
    from audio_sass_ordered4.replay import _binding, _compare, _coverage
    from audio_sass.evidence import pinned_vox
    from vox import assets
    from vox.doctor import check_plan
    from vox.runtime import pcm
    from bench import live_replay
    import _vox

    pinned_vox()
    require(
        Path(live_replay.__file__).resolve() == assets.ROOT / "bench/live_replay.py"
        and Path(_vox.__file__).resolve().parent == (assets.ROOT / ".build/current").resolve()
        and assets.revision() == VOX
        and assets.REV == MODEL
        and assets.FILES["model.safetensors"] == CHECKPOINT,
        "wrong Voxtral runtime or model",
    )
    (path,) = (p for r, p in assets.cases("debug") if r["id"] == CLIP)
    require(file_hash(path) == FLAC, "different recording")
    engine = installed.load(args.build, frontend="cached")
    graph = engine._graph
    stats = engine.diagnostics()
    require(stats["native"]["image_sha256"] == IMAGE and engine.layout.prefix == 39, "changed build")
    design = plan(file_hash(args.installed), file_hash(_vox.__file__), stats["audio_binary_sha256"])
    write(args.out / "plan.json", design)
    with closing(live_replay.Client(engine, "burst")) as client:
        b = client.session.backend
        check_plan(b.plan, role="development")
        binding = _binding(graph, b.native)

        def attest(r):
            # These synchronization, parity and storage checks are outside the timers.
            torch.cuda.synchronize()
            a = r["audio"]
            _coverage(a, "v1", 208)
            require(
                b.audio_graph is graph
                and a == graph.stats()
                and _binding(graph, b.native) == binding
                and b.owner.frontend == "cached"
                and b.owner.mode == "full"
                and b.owner.factor == 3
                and b.owner.profile == "none"
                and not b.capture_ms
                and b.expected == 209
                and graph._state.seen == a["encoder_positions"],
                "changed graph or decoder",
            )
            state = {
                k: a[k]
                for k in (
                    "kind",
                    "captures",
                    "replays",
                    "fill_replays",
                    "eager_fill_ticks",
                    "encoder_positions",
                )
            }
            state.update(
                device_next=graph._state.positions.tolist()[0],
                decoder_host=b.native.position,
                decoder_device=int(b.native.ctrl[1].item()),
                decoder_graphs=len(b.native.graphs),
            )
            output = signature(r)
            require(output == OUTPUT and state == GRAPH, "changed public decode or cursor")
            return dict(output=output, graph=state)

        reference = client.burst(pcm(path))
        warm = [attest(reference)]
        client.reuse("burst")
        second = client.burst(pcm(path))
        _compare(reference, second)
        warm.append(attest(second))
        write(args.out / "warmup.json", warm)
        start = clock()
        with (args.out / "visits.jsonl").open("x", encoding="utf-8") as fp:
            for i, pair in enumerate(ORDER):
                for j, arm in enumerate(pair):
                    client.reuse("paced")
                    torch.cuda.synchronize()
                    require(
                        b.expected == 0
                        and b.native.position is None
                        and b.audio_graph is graph
                        and not graph.stats()["replays"],
                        "incomplete reset",
                    )
                    r = paced(client, path, arm)
                    _compare(reference, r)
                    row = dict(
                        pair=i,
                        slot=j,
                        arm=arm,
                        origin_offset_ns=r["origin_ns"] - start,
                        **attest(r),
                        **timings(r),
                    )
                    values = measure(row)
                    print(compact(row), file=fp, flush=True)
                    print(
                        i, j, arm, "scheduled_to_id_ms", describe(values["scheduled_to_id"]), flush=True
                    )
    write(args.out / "summary.json", summarize(args.out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--build", type=Path)
    p.add_argument("--installed", type=Path)
    args = p.parse_args()
    if args.check:
        if args.build or args.installed:
            p.error("--check takes only --out")
        report = check(args.out)
    else:
        if not (args.build and args.installed):
            p.error("provide --build and --installed or use --check")
        args.out.mkdir(parents=True, exist_ok=False)
        try:
            run(args)
            report = check(args.out)
        except BaseException:
            write(args.out / "failure.json", dict(status="INCOMPLETE"))
            raise
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
