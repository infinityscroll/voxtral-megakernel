"""Development screen on the same 200-tick tape, retaining one bank per audio algorithm.

Only import CUDA dependencies in the worker. Reuse live_matrix's balanced order,
paired bootstrap and exact stock comparison. Never select from a one-block pilot.
"""

import argparse
import contextlib
import copy
import json
from pathlib import Path
from statistics import mean, median
import time

from vox.assets import digest, load, save
from bench import live_matrix as matrix
from bench.evidence import require, lines
from bench.live_replay import Client, tape

BASE = ("graph/full", "exact/full", "exact/full/cached", "exact/graph-layer/cached")


def checked_arm(label):
    fields = label.split("/")
    if len(fields) == 2:
        fields.append("processor")
    require(
        len(fields) == 3
        and fields[0] in ("eager", "graph", "exact", "fused")
        and fields[1] in matrix.STUDY["controls"]
        and fields[1] != "stock"
        and fields[2] in ("processor", "cached", "cuda"),
        "unknown resident arm",
    )
    return tuple(fields)


def check_counts(name, audio, steps):
    expected, _, features = checked_arm(name)
    require(audio["kind"] == expected, "audio fallback")
    if expected == "eager":
        return
    fill = min(steps, 149)
    count = 1 if expected == "graph" else 150
    require(
        audio["setup_device_cursor_check"]
        and not audio["failed"]
        and audio["prefix_positions"] == 156
        and audio["eager_prefills"] == 1
        and audio["captures"] == audio["setup_replays"] == count
        and audio["eager_fill_ticks"] == (fill if count == 1 else 0)
        and audio.get("fill_replays", 0) == (0 if count == 1 else fill)
        and audio["encoder_positions"] == 156 + 4 * steps
        and audio["staged_continuations"] == steps
        and audio["replays"] == steps - audio["eager_fill_ticks"]
        and audio["blocking_h2d_continuations"] == (0 if features == "cuda" else steps)
        and audio["cuda_cast_continuations"] == (steps if features == "cuda" else 0),
        "wrong encoder capture coverage",
    )


def verify(folder):
    m = matrix.summary(folder)
    require(
        m["plan"] == "resident" and not (folder / "failed.json").exists(), "not a complete resident run"
    )
    arms = m["arms"]
    require(len(set(map(checked_arm, arms))) == len(arms), "duplicate schedule")
    rows = lines(folder / "bursts.jsonl")
    for r in rows:
        check_counts(r["arm"], r["audio"], len(r["ids"]) - 1)
        require(
            r["end_cursor"] == 39 + len(r["ids"]) - 1
            and r["resets"] == 1 + r["block"]
            and r["reset_ms"] >= 0
            and r["prefill_ms"] > 0
            and r["drain_ms"] >= 0
            and r["device_used_bytes"] < 30 * 2**30,
            "bad cursor, reuse or memory",
        )
    for name in arms:
        records = [r for r in rows if r["arm"] == name]
        m["timings"][name].update(
            {
                field: median(r[field] for r in records)
                for field in ("prefill_ms", "drain_ms", "reset_ms", "all_audio_ms")
            }
        )
        m["timings"][name]["max_used_bytes"] = max(r["device_used_bytes"] for r in records)
    times = {a: m["timings"][a]["block_mean_ms"] for a in arms}
    m["pairwise"] = [matrix.effects(times, a, b) for i, a in enumerate(arms) for b in arms[i + 1 :]]
    return m


def memory():
    import torch

    free, total = torch.cuda.mem_get_info()
    require(total - free < 30 * 2**30, "development memory ceiling")
    return total - free


def frontend_check(engine, data):
    """Include CPU staging, H2D and the BF16 cast. Synchronize just for this diagnostic."""
    import torch
    from vox.incremental import process_window
    from vox.live_features import Features
    from vox.stream import quantiles

    fn = {
        "processor": lambda x, first: process_window(engine.proc, x, first),
        "cached": Features(engine.proc, "cached"),
        "cuda": Features(engine.proc, "cuda"),
    }
    host = torch.empty(1, 128, 8, dtype=torch.bfloat16, pin_memory=True)
    device = torch.empty_like(host, device="cuda")
    timings = {name: [] for name in fn}
    changes = {name: dict(max_abs_f32=0.0, bf16_mismatches=0, affected_windows=0) for name in fn}
    for i in range(201):
        lo, hi = engine.layout.bounds(max(1, i))
        values = {}
        for name in matrix.balance(list(fn), 6)[i % 6]:
            torch.cuda.synchronize()
            begin = time.perf_counter_ns()
            mel = fn[name](data[lo:hi], False).input_features
            if mel.is_cuda:
                device.copy_(mel)
            else:
                host.copy_(mel)
                device.copy_(host)
            torch.cuda.synchronize()
            dt = (time.perf_counter_ns() - begin) / 1e6
            if not i:
                continue
            timings[name].append(dt)
            values[name] = (mel.float().cpu().clone(), device.view(torch.int16).cpu().clone())
        for name, (x, bits) in values.items():
            require(bool(torch.isfinite(x).all()), "nonfinite features")
            diag = changes[name]
            n = int((bits != values["processor"][1]).sum())
            diag["max_abs_f32"] = max(
                diag["max_abs_f32"], (x - values["processor"][0]).abs().max().item()
            )
            diag["bf16_mismatches"] += n
            diag["affected_windows"] += int(n > 0)
    return {
        name: dict(**changes[name], ms=times, mean_ms=mean(times), **quantiles(times))
        for name, times in timings.items()
    }


class Retained(Client):
    """Only one live request at a time. Reconfigure between finished requests.

    A bank per decoder/frontend exceeds the desktop memory budget even for
    serial comparisons. All graph inputs stay bound to the same workspace.
    """

    def __init__(self, engine, arm):
        # This shallow copy shares the read-only model, tokenizer, weights and
        # admission lock, not a Native, a graph, a stream cache or a session.
        owner = copy.copy(engine)
        require(owner._count == 0 and owner.profile == "none", "busy parent or profiled")
        owner.audio, owner.mode, owner.frontend = checked_arm(arm)
        super().__init__(owner, "burst")
        self.feature_sets = {owner.frontend: self.session.backend.frontend}
        self.resets = {}
        self.setup_ms = self.data["session_setup_ms"]

    def add(self, arm):
        import torch
        from vox.live_features import Features

        kind, mode, feat = checked_arm(arm)
        require(not self.data["ticks"] and self.engine.audio == kind, "capture after streaming")
        b = self.session.backend
        if feat not in self.feature_sets:
            self.feature_sets[feat] = None if feat == "processor" else Features(self.engine.proc, feat)
        key = "short-graph" if mode == "graph-compact" else mode
        if mode.startswith("graph") and key not in b.native.graphs:
            started = time.perf_counter_ns()
            b.native.capture(mode)
            torch.cuda.synchronize()
            b.capture_ms += (time.perf_counter_ns() - started) / 1e6

    def run(self, data, arm):
        import torch

        kind, mode, feat = checked_arm(arm)
        require(
            self.engine.audio == kind and (not self.data["ticks"] or self.data["complete"]),
            "cannot rebind an active session",
        )
        torch.cuda.synchronize()
        reset_ms = 0.0
        if self.data["ticks"]:
            start = time.perf_counter_ns()
            self.session.reset()
            self._last = None
            self.data = dict(
                clock="burst",
                events=[],
                ticks=[],
                packets=[],
                delay_ms=480,
                session_setup_ms=self.setup_ms,
            )
            torch.cuda.synchronize()
            reset_ms = (time.perf_counter_ns() - start) / 1e6
        self.engine.mode, self.engine.frontend = mode, feat
        self.session.backend.frontend = self.feature_sets[feat]
        self.resets[arm] = self.resets.get(arm, -1) + 1
        r = self.burst(data)
        torch.cuda.synchronize()
        ticks = r["ticks"]
        native = self.session.backend.native
        check_counts(arm, r["audio"], len(r["ids"]) - 1)
        require(
            native.position == int(native.ctrl[1].item()) == 39 + len(r["ids"]) - 1,
            "stale decoder position",
        )
        return dict(
            arm=arm,
            ids=r["ids"],
            sha256=r["pcm_f32le_sha256"],
            stop=r["stop_reason"],
            complete=r["complete"],
            final_text=r["final_text"],
            audio=r["audio"],
            service_ms=[
                (t["delivered_ns"] - t["begin_ns"]) / 1e6
                for t in ticks
                if t["index"] and not t["draining"]
            ],
            prefill_ms=(ticks[0]["delivered_ns"] - ticks[0]["begin_ns"]) / 1e6,
            drain_ms=(r["final_ns"] - r["eof_ns"]) / 1e6,
            all_audio_ms=(r["final_ns"] - r["origin_ns"]) / 1e6,
            reset_ms=reset_ms,
            resets=self.resets[arm],
            device_used_bytes=memory(),
            end_cursor=native.position,
        )


def run(opts):
    import torch
    from bench.compare import telemetry
    from vox.online import LiveTranscriber

    arms = list(opts.arms)
    require(len(arms) == len(set(map(checked_arm, arms))), "duplicate arms")
    order = matrix.balance(arms, opts.blocks)
    meta = matrix.gate(opts.proof, opts.audio_proof)
    cells = matrix.summary(opts.cells)
    require(
        cells == load(opts.cells / "summary.json")
        and cells["plan"] == "cells"
        and cells["status"] == "MEASURED"
        and not (opts.cells / "failed.json").exists()
        and all(cells[k] == v for k, v in meta.items()),
        "need completed four cells on this build",
    )
    for kind in ("exact", "fused"):
        if not any(a.startswith(kind + "/") for a in arms):
            continue
        folder = getattr(opts, kind + "_proof")
        require(folder and matrix.gate(opts.proof, folder) == meta, "missing variant proof")
        receipt = load(folder / "audio-graph.json")
        require(
            receipt["variant"] == kind and receipt["encoder"]["replays"] == 352, "wrong audio variant"
        )
    opts.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter_ns()
    engine = LiveTranscriber()
    init = (time.perf_counter_ns() - start) / 1e6
    data = tape(matrix.STUDY["burst_ticks"], engine.layout)
    with torch.inference_mode(), contextlib.ExitStack() as stack:
        features = frontend_check(engine, data)
        save(opts.out / "features.json", features)
        print(
            "isolated STFT + H2D",
            [(k, v["mean_ms"], v["bf16_mismatches"]) for k, v in features.items()],
            flush=True,
        )
        for name in arms:
            require(
                not features[checked_arm(name)[2]]["bf16_mismatches"],
                "frontend changed encoder input bits",
            )
        clients, banks = {}, {}
        setup = {}
        for name in arms:
            before = memory()
            started = time.perf_counter_ns()
            kind = checked_arm(name)[0]
            if kind not in banks:
                banks[kind] = Retained(engine, name)
                stack.callback(banks[kind].close)
            c = clients[name] = banks[kind]
            c.add(name)
            torch.cuda.synchronize()
            setup[name] = dict(
                audio_bank=kind,
                ms=(time.perf_counter_ns() - started) / 1e6,
                cumulative_decoder_capture_ms=c.session.backend.capture_ms,
                used_bytes=memory(),
                additional_bytes=memory() - before,
            )
            print("ready", name, setup[name], flush=True)
        keys = ("ids", "stop", "sha256", "final_text")
        m = dict(
            **meta,
            plan="resident",
            arms=arms,
            blocks=opts.blocks,
            order=order,
            init_ms=init,
            scope="development burst. Warm session.reset between requests. No pacing or acoustic estimate.",
            driver=digest(Path(__file__)),
            protocol=digest(matrix.SPEC),
            setup=setup,
            cells_sha256=digest(opts.cells / "summary.json"),
            feature_sha256=digest(opts.out / "features.json"),
            date=time.strftime("%Y-%m-%d", time.gmtime()),
            **{k: cells[k] for k in keys}
        )
        save(opts.out / "plan.json", m)

        def checked(name):
            r = clients[name].run(data, name)
            if not all(m[k] == r[k] for k in keys) or len(r["service_ms"]) != 200:
                save(opts.out / "failed.json", r)
                raise ValueError("stock mismatch or incomplete tape: " + name)
            return r

        for a in arms:
            checked(a)
        with (opts.out / "bursts.jsonl").open("x") as out:
            for b, row in enumerate(order):
                stamp = telemetry()
                for j, a in enumerate(row):
                    r = dict(block=b, order=j, telemetry=stamp, **checked(a))
                    print(json.dumps(r, allow_nan=False), file=out, flush=True)
                    print(b, j, a, round(mean(r["service_ms"]), 4), flush=True)
        save(opts.out / "summary.json", verify(opts.out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("proof", "audio-proof", "cells", "exact-proof", "fused-proof"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=BASE)
    p.add_argument("--blocks", type=int, choices=(1, 12), default=12)
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    if not opts.check:
        run(opts)
    result = verify(opts.out)
    require(
        result == load(opts.out / "summary.json")
        and result["feature_sha256"] == digest(opts.out / "features.json"),
        "changed resident result",
    )
    print(result["status"], {k: v["median_block_mean_ms"] for k, v in result["timings"].items()})


if __name__ == "__main__":
    main()
