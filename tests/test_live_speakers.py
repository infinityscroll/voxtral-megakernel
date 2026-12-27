"""Synthetic ledgers and a fake client. Never open an evaluation recording or load a model."""

from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave
import weakref

from bench import live_speakers as s


def fake_log(delay=480, n=11001, origin=10**11, encoder="eager"):
    """Synthetic paced schedule, one early word and a post-tick audio-cap final."""
    layout = s.Layout(delay)
    packets = []
    for offset in range(0, n, s.PACKET):
        end = min(offset + s.PACKET, n)
        due = origin + s.NS_PER_SAMPLE * end
        packets.append(dict(end_sample=end, due_ns=due, ready_ns=due + 100, dequeued_ns=due + 200))
    eof = packets[-1]["dequeued_ns"] + 1_000_000
    ticks = []
    for i in range(layout.decisions(n)):
        end = layout.bounds(i)[1]
        tick = dict(
            index=i,
            position=layout.prefix + i - 1,
            required=end,
            samples=min(end, n),
            token=101 if i == 0 else 33 if i == 1 else 32,
            draining=end > n,
        )
        if end > n:
            begin = max(eof, ticks[-1]["delivered_ns"]) + 100
        else:
            p = packets[(end - 1) // s.PACKET]
            tick.update(
                due_ns=origin + end * s.NS_PER_SAMPLE,
                packet_due_ns=p["due_ns"],
                ready_ns=p["ready_ns"],
                dequeued_ns=p["dequeued_ns"],
            )
            begin = p["dequeued_ns"] + 100
        tick.update(begin_ns=begin, id_ns=begin + 100_000, delivered_ns=begin + 101_000)
        ticks.append(tick)
    events = []
    for kind, text, t in (
        ("partial", " test", ticks[0]),
        ("commit", " test", ticks[1]),
        ("final", "test", ticks[-1]),
    ):
        events.append(
            dict(
                kind=kind,
                text=text,
                index=t["index"],
                id_ns=t["id_ns"],
                received_ns=t["id_ns"] + (2000 if kind == "final" else 200),
                audio_samples=t["samples"],
                draining=t["draining"],
            )
        )
    audio = dict(kind=encoder)
    if encoder == "graph":
        count = len(ticks) - 1
        fill = min(count, s.fill_ticks(delay))
        audio.update(
            captures=1,
            setup_replays=1,
            setup_device_cursor_check=True,
            failed=False,
            staged_continuations=count,
            eager_fill_ticks=fill,
            replays=count - fill,
            capture_ms=1,
            prefix_positions=4 * layout.prefix,
            blocking_h2d_continuations=count,
            cuda_cast_continuations=0,
            encoder_positions=4 * (layout.prefix + count),
        )
    r = dict(
        clock="paced",
        delay_ms=delay,
        samples=n,
        origin_ns=origin,
        ticks=ticks,
        packets=packets,
        events=events,
        ids=[t["token"] for t in ticks],
        eof_ns=eof,
        final_ns=events[-1]["received_ns"] + 100,
        complete=True,
        unconsumed=0,
        stop_reason="audio-cap",
        final_text="test",
        status="COMPLETE",
        pcm_f32le_sha256="c" * 64,
        decoder_capture_ms=0,
        audio=audio,
        encoder=encoder,
        frontend="processor",
    )
    r["summary"] = s.live_replay.metrics(r)
    return r


class Checks(unittest.TestCase):
    def test_soak_visits_order_drift_and_wrap(self):
        from bench.live_soak import order, closeout

        selected = "exact/full/cached"
        visit = order(dict(arms=[s.STOCK, selected], selection=dict(selected=selected), seed=96))
        self.assertEqual(visit, visit[::-1])
        self.assertNotEqual(*visit[:2])
        r = fake_log(n=900 * 16000)
        r.update(
            memory=[
                dict(tick=i, allocated=1000 + i, reserved=20000) for i in range(0, len(r["ticks"]), 750)
            ],
            peak_allocated=14000,
            peak_reserved=20000,
            start_ns=1,
            session_ready_ns=2,
            end_ns=r["final_ns"] + 1,
            telemetry=None,
        )
        clip = {k: r[k] for k in ("samples", "pcm_f32le_sha256")}
        ref = [dict(word="test", end_sample=8000)]
        report = closeout(r, clip, ref, short=False)
        self.assertGreater(report["last_position"], 8192)
        self.assertEqual(report["allocated_drift_bytes"], 11250)
        r["memory"].pop(2)
        with self.assertRaisesRegex(ValueError, "drift"):
            closeout(r, clip, ref, short=False)

    def test_replay_bank_must_include_every_short_width(self):
        for delay in (480, 400, 320, 240):
            r = fake_log(n=250001, delay=delay, encoder="graph")
            a = r["audio"]
            r["encoder"] = a["kind"] = "exact"
            n = s.fill_ticks(delay)
            a.update(
                captures=n + 1,
                setup_replays=n + 1,
                eager_fill_ticks=0,
                replays=len(r["ticks"]) - 1,
                fill_replays=n,
            )
            s.timeline(r)
            a["fill_replays"] -= 1
            with self.assertRaisesRegex(ValueError, "replay"):
                s.timeline(r)

    def test_williams_orders_cover_every_speaker_and_predecessor(self):
        rows = [dict(id=f"clip{i}", speaker=str(i)) for i in range(27)]
        for n in (2, 3, 4):
            names = list("abcd"[:n])
            jobs = s.schedule(rows, names, 4)
            self.assertEqual(jobs, s.schedule(rows, names, 4))
            self.assertEqual(len(jobs), 27 * n * 4)
            self.assertEqual(len({(j["clip_id"], j["arm"], j["rep"]) for j in jobs}), len(jobs))
            edges = Counter((j["previous"], j["arm"]) for j in jobs)
            self.assertEqual((len(edges), set(edges.values())), (n * n, {108 // n}))
            if n in (2, 4):
                for row in rows:
                    starts = [j["arm"] for j in jobs if j["order"] == 0 and j["clip_id"] == row["id"]]
                    self.assertEqual(Counter(starts), {name: 4 // n for name in names})

    def test_no_posthoc_roster_filter(self):
        rows = [
            dict(id=f"synthetic{i}", speaker=str(i), group="accented", samples=242505) for i in range(27)
        ]
        rows[-1]["samples"] += 6_547_660 - sum(row["samples"] for row in rows)
        with patch.object(s.live_corpus, "corpus", return_value=rows) as reader:
            _, items = s.inputs(Path("absent"), s.FULL, None)
            self.assertEqual(len(items), 27)
            reader.assert_called_once_with(Path("absent"), group="accented")
            rows[-1]["speaker"] = rows[0]["speaker"]
            with self.assertRaisesRegex(ValueError, "roster"):
                s.inputs(Path("absent"), s.QUICK, None)

    def test_dev_slice_only_shifts_supplied_ends(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "staging"
            work.mkdir()
            row = dict(id="ami-IN1001-A", file="synthetic.wav", reference="synthetic.json")
            with wave.open(str(root / row["file"]), "wb") as f:
                f.setparams((1, 2, 16000, 100, "NONE", "not compressed"))
                f.writeframes(bytes(200))
            s.write(root / row["reference"], [dict(word="word", end_sample=i) for i in range(1, 101)])
            with patch.object(s.live_corpus, "corpus", return_value=[row]) as reader, patch.multiple(
                s, DEV_START=11, DEV_STOP=56, DEV_PCM=hashlib.sha256(bytes(45 * 4)).hexdigest()
            ):
                base, clips = s.inputs(root, s.SMOKE, work)
            reader.assert_called_once_with(root, group="development")
            self.assertEqual((base, len(clips), clips[0]["samples"]), (work, 1, 45))
            self.assertEqual([w["end_sample"] for w in s.reference(base, clips[0])], list(range(1, 46)))

    def test_independent_sender_and_cap_receipts(self):
        for delay in (480, 400, 320, 240):
            r = fake_log(delay, n=215041, encoder="graph")
            sc = s.rescore(r, [dict(word="test", end_sample=8000)])
            self.assertEqual((sc["matches"], sc["early_receipts"]), (1, 0))
            self.assertGreater(r["audio"]["replays"], 0)
            self.assertEqual(sc["pairs"][0]["received_ns"], r["events"][1]["received_ns"])
            r["audio"]["replays"] -= 1
            with self.assertRaisesRegex(ValueError, "replay"):
                s.timeline(r)

    def test_reject_malformed_or_incomplete_raw_ledgers(self):
        original = fake_log()
        for break_it in (
            lambda r: r["packets"].pop(),
            lambda r: r["packets"][0].update(ready_ns=r["origin_ns"]),
            lambda r: r["ticks"][1].update(ready_ns=3),
            lambda r: r["ticks"][1].update(position=0),
            lambda r: r["ticks"][1].update(required=1),
            lambda r: r["ticks"][-1].update(draining=False),
            lambda r: r["ticks"][1].update(phases={}),
            lambda r: r["events"][1].update(received_ns=r["final_ns"]),
            lambda r: r["events"][0].update(id_ns=0),
            lambda r: r["ids"].__setitem__(0, 2),
            lambda r: r.update(unconsumed=1),
            lambda r: r.update(complete=False),
            lambda r: r.update(stop_reason="cancelled"),
            lambda r: r["summary"].update(late_ticks=100),
        ):
            r = deepcopy(original)
            break_it(r)
            with self.assertRaises(ValueError):
                s.timeline(r)

    def test_decision_boundaries(self):
        stock = dict(reference_coverage=0.80, word_errors=4, deletions=2)
        timing = dict(late_fraction=0.0009, late_ticks=0)
        self.assertTrue(s.speaker_gate(stock, stock, timing))
        self.assertFalse(s.speaker_gate(stock, stock, dict(timing, late_fraction=0.001)))
        for change in (dict(reference_coverage=0.79), dict(word_errors=5), dict(deletions=3)):
            self.assertFalse(s.speaker_gate({**stock, **change}, stock, timing))
        effect = dict(
            p95_saving_ms=10, paired_95=dict(wer_delta=[0, 0.005]), baseline=stock, candidate=stock
        )
        self.assertTrue(s.delay_gate(effect, True, timing))
        self.assertFalse(s.delay_gate(effect, False, timing))
        self.assertFalse(s.delay_gate(effect, True, dict(timing, late_ticks=1)))
        for change in (
            dict(p95_saving_ms=9.99),
            dict(paired_95=dict(wer_delta=[0, 0.006])),
            dict(candidate=dict(stock, deletions=3)),
        ):
            self.assertFalse(s.delay_gate({**effect, **change}, True, timing))


class Lock(unittest.TestCase):
    def test_reconstruct_calibration_and_require_matching_identity(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            # Historical *plan fields* exercise the vector validator, not a new result.
            plan = s.load(s.ROOT / "results/retest/environment.json")["capacity"]
            meta = dict(
                device=plan["device"],
                revision="a" * 40,
                binary_sha256="b" * 64,
                model_revision=s.REV,
                factor=3,
            )
            doc = dict(
                **meta,
                role="development",
                check="build-only",
                plan=plan,
                visible_gpus=1,
                driver=plan["device"] + ", 620.70.10",
                math=dict(tf32=False, reduced_precision=False),
                lock_sha256=s.digest(s.doctor.LOCK),
                compute_capability=[12, 0],
                torch="synthetic",
                cuda="synthetic",
                model_source_sha256="c" * 64,
            )
            s.write(root / "doctor.json", doc)
            for name in ("environment", "control-inventory", "correctness", "cupti"):
                s.write(root / (name + ".json"), dict(synthetic=True))
            names = ["eager/full", "eager/graph-layer"]
            order = s.live_matrix.balance(names, 12)
            debug = dict(sha256="d" * 64, ids=[32] * 201 + [2], final_text="synthetic", stop="eos")
            s.write(
                root / "plan.json",
                dict(
                    **meta,
                    **debug,
                    plan="screen",
                    arms=names,
                    blocks=12,
                    order=order,
                    driver=s.digest(s.live_matrix.__file__),
                    protocol=s.digest(s.live_matrix.SPEC),
                ),
            )
            with (root / "bursts.jsonl").open("x") as f:
                for i, arms in enumerate(order):
                    for j, name in enumerate(arms):
                        ms = 10 if name == names[0] else 8
                        row = dict(
                            **debug, arm=name, order=j, block=i, complete=True, service_ms=[ms] * 200
                        )
                        f.write(json.dumps(row) + "\n")
            s.write(root / "summary.json", s.live_matrix.summary(root))
            out = root / "lock.json"
            args = ["lock", "--doctor", str(root / "doctor.json"), "--calibration", tmp, "--proof", tmp]
            with patch.object(
                s, "qualification", return_value=(meta, dict(capacity=plan))
            ), patch.object(s.live_corpus, "corpus", side_effect=AssertionError("opened a recording")):
                s.main(args + ["--out", str(out)])
                self.assertEqual(s.load(out)["arms"], [s.STOCK, names[1]])
                with self.assertRaises(FileExistsError):
                    s.main(args + ["--out", str(out)])
                with self.assertRaisesRegex(ValueError, "uncalibrated"):
                    s.main(args + ["--also", "graph/full", "--out", str(root / "bad")])
                doc["binary_sha256"] = "d" * 64
                (root / "doctor.json").write_text(json.dumps(doc))
                with self.assertRaisesRegex(ValueError, "differ"):
                    s.main(args + ["--out", str(root / "bad")])

    def test_subthreshold_or_uncertain_never_replaces_simple(self):
        def select(values):
            times = {"eager/full": [10] * 12, "graph/full": values}
            table = {
                name: dict(block_mean_ms=ms, median_block_mean_ms=sorted(ms)[5])
                for name, ms in times.items()
            }
            return s.selection(dict(plan="screen", arms=list(times), timings=table))["selected"]

        self.assertEqual(select([9.95] * 12), "eager/full")
        self.assertEqual(select([8] * 7 + [12] * 5), "eager/full")
        self.assertEqual(select([9] * 12), "graph/full")
        with self.assertRaisesRegex(ValueError, "unqualified"):
            s.arm("graph/graph-pair")


class Runner(unittest.TestCase):
    """Exercise real orchestration and offline verification with no model, packet sender or CUDA."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "study"
        self.lock = dict(
            arms=[s.STOCK, "eager/full"],
            delays=[480, 400, 320, 240],
            passes=4,
            protocol="synthetic",
            debug=dict(sha256="synthetic", ids=[32], stop="audio-cap", final_text=""),
            identity=dict(
                device="synthetic",
                role="development",
                revision="a",
                binary_sha256="b",
                model_revision="c",
                factor=3,
                plan={"synthetic": True},
            ),
        )
        s.write(self.root / "lock.json", self.lock)
        s.write(self.root / "ref.json", [dict(word="test", end_sample=8000)])
        rows = [
            dict(
                id=f"fake{i}",
                speaker=f"speaker{i}",
                group="accented",
                samples=11001,
                reference="ref.json",
                file="never-opened.wav",
                wav_sha256="synthetic",
                pcm_f32le_sha256="c" * 64,
                reference_sha256=s.digest(self.root / "ref.json"),
            )
            for i in range(2)
        ]
        self.args = [
            "--lock",
            str(self.root / "lock.json"),
            "--out",
            str(self.out),
            "--doctor",
            "unused",
            "--calibration",
            "unused",
            "--corpus",
            "unused",
        ]
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(s, "freeze", return_value=self.lock))
        self.enterContext(patch.object(s, "inputs", return_value=(self.root, rows)))
        self.gate = self.enterContext(patch.object(s, "gpu_gate"))
        self.enterContext(patch.dict(s.STUDY, draws=100))
        self.enterContext(patch.object(s.live_replay, "tape", return_value=None))
        self.now = 10**12
        self.delays = []
        self.leases = []
        self.timeout = False
        case = self

        def clock():
            case.now += 100_000
            return case.now

        class Engine:
            def __init__(self, *, delay_ms, profile, **kwargs):
                case.assertTrue(all(ref() is None for ref in case.leases))
                case.leases.append(weakref.ref(self))
                case.delays.append(delay_ms)
                self.layout, self.profile, self._count = s.Layout(delay_ms), profile, 0

        class Client:
            def __init__(self, engine, clock):
                self.engine = engine
                engine._count += 1
                self.clock = clock
                self.data = {}

            def burst(self, tape):
                case.assertEqual(self.clock, "burst")
                return dict(
                    complete=True,
                    summary=dict(ticks=200),
                    pcm_f32le_sha256="synthetic",
                    ids=[32],
                    stop_reason="audio-cap",
                    final_text="",
                )

            def paced(self, wav, packet_size):
                case.assertEqual((self.clock, packet_size), ("paced", 320))
                if case.timeout:
                    raise TimeoutError("synthetic timeout")
                layout = self.engine.layout
                self.data = fake_log(layout.delay_ms, origin=clock(), encoder=self.engine.audio)
                self.data["frontend"] = self.engine.frontend
                case.now = self.data["final_ns"]
                pos = layout.prefix + len(self.data["ids"]) - 1
                native = SimpleNamespace(
                    ctrl=[None, SimpleNamespace(item=lambda: pos)], position=pos, graphs={}
                )
                if self.engine.mode.startswith("graph"):
                    native.graphs[self.engine.mode] = object()
                    self.data["decoder_capture_ms"] = 1
                server = SimpleNamespace(native=None, plan=None)
                if self.engine.mode != "stock":
                    server.native, server.plan = native, case.lock["identity"]["plan"]
                self.session = SimpleNamespace(backend=server)

            def close(self):
                self.engine._count -= 1

        self.enterContext(
            patch.object(
                s,
                "time",
                SimpleNamespace(monotonic_ns=clock, gmtime=s.time.gmtime, strftime=s.time.strftime),
            )
        )
        gpu = SimpleNamespace(
            synchronize=lambda: None,
            reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: 1,
            max_memory_reserved=lambda: 2,
            empty_cache=lambda: None,
            memory_allocated=lambda: 0,
        )
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "torch": SimpleNamespace(cuda=gpu),
                    "vox.online": SimpleNamespace(LiveTranscriber=Engine),
                    "bench.compare": SimpleNamespace(telemetry=lambda: None),
                },
            )
        )
        self.enterContext(patch.object(s.live_replay, "Client", Client))

    def test_full_repeat_sweep_then_cpu_recheck_and_tamper(self):
        s.main(["run", *self.args, "--sweep"])
        self.assertEqual(self.delays, [480, 400, 320, 240])
        summary = s.load(self.out / "summary.json")
        self.assertEqual(summary["mode"], s.FULL)
        for d, result in summary["by_delay"].items():
            self.assertEqual(len(result["records_sha256"]), 16)
            self.assertEqual(result["vs_stock"]["eager/full"]["repeats"], 4)
            self.assertEqual(result["arms"][s.STOCK]["sessions"], 8)
            if d != "480":
                self.assertTrue(result["vs_480"]["eager/full"]["delay_gate"])
        s.main(["check", *self.args])
        self.gate.assert_called_once()
        self.assertEqual(len(self.delays), 4)
        with self.assertRaises(FileExistsError):
            s.main(["run", *self.args])
        path = self.out / "480/0000.json.gz"
        row = json.loads(gzip.decompress(path.read_bytes()))
        row["score"]["wer"] = 0.99
        path.write_bytes(gzip.compress(json.dumps(row).encode()))
        with self.assertRaisesRegex(ValueError, "changed word score"):
            s.main(["check", *self.args])

    def test_27_synthetic_speakers_complete_graph_and_stock(self):
        # Extremely short synthetic traces never reach full-window audio replay.
        _, rows = s.inputs.return_value
        rows[:] = [dict(rows[0], id=f"stub{i}", speaker=f"speaker{i}") for i in range(27)]
        name = "graph/graph-layer/cached"
        self.lock["arms"][1] = name
        (self.root / "lock.json").write_text(json.dumps(self.lock))
        s.main(["run", *self.args])
        s.main(["check", *self.args])
        r = s.load(self.out / "480/report.json")
        self.assertEqual(len(r["records_sha256"]), 216)
        self.assertEqual(r["vs_stock"][name]["units"], 27)
        self.assertEqual(r["arms"][name]["decoder_capture_ms"]["n"], 108)
        self.assertEqual(r["arms"][name]["fill_service_ms"]["n"], r["arms"][name]["service_ms"]["n"])
        self.assertNotIn("replay_service_ms", r["arms"][name])

    def test_changed_lock_never_starts_worker(self):
        (self.root / "lock.json").write_text(json.dumps(dict(self.lock, passes=1)))
        with self.assertRaisesRegex(ValueError, "changed lock"):
            s.main(["run", *self.args])
        self.assertFalse(self.out.exists())
        self.gate.assert_not_called()
        s.inputs.assert_not_called()

    def test_quick_is_never_a_qualification(self):
        s.main(["run", *self.args, "--quick"])
        result = s.load(self.out / "summary.json")
        self.assertEqual(result["mode"], s.QUICK)
        self.assertEqual(self.delays, [480])
        self.assertIsNone(result["by_delay"]["480"]["arms"][s.STOCK]["speaker_gate"])

    def test_timeout_is_archived_and_does_not_continue(self):
        self.timeout = True
        with self.assertRaisesRegex(TimeoutError, "synthetic"):
            s.main(["smoke", *self.args, "--sweep"])
        self.assertEqual(self.delays, [480])
        raw = json.loads(gzip.decompress((self.out / "480/0000.json.gz").read_bytes()))
        self.assertEqual(raw["status"], "INCOMPLETE")
        self.assertIn("TimeoutError", raw["failure"])
        with self.assertRaisesRegex(ValueError, "failed attempt"):
            s.main(["check", *self.args])


if __name__ == "__main__":
    unittest.main()
