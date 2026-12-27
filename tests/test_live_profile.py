"""Synthetic Nsight rows only. No CUDA, models, recordings, network or Nsight install."""

from contextlib import closing, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from bench import live_profile as lp
from bench.live_profile import COPY, DRIVER, KERNEL, RUNTIME, SET, SYNC

PID = (1 << 48) | (23 << 24)
TID = PID | 91
FOREIGN = PID + (1 << 24)


def fixture(db, *, n=2, replay=False, audio_graph=False):
    db.executescript(
        f"""
        CREATE TABLE META_DATA_EXPORT(name,value);
        INSERT INTO META_DATA_EXPORT VALUES ('EXPORT_SCHEMA_VERSION','3.24.8'),
            ('EXPORT_PRODUCT_VERSION','2025.6.3.541'), ('EXPORT_PARAM_TABLES_TO_EXPORT',''),
            ('EXPORT_PARAM_TIMES_TO_EXPORT','');
        CREATE TABLE META_DATA_CAPTURE(name,value);
        INSERT INTO META_DATA_CAPTURE VALUES ('CUDA_GRAPH_TRACE_OPTIONS:MODE','Node'),
            ('CUDA_SKIP_SOME_API_CALLS','true'),('PROCESS_0:ARGUMENT_9','private-path');
        CREATE TABLE StringIds(id INTEGER PRIMARY KEY,value);
        INSERT INTO StringIds VALUES (1,'cudaLaunchKernel_v7000'),(2,'cudaMemcpyAsync_v3020'),
            (3,'cudaLaunchCooperativeKernel_ptsz_v9000'),(4,'cudaGraphLaunch_v10000'),
            (5,'cudaStreamSynchronize_v3020'),(6,'cudaMemsetAsync'),(7,'cudaMalloc'),
            (8,'cuLaunchCooperativeKernel'),(9,'cuProfilerStart'),(10,'vox_step'),
            (11,'audio_kernel'),(12,'vox.live.1.delivery'),(13,'cudaDeviceSynchronize');
        CREATE TABLE NVTX_EVENTS(start,end,globalTid,endGlobalTid,eventType,text,textId);
        INSERT INTO NVTX_EVENTS VALUES(-100,NULL,{TID},NULL,75,'CCCL',NULL);
        CREATE TABLE {RUNTIME}(start,end,globalTid,correlationId,nameId,returnValue,eventClass);
        CREATE TABLE {KERNEL}(start,end,globalPid,correlationId,deviceId,contextId,streamId,
                              graphNodeId,graphId,shortName,launchType);
        CREATE TABLE {COPY}(start,end,globalPid,correlationId,deviceId,contextId,streamId,
                            graphNodeId,bytes,copyKind);
        CREATE TABLE {SET}(start,end,globalPid,correlationId,deviceId,contextId,streamId,
                            graphNodeId,bytes);
        CREATE TABLE {SYNC}(start,end,globalPid,correlationId);
        CREATE TABLE DIAGNOSTIC_EVENT(globalPid,severity,text);
        INSERT INTO DIAGNOSTIC_EVENT VALUES({PID},2,'Not all CUDA events might have been collected.');
        INSERT INTO {RUNTIME} VALUES (1,3,{TID},7,9,0,1);
    """
    )
    for table in ("ENUM_CUDA_KERNEL_LAUNCH_TYPE", "ENUM_CUDA_MEMCPY_OPER", "ENUM_NSYS_EVENT_TYPE"):
        db.execute(f"CREATE TABLE {table}(id,name)")
        db.executemany(f"INSERT INTO {table} VALUES (?,?)", lp.ENUMS[table].items())
    db.execute("INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (1,'CUDA_MEMCPY_KIND_HTOD')")
    for i in range(n + 1):
        base = 1000 * i
        for j, name in enumerate(lp.PHASES if i else lp.PREFILL):
            label = f"vox.live.{i}.{name}"
            text, key = (None, 12) if label == "vox.live.1.delivery" else (label, None)
            lo = base + 10 + 100 * j
            db.execute(
                "INSERT INTO NVTX_EVENTS VALUES (?,?,?,NULL,59,?,?)", (lo, lo + 70, TID, text, key)
            )

        def api(t, end, cid, name):
            db.execute(
                f"INSERT INTO {RUNTIME} VALUES(?,?,?,?,?,0,0)",
                (base + t, base + end, TID, base + cid, name),
            )

        def kernel(t, end, cid, name, launch, graph=None, node=None):
            stream = 141 if graph else 7
            key = None if graph is None else (graph << 32) + node
            db.execute(
                f"INSERT INTO {KERNEL} VALUES(?,?,?,?,0,1,?,?,?,?,?)",
                (base + t, base + end, PID, base + cid, stream, key, graph, name, launch),
            )

        def copy(t, end, cid, size, kind, stream=7, node=None):
            db.execute(
                f"INSERT INTO {COPY} VALUES(?,?,?,?,0,1,?,?,?,?)",
                (base + t, base + end, PID, base + cid, stream, node, size, kind),
            )

        if not i:
            api(120, 130, 11, 1)
            kernel(135, 190, 11, 11, 1)
            api(220, 230, 12, 1)
            kernel(235, 300, 12, 11, 1)
            continue
        captured = audio_graph and (i >= 150 or audio_graph == "bank")
        api(120, 130, 11, 4 if captured else 1)
        api(130, 133, 12, 7)
        api(135, 141, 13, 2)
        copy(188, 205, 13, 2048, 1, stream=9)
        if captured:
            gid = i + 20 if i < 150 else 5
            kernel(180, 240, 11, 11, 1, graph=gid, node=0)
            copy(204, 208, 11, 12, 8, stream=10, node=(gid << 32) + 1)
        else:
            kernel(180, 240, 11, 11, 1)
            api(141, 146, 14, 6)
            db.execute(
                f"INSERT INTO {SET} VALUES(?,?,?,?,0,1,10,NULL,8)",
                (base + 204, base + 208, PID, base + 14),
            )
        api(220, 230, 15, 2)
        copy(240, 245, 15, 6144, 8)
        api(321, 330, 16, 4 if replay else 3)
        if replay:
            for j in range(26):
                kernel(340 + j * 4, 344 + j * 4, 16, 10, 1, graph=3, node=j)
        else:
            kernel(340, 460, 16, 10, 2)
        api(420, 425, 17, 2)
        copy(465, 470, 17, 4, 2)
        api(430, 475, 18, 5)
        db.execute(f"INSERT INTO {SYNC} VALUES (?,?,?,?)", (base + 431, base + 474, PID, base + 18))
    db.execute(f"INSERT INTO {RUNTIME} VALUES (?,?,?,99,13,0,0)", (base + 600, base + 610, TID))
    db.execute(f"INSERT INTO {SYNC} VALUES (?,?,?,100)", (base + 615, base + 625, PID))
    db.commit()


def run(sql="", *, fixture_args=None, **kwargs):
    with closing(sqlite3.connect(":memory:")) as db:
        fixture(db, **(fixture_args or {}))
        db.executescript(sql)
        kwargs.setdefault("drain_ticks", 0)
        return lp.analyze(db, **kwargs)


def client_log():
    from vox.live import Layout

    layout = Layout()
    ids = [32, 33, 2]
    ticks = [
        dict(
            index=i,
            token=token,
            position=layout.prefix + i - 1,
            required=layout.bounds(i)[1],
            draining=i == 2,
        )
        for i, token in enumerate(ids)
    ]
    return dict(
        status="COMPLETE",
        complete=True,
        profile="trace",
        clock="burst",
        frontend="processor",
        warmup=True,
        encoder="eager",
        mode="full",
        delay_ms=480,
        samples=layout.bounds(1)[1],
        ids=ids,
        ticks=ticks,
        model_revision=lp.REV,
        binary_sha256="a" * 64,
        pcm_f32le_sha256="b" * 64,
        protocol="c" * 64,
        final_text="private-text",
    )


class ProfileTests(unittest.TestCase):
    def test_bank_requires_a_unique_graph_per_fill_width(self):
        for kind in ("exact", "fused"):
            settings = dict(n=152, audio_graph="bank")
            ok = run(audio=kind, decoder="full", fixture_args=settings)
            self.assertEqual(ok["status"], "OK")
            self.assertEqual(ok["steady"]["encoder_replay_ticks"], 152)
            duplicate = f"""UPDATE {KERNEL} SET graphId=21,graphNodeId=21<<32 WHERE graphId=22;
                           UPDATE {COPY} SET graphNodeId=(21<<32)+1 WHERE graphNodeId=(22<<32)+1;"""
            changed = run(duplicate, audio=kind, decoder="full", fixture_args=settings)
            self.assertIn("missing_or_changed_audio_graph_nodes", changed["issues"])

    def test_union_touching_nested_and_parallel(self):
        self.assertEqual(
            lp.merged([(8, 13), (3, 7), (7, 8), (1, 5), (4, 6), (16, 20)]), [(1, 13), (16, 20)]
        )
        self.assertEqual(lp.merged([]), [])

    def test_host_gpu_overlap_and_gaps_are_independent(self):
        result = run(decoder="full", audio="eager", ticks=2)
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["unassigned_gpu_records"], 0)
        self.assertEqual(
            result["synchronization_records"], {"correlated": 2, "unlinked_after_last_range": 1}
        )
        steady = result["steady"]
        self.assertEqual((steady["wall_ns"], steady["host_ns"], steady["host_gap_ns"]), (1570, 840, 730))
        self.assertEqual((steady["between_decisions_ns"], steady["within_decision_gap_ns"]), (430, 300))
        self.assertEqual((steady["wall_gpu_covered_ns"], steady["wall_gpu_uncovered_ns"]), (380, 1190))
        self.assertEqual((steady["sync_api_ns"], steady["sync_gpu_overlap_ns"]), (90, 70))
        gpu = steady["gpu"]
        self.assertEqual((gpu["kernels"], gpu["copies"], gpu["memsets"]), (4, 6, 2))
        self.assertEqual((gpu["union_ns"], gpu["sum_ns"], gpu["overlap_excess_ns"]), (380, 422, 42))
        self.assertEqual((gpu["span_ns"], gpu["gap_ns"]), (1290, 910))
        self.assertEqual(gpu["union_by_kind_ns"], {"kernel": 360, "copy": 54, "memset": 8})
        self.assertEqual(gpu["copy_bytes"], {"H2D": 4096, "D2D": 12288, "D2H": 8})
        enc = steady["phases"]["encoder"]
        self.assertEqual((enc["host_ns"], enc["host_non_api_ns"]), (140, 92))
        self.assertEqual(enc["api"]["union_by_kind_ns"]["allocation"], 6)
        self.assertEqual(enc["gpu"]["union_ns"], 120)
        # Both encoder kernels run wholly after the encoder range. The readback
        # sync overlaps the decoder, but neither owns the other's activity.
        self.assertEqual(steady["phases"]["decoder"]["gpu"]["union_ns"], 240)
        self.assertEqual(steady["phases"]["readback"]["gpu"]["union_ns"], 10)
        self.assertEqual(steady["phases"]["decoder"]["gpu"]["cooperative"], 2)
        self.assertEqual(result["outside"]["api"]["counts"], {"sync": 1, "profiler": 1})
        self.assertEqual(result["process_gpu"]["union_ns"], 500)

    def test_cuda_event_marker_is_not_a_kernel(self):
        sql = f"""CREATE TABLE {lp.PREFIX}CUDA_EVENT(globalPid,correlationId,deviceId,contextId,streamId,eventId);
        INSERT INTO StringIds VALUES(15,'cudaEventRecord_v3020');
        INSERT INTO {RUNTIME} VALUES (40,41,{TID},88,15,0,0);
        INSERT INTO {lp.PREFIX}CUDA_EVENT VALUES ({PID},88,0,1,7,20);"""
        result = run(sql)
        self.assertEqual(result["synchronization_records"]["event_markers"], 1)
        self.assertEqual(result["process_gpu"], run()["process_gpu"])
        with self.assertRaisesRegex(ValueError, "event marker"):
            run(sql + f"UPDATE {lp.PREFIX}CUDA_EVENT SET correlationId=11;")

    def test_async_tail_not_clipped_to_host(self):
        r = run(
            f"UPDATE {KERNEL} SET start=4000,end=4700 WHERE correlationId=2016;"
            f"UPDATE {COPY} SET start=4701,end=4706 WHERE correlationId=2017;"
        )
        self.assertEqual(r["steady"]["phases"]["decoder"]["gpu"]["union_ns"], 820)
        self.assertEqual(r["steady"]["wall_gpu_covered_ns"], 255)
        self.assertEqual(r["unassigned_gpu_records"], 0)

    def test_cross_phase_overlap_not_double_charged(self):
        r = run(f"UPDATE {SET} SET start=start+35,end=end+35;")
        self.assertEqual(r["status"], "OK")
        self.assertEqual(r["steady"]["cross_phase_overlap_excess_ns"], 6)
        self.assertEqual(r["steady"]["gpu"]["union_ns"], 380)

    def test_prefill_and_drain_excluded(self):
        r = run(ticks=1, drain_ticks=1)
        self.assertEqual([row["section"] for row in r["decisions"]], ["prefill", "steady", "drain"])
        self.assertEqual(r["prefill"]["gpu"]["kernels"], 2)
        self.assertEqual(r["steady"]["gpu"]["kernels"], 2)
        self.assertEqual(r["drain"]["gpu"]["kernels"], 2)
        self.assertEqual(r["steady"]["wall_ns"], 570)
        for kwargs in ({"ticks": 1}, {"drain_ticks": 2}, {"drain_ticks": -1}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                run(**kwargs)

    def test_encoder_fill_and_decoder_replay_are_distinct(self):
        for audio in ("eager", "graph"):
            for decoder in ("full", "graph-layer"):
                with self.subTest(audio=audio, decoder=decoder):
                    replay = decoder == "graph-layer"
                    result = run(
                        fixture_args=dict(n=152, replay=replay, audio_graph=audio == "graph"),
                        ticks=151,
                        drain_ticks=1,
                        audio=audio,
                        decoder=decoder,
                    )
                    self.assertEqual(result["status"], "OK", result["issues"])
                    steady = result["steady"]
                    self.assertEqual(steady["encoder_replay_ticks"], 2 if audio == "graph" else 0)
                    self.assertEqual(steady["decoder_replay_ticks"], 151 * replay)
                    self.assertEqual(steady["decoder_direct_ticks"], 0 if replay else 151)
                    windows = result["steady_by_encoder_window"]
                    self.assertEqual(windows["filling"]["decisions"], 149)
                    self.assertEqual(windows["full"]["decisions"], 2)
                    self.assertEqual(
                        windows["full"]["encoder_replay_ticks"], 2 if audio == "graph" else 0
                    )
                    gpu = steady["phases"]["decoder"]["gpu"]
                    self.assertEqual(gpu["vox_step"], 151 * (26 if replay else 1))
                    self.assertEqual(gpu["graph_ids"], [3] if replay else [])
                    self.assertEqual(gpu["distinct_graph_nodes"], 26 * replay)
                    if audio == "graph":
                        enc = steady["phases"]["encoder"]["gpu"]
                        self.assertEqual(enc["graph_node_executions"], {"kernel": 2, "copy": 2})
                        self.assertEqual(enc["distinct_graph_nodes"], 2)
                        self.assertEqual(enc["non_graph"]["copy"], 151)

    def test_correlation_is_process_scoped(self):
        r = run(
            f"""
            INSERT INTO {RUNTIME} VALUES(1321,1330,{FOREIGN+1},1016,3,0,0);
            INSERT INTO {KERNEL} VALUES(1340,1460,{FOREIGN},1016,0,2,2,NULL,NULL,10,2);
        """
        )
        self.assertEqual(r["status"], "OK")
        self.assertEqual(r["steady"]["gpu"]["vox_step"], 2)
        self.assertEqual(r["process_gpu"]["kernels"], 6)

    def test_nested_driver_owns_correlation_once(self):
        for table in (DRIVER, RUNTIME):
            sql = f"CREATE TABLE {DRIVER}(start,end,globalTid,correlationId,nameId,returnValue);"
            origin = ",1" if table == RUNTIME else ""
            r = run(
                sql
                + f"INSERT INTO {table} VALUES(1323,1325,{TID},87,8,0{origin});"
                + f"UPDATE {KERNEL} SET correlationId=87 WHERE correlationId=1016;"
            )
            self.assertEqual(r["status"], "OK")
            api = r["steady"]["phases"]["decoder"]["api"]
            self.assertEqual(
                (api["counts"], api["nested_driver_calls"], api["union_ns"]), ({"launch": 2}, 1, 18)
            )

    def test_driver_copy_with_explicit_direction(self):
        result = run(
            f"""
            INSERT INTO StringIds VALUES(14,'cuMemcpyDtoDAsync_v2');
            INSERT INTO {RUNTIME} VALUES(1223,1225,{TID},87,14,0,1);
            UPDATE {COPY} SET correlationId=87 WHERE correlationId=1015;
        """
        )
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["steady"]["phases"]["stage"]["api"]["counts"], {"copy": 2})
        self.assertEqual(result["steady"]["phases"]["stage"]["api"]["nested_driver_calls"], 1)

    def test_unknown_correlation_wrong_thread_failed_or_outside_api_are_not_reassigned(self):
        for change, reason in [
            (
                f"UPDATE {KERNEL} SET correlationId=99+9999 WHERE correlationId=1016",
                "unknown_correlation",
            ),
            (
                f"UPDATE {RUNTIME} SET globalTid=globalTid+1 WHERE correlationId=1016",
                "api_outside_range_or_wrong_thread",
            ),
            (
                f"UPDATE {RUNTIME} SET start=1300,end=1305 WHERE correlationId=1016",
                "api_outside_range_or_wrong_thread",
            ),
            (
                f"UPDATE {RUNTIME} SET end=1390 WHERE correlationId=1016",
                "api_outside_range_or_wrong_thread",
            ),
            (f"UPDATE {RUNTIME} SET returnValue=1 WHERE correlationId=1016", "failed_api"),
            (f"UPDATE {KERNEL} SET correlationId=1018 WHERE correlationId=1016", "wrong_api_kind"),
        ]:
            with self.subTest(sql=change):
                r = run(change)
                self.assertEqual(r["status"], "FLAGGED")
                self.assertEqual(r["unassigned_reasons"], {reason: 1})
                self.assertEqual(r["outside"]["gpu"]["kernels"], 1)
                self.assertEqual(r["steady"]["gpu"]["vox_step"], 1)
                self.assertEqual(r["process_gpu"]["vox_step"], 2)

    def test_decoder_and_replay_negative_controls(self):
        for replay, change in [
            (False, f"UPDATE {KERNEL} SET launchType=1 WHERE correlationId=1016"),
            (False, f"UPDATE {KERNEL} SET shortName=11 WHERE correlationId=1016"),
            (False, f"UPDATE {KERNEL} SET graphId=9 WHERE correlationId=1016"),
            (False, f"UPDATE {KERNEL} SET streamId=8 WHERE correlationId=1016"),
            (False, f"UPDATE {RUNTIME} SET nameId=4 WHERE correlationId=1016"),
            (False, f"INSERT INTO {KERNEL} SELECT * FROM {KERNEL} WHERE correlationId=1016"),
            (False, f"UPDATE {COPY} SET bytes=2048 WHERE correlationId=1015"),
            (False, f"UPDATE {COPY} SET copyKind=8 WHERE correlationId=1017"),
            (True, f"DELETE FROM {KERNEL} WHERE start=1340"),
            (True, f"UPDATE {KERNEL} SET graphNodeId=graphNodeId+1 WHERE start=1340"),
            (
                True,
                f"UPDATE {KERNEL} SET graphId=4,graphNodeId=graphNodeId+(1<<32) WHERE correlationId=2016",
            ),
            (True, f"UPDATE {RUNTIME} SET nameId=3 WHERE correlationId=1016"),
        ]:
            with self.subTest(sql=change):
                self.assertEqual(run(change, fixture_args=dict(replay=replay))["status"], "FLAGGED")
        self.assertEqual(run(decoder="graph-layer")["status"], "FLAGGED")
        self.assertEqual(run(audio="graph")["status"], "FLAGGED")

    def test_bad_ranges_schema_and_ambiguous_submissions_fail_closed(self):
        for sql in (
            "DELETE FROM NVTX_EVENTS WHERE text='vox.live.2.encoder'",
            "UPDATE NVTX_EVENTS SET text='vox.live.3.encoder' WHERE text='vox.live.1.encoder'",
            "UPDATE NVTX_EVENTS SET end=NULL WHERE start=1110",
            "UPDATE NVTX_EVENTS SET end=1220 WHERE start=1110",
            "UPDATE NVTX_EVENTS SET endGlobalTid=globalTid+1 WHERE start=1110",
            "UPDATE NVTX_EVENTS SET globalTid=globalTid+1 WHERE start=1110",
            "UPDATE META_DATA_EXPORT SET value='4.2' WHERE name='EXPORT_SCHEMA_VERSION'",
            "UPDATE META_DATA_CAPTURE SET value='Graph' WHERE name='CUDA_GRAPH_TRACE_OPTIONS:MODE'",
            "CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(x)",
            f"UPDATE {KERNEL} SET end=start WHERE correlationId=1016",
            f"UPDATE {KERNEL} SET deviceId=1 WHERE correlationId=1016",
            f"UPDATE {RUNTIME} SET correlationId=1011 WHERE correlationId=1016",
            f"INSERT INTO {RUNTIME} VALUES(1323,1325,{TID},78,4,0,1)",
        ):
            with self.subTest(sql=sql), self.assertRaises(ValueError):
                run(sql)

    def test_profiler_warning_counts_and_sanitization(self):
        r = run(
            f"INSERT INTO DIAGNOSTIC_EVENT VALUES({PID},1,'Number of CUDA events collected: 55555.');"
        )
        self.assertIn("diagnostic_event_count_mismatch", r["issues"])
        self.assertIn("possible_partial_collection", r["metadata"]["diagnostics"]["warnings"])
        r = run(f"INSERT INTO DIAGNOSTIC_EVENT VALUES({PID},2,'lost 42 events at private-path');")
        self.assertEqual(r["status"], "FLAGGED")
        self.assertNotIn("private-path", json.dumps(r))

    def test_replay_log_splits_drain_and_checks_schedule_and_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "cell.sqlite"
            out = Path(tmp) / "profile.json"
            replay = src.with_suffix(".json")
            with closing(sqlite3.connect(src)) as db:
                fixture(db)
            replay.write_text(json.dumps(client_log()))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(lp.main([str(src), "--out", str(out)]), 0)
            result = json.loads(out.read_text())
            self.assertEqual(result["steady"]["decisions"], 1)
            self.assertEqual(result["drain"]["first"], 2)
            self.assertEqual(result["replay_log"]["first_cached_position"], 39)
            self.assertEqual(result["replay_log"]["last_cached_position"], 40)
            self.assertEqual(result["replay_log"]["clock"], "burst")
            self.assertEqual(result["replay_log"]["frontend"], "processor")
            self.assertEqual(
                result["replay_log"]["ids_sha256"], hashlib.sha256(b"[32,33,2]").hexdigest()
            )
            self.assertEqual(
                result["replay_log"]["sha256"], hashlib.sha256(replay.read_bytes()).hexdigest()
            )
            self.assertNotIn("private-text", out.read_text())
            for opts in (
                {"delay_ms": 400},
                {"ticks": 2},
                {"drain_ticks": 0},
                {"decoder": "graph-layer"},
                {"audio": "graph"},
            ):
                with self.subTest(**opts), self.assertRaisesRegex(ValueError, "disagrees"):
                    lp.profile(src, **opts)
            for key, value in [
                ("index", 2),
                ("position", 38),
                ("token", 500),
                ("required", 1),
                ("draining", True),
            ]:
                log = client_log()
                log["ticks"][1][key] = value
                replay.write_text(json.dumps(log))
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "inconsistent"):
                    lp.profile(src)

    def test_graph_log_checks_encoder_positions_and_host_replay_counts(self):
        from vox.live import Layout

        layout = Layout()
        n = 151
        log = client_log()
        ids = [32] * n + [2]
        log.update(
            encoder="graph",
            mode="graph-layer",
            samples=layout.bounds(n - 1)[1],
            ids=ids,
            ticks=[
                dict(
                    index=i,
                    token=token,
                    position=layout.prefix + i - 1,
                    required=layout.bounds(i)[1],
                    draining=i == n,
                )
                for i, token in enumerate(ids)
            ],
            audio=dict(
                encoder_positions=4 * (layout.prefix + n),
                staged_continuations=n,
                replays=2,
                eager_fill_ticks=149,
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "cell.sqlite"
            replay = Path(tmp) / "client.json"
            with closing(sqlite3.connect(src)) as db:
                fixture(db, n=n, replay=True, audio_graph=True)
            replay.write_text(json.dumps(log))
            result = lp.profile(src, replay=replay)
            self.assertEqual(result["status"], "OK")
            self.assertEqual(result["steady"]["decoder_replay_ticks"], 150)
            self.assertEqual(result["steady"]["encoder_replay_ticks"], 1)
            for key in log["audio"]:
                modified = dict(log, audio={**log["audio"], key: log["audio"][key] - 1})
                replay.write_text(json.dumps(modified))
                with self.subTest(key=key), self.assertRaisesRegex(
                    ValueError, "audio graph host counters"
                ):
                    lp.profile(src, replay=replay)

    def test_undetermined_eof_is_never_classed_as_steady(self):
        r = run(drain_ticks=None)
        self.assertEqual(r["status"], "FLAGGED")
        self.assertIsNone(r["steady"])
        self.assertEqual(r["cached_unclassified"]["decisions"], 2)
        self.assertIn("unknown_drain_boundary", r["issues"])

    def test_audio_replay_only_in_drain_or_losing_nodes_is_flagged(self):
        setup = dict(n=151, audio_graph=True)
        r = run(fixture_args=setup, drain_ticks=2, audio="graph")
        self.assertIn("no_steady_audio_replay_observed", r["issues"])
        self.assertEqual(r["steady"]["encoder_replay_ticks"], 0)
        self.assertEqual(r["drain"]["encoder_replay_ticks"], 2)
        r = run(f"DELETE FROM {COPY} WHERE correlationId=151011", fixture_args=setup, audio="graph")
        self.assertIn("missing_or_changed_audio_graph_nodes", r["issues"])
        r = run(fixture_args=setup, audio="graph", delay_ms=400)
        self.assertIn("unexpected_audio_replay_count", r["issues"])

    def test_outside_api_and_unowned_graph_data_are_reported(self):
        sql = f"INSERT INTO {RUNTIME} VALUES (1600,1620,{TID},505,4,0,0);"
        r = run(sql)
        self.assertIn("unscoped_submission", r["issues"])
        self.assertEqual(r["outside"]["api"]["counts"]["graph"], 1)
        r = run(sql + f"INSERT INTO {KERNEL} VALUES(1640,1650,{PID},505,0,1,8,(4 << 32),4,11,1);")
        self.assertEqual(r["outside"]["gpu"]["graph_ids"], [4])
        self.assertEqual(r["unassigned_gpu_records"], 1)
        self.assertEqual(r["steady"]["gpu"]["kernels"], 4)

    def test_flagged_cli_preserves_diagnostics_and_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "cell.sqlite"
            out = Path(tmp) / "diagnostics.json"
            with closing(sqlite3.connect(src)) as db:
                fixture(db)
                db.execute(f"UPDATE {KERNEL} SET correlationId=NULL WHERE correlationId=1016")
                db.commit()
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(lp.main([str(src), "--out", str(out), "--drain-ticks", "0"]), 1)
            record = json.loads(out.read_text())
            self.assertEqual(record["status"], "FLAGGED")
            self.assertEqual(record["unassigned_reasons"], {"unknown_correlation": 1})
            self.assertNotIn("Instrumented means", stdout.getvalue())

    def test_cli_is_read_only_and_refuses_stale_output(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "trace.sqlite"
            out = Path(d) / "profile.json"
            with closing(sqlite3.connect(src)) as db:
                fixture(db)
            original = src.read_bytes()
            args = [str(src), "--out", str(out), "--drain-ticks", "1"]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(lp.main(args), 0)
            result = json.loads(out.read_text())
            self.assertEqual(result["sqlite_sha256"], hashlib.sha256(original).hexdigest())
            self.assertEqual(result["steady"]["decisions"], 1)
            self.assertNotIn("private-path", out.read_text())
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                lp.main(args)
            self.assertEqual(src.read_bytes(), original)
            self.assertEqual(set(Path(d).iterdir()), {src, out})
            Path(str(src) + "-wal").touch()
            with self.assertRaisesRegex(ValueError, "closed"):
                lp.profile(src)
