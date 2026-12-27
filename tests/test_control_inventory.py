"""Synthetic two-step exports only. No model, CUDA, Nsight or archived runs needed."""

from contextlib import closing, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from uuid import UUID

from bench import control_inventory as ci
from bench.control_inventory import COPY, DRIVER, KERNEL, RUNTIME, SYNC
from vox.contract import REV


PID = (1 << 48) | (42 << 24)
TID = PID | 77
GPU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
BINARY = b"test only: not a shared library"


def log(mode):
    return dict(mode=mode, cached_steps=2, positions=[39, 40], ids=[32, 33, 34], stop="audio-cap",
                audio_rows=42, model_revision=REV, revision="a" * 40, factor=3, device=GPU,
                clip="test", clip_sha256="b" * 64, binary_sha256=hashlib.sha256(BINARY).hexdigest())


def fixture(db, mode):
    session = str(UUID(int=(ci.MODES+("graph-compact",)).index(mode) + 1))
    db.executescript(f"""
        CREATE TABLE META_DATA_EXPORT(name,value);
        INSERT INTO META_DATA_EXPORT VALUES ('EXPORT_SCHEMA_VERSION','3.24.8'),
            ('EXPORT_PRODUCT_VERSION','2025.6.3.541'), ('EXPORT_PARAM_INPUT_FILE','{mode}.nsys-rep'),
            ('EXPORT_PARAM_OUTPUT_FILE','{mode}.sqlite'), ('EXPORT_PARAM_TABLES_TO_EXPORT',''),
            ('EXPORT_PARAM_TIMES_TO_EXPORT','');
        CREATE TABLE META_DATA_CAPTURE(name,value);
        INSERT INTO META_DATA_CAPTURE VALUES ('PROFILING_SESSION_UUID','{session}'),
            ('CUDA_GRAPH_TRACE_OPTIONS:MODE','Node'), ('CUDA_SKIP_SOME_API_CALLS','true');
        CREATE TABLE PROCESSES(globalPid,pid);
        INSERT INTO PROCESSES VALUES ({PID},42);
        CREATE TABLE TARGET_INFO_CUDA_DEVICE(pid,gpuId,cudaId,numMultiprocessors,uuid);
        INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (42,0,0,188,NULL);
        CREATE TABLE TARGET_INFO_GPU(vmId,id,cuDevice,name,computeMajor,computeMinor,smCount,uuid,busLocation,totalMemory);
        INSERT INTO TARGET_INFO_GPU VALUES ({1 << 48},0,0,'{GPU}',12,0,188,'{UUID(int=100)}','0000:85:00.0',102038896640);
        CREATE TABLE TARGET_INFO_CUDA_CONTEXT_INFO(processId,vmId,hwId,deviceId,contextId,isGreenContext,nullStreamId);
        INSERT INTO TARGET_INFO_CUDA_CONTEXT_INFO VALUES (42,1,0,0,3,0,7);
        CREATE TABLE TARGET_INFO_CUDA_STREAM(processId,vmId,hwId,contextId,streamId,flag);
        INSERT INTO TARGET_INFO_CUDA_STREAM VALUES (42,1,0,3,7,3),(42,1,0,3,141,2);
        CREATE TABLE NVTX_EVENTS(start,end,text,textId,eventType,globalTid,endGlobalTid);
        INSERT INTO NVTX_EVENTS VALUES (-1,NULL,'CCCL',NULL,75,{TID},NULL),
            (100,500,'vox.step.39',NULL,59,{TID},NULL), (1100,1500,NULL,14,59,{TID},NULL);
        CREATE TABLE StringIds(id,value);
        INSERT INTO StringIds VALUES (1,'cuProfilerStart'), (2,'cudaMemcpyAsync_v3020'),
            (3,'cudaLaunchCooperativeKernel_v9000'), (4,'cudaGraphLaunch_v10000'),
            (5,'cudaStreamSynchronize'), (6,'cudaDeviceSynchronize'), (7,'cuLaunchCooperativeKernel'),
            (8,'cuGraphLaunch'), (9,'cudaLaunchKernel'), (10,'vox_step'),
            (11,'vx::vox_step(vx::Args, int, int)'), (12,'_ZN2vx8vox_stepENS_4ArgsEii'),
            (13,'node'), (14,'vox.step.40');
        CREATE TABLE {RUNTIME}(start,end,globalTid,correlationId,nameId,returnValue,eventClass);
        CREATE TABLE {KERNEL}(start,end,globalPid,correlationId,deviceId,contextId,greenContextId,streamId,
            shortName,demangledName,mangledName,launchType,graphId,graphNodeId,gridId,gridX,gridY,gridZ,blockX,blockY,blockZ);
        CREATE TABLE {COPY}(start,end,globalPid,correlationId,deviceId,contextId,greenContextId,streamId,
            bytes,copyKind,srcKind,dstKind,copyCount,graphNodeId,migrationCause,
            srcDeviceId,srcContextId,dstDeviceId,dstContextId);
        CREATE TABLE {SYNC}(start,end,globalPid,correlationId,deviceId,contextId,greenContextId,streamId,syncType);
        CREATE TABLE DIAGNOSTIC_EVENT(globalPid,severity,text);
    """)
    args = ["-m", "bench.demo", "--trace", "--mode", mode, "--factor", "3"]
    db.executemany("INSERT INTO META_DATA_CAPTURE VALUES (?,?)",
                   [(f"PROCESS_0:ARGUMENT_{i}", arg) for i, arg in enumerate(args)])
    for table, values in ci.ENUMS.items():
        db.execute(f"CREATE TABLE {table}(id,name)")
        db.executemany(f"INSERT INTO {table} VALUES (?,?)", values.items())
    for phase in range(10):
        db.execute("INSERT INTO StringIds VALUES (?,?),(?,?)",
                   (20 + phase, f"void vx::node<(int){phase}>(vx::Args, int)",
                    30 + phase, f"_ZN2vx4nodeILi{phase}EEEvNS_4ArgsEi"))

    def api(time, cid, name):
        db.execute(f"INSERT INTO {RUNTIME} VALUES (?,?,?,?,?,0,?)", (time, time+8, TID, cid, name, int(name == 1)))

    graph = mode.startswith("graph")
    phases = [None] * (1 if mode == "full" else 26)
    if mode == "graph":
        phases = [0] + [1, 2, 3, 4, 5, 6] * 26 + [7, 8]
    if mode == "graph-compact":
        phases=[0]+[1,9,4,5,6]*26+[7,8]
    api(1, 1, 1)
    for i in range(2):
        # Deliberately place *all* work after both CPU ranges, not in their time bins.
        cpu, gpu, base = i * 1000, 100000 + i * 2000, 10 + i * 100
        api(cpu+50, base, 2)
        db.execute(f"INSERT INTO {COPY} VALUES (?,?,{PID},?,0,3,0,7,6144,8,2,2,1,NULL,NULL,NULL,NULL,NULL,NULL)", (gpu, gpu+3, base))
        for j, phase in enumerate(phases):
            cid = base + 1 + (0 if graph else j)
            if not graph or j == 0:
                api(cpu+120+j*10, cid, 4 if graph else 3)
            names = (10, 11, 12) if phase is None else (13, 20+phase, 30+phase)
            provenance = (1, 3, (3 << 32) + j, 1+j) if graph else (2, None, None, 1+j+100*i)
            t = gpu + 10 + j*10
            db.execute(f"INSERT INTO {KERNEL} VALUES (?,?,{PID},?,0,3,0,?,?,?,?,?,?,?,?,564,1,1,256,1,1)",
                       (t, t+5, cid, 141 if graph else 7, *names, *provenance))
        api(cpu+510, base+40, 2)
        db.execute(f"INSERT INTO {COPY} VALUES (?,?,{PID},?,0,3,0,7,4,2,2,1,1,NULL,NULL,NULL,NULL,NULL,NULL)",
                   (gpu+1700, gpu+1702, base+40))
        api(cpu+520, base+41, 5)
        db.execute(f"INSERT INTO {SYNC} VALUES (?,?,{PID},?,0,3,NULL,7,2)", (cpu+521, cpu+527, base+41))
    api(2000, 250, 6)
    db.execute(f"INSERT INTO {SYNC} VALUES (2001,2007,{PID},250,0,3,NULL,4294967295,4),"
               f"(2010,2012,{PID},251,0,3,NULL,4294967295,4)")
    cuda = sum(db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in (RUNTIME, COPY, KERNEL))
    db.execute(f"INSERT INTO DIAGNOSTIC_EVENT VALUES ({PID},1,'Number of CUDA events collected: {cuda}.'),"
               f"({PID},1,'Number of NVTX events collected: 3.'),({PID},2,'Not all CUDA events might have been collected.')")
    db.commit()
    return session


def run(mode, sql=""):
    with closing(sqlite3.connect(":memory:")) as db:
        fixture(db, mode)
        db.executescript(sql)
        return ci.audit(db, log(mode))


class InventoryTests(unittest.TestCase):
    def reject(self, mode, *changes):
        for sql in changes:
            with self.subTest(mode=mode, sql=sql), self.assertRaises(ValueError):
                run(mode, sql)

    def test_all_four_arms_are_positive_inventories(self):
        for mode, direct, replay, per_step in (("full", 1, 0, 1), ("layerwise", 26, 0, 26),
                                               ("graph-layer", 0, 1, 26), ("graph", 0, 1, 159)):
            result = run(mode)
            self.assertEqual((result["steps"], result["direct_launches"], result["graph_replays"], result["kernels"]),
                             (2, 2*direct, 2*replay, 2*per_step))
            self.assertEqual(result["graph_nodes_per_step"], per_step * replay)
            self.assertEqual(result["outside_steps"]["audio_d2d_copies"], 2)
            self.assertTrue(result["warnings"])
            symbols = result["by_symbol"]
            self.assertEqual(sum(s["cooperative"] for s in symbols.values()), 2*direct)
            self.assertEqual(sum(s["ordinary"] for s in symbols.values()), 2*replay*per_step)
            if mode == "graph":
                self.assertEqual([s["per_step"] for s in symbols.values()], [1] + 6*[26] + [1, 1])
                self.assertEqual(symbols["vx::node<8>"]["phase"], "select")

    def test_compact_graph_is_a_distinct_real_phase_sequence(self):
        with closing(sqlite3.connect(":memory:")) as db:
            mode="graph-compact"
            fixture(db,mode)
            token_log=dict(log(mode),graph_limit=128)
            summary=ci.audit(db,token_log)
            self.assertEqual(summary["kernels_per_step"],133)
            self.assertEqual(summary["graph_replays"],2)
            self.assertEqual(summary["by_symbol"]["vx::node<9>"]["per_step"],26)
            with self.assertRaises(ValueError):ci.audit(db,log(mode))
            db.execute(f"UPDATE {KERNEL} SET demangledName=22 WHERE demangledName=29")
            with self.assertRaisesRegex(ValueError, 'symbol|phase'):ci.audit(db,token_log)

    def test_process_local_correlations_and_wrong_thread(self):
        foreign = PID + (1 << 24)
        self.assertEqual(run("full", f"INSERT INTO {KERNEL} SELECT * FROM {KERNEL} WHERE rowid=1;"
                                     f"UPDATE {KERNEL} SET globalPid={foreign} WHERE rowid=3")["kernels"], 2)
        self.reject("full", f"UPDATE {KERNEL} SET globalPid={foreign} WHERE rowid=1",
                    f"UPDATE {RUNTIME} SET globalTid=globalTid+1 WHERE correlationId=11",
                    f"UPDATE {RUNTIME} SET returnValue=1 WHERE correlationId=11",
                    f"UPDATE {RUNTIME} SET correlationId=11 WHERE correlationId=111",
                    f"UPDATE {KERNEL} SET correlationId=999 WHERE rowid=1")

    def test_driver_alias_must_be_unique_nested_and_of_the_same_kind(self):
        wrapper = (f"CREATE TABLE {DRIVER}(start,end,globalTid,correlationId,nameId,returnValue);"
                   f"INSERT INTO {DRIVER} VALUES(121,127,{TID},301,7,0);"
                   f"UPDATE {KERNEL} SET correlationId=301 WHERE correlationId=11;"
                   "UPDATE DIAGNOSTIC_EVENT SET text='Number of CUDA events collected: 17.' WHERE text LIKE 'Number of CUDA%';")
        self.assertEqual(run("full", wrapper)["nested_driver_wrappers"], 1)
        self.reject("full", wrapper + f"INSERT INTO {DRIVER} SELECT * FROM {DRIVER}",
                    wrapper + f"UPDATE {DRIVER} SET nameId=8", wrapper + f"UPDATE {DRIVER} SET end=129",
                    wrapper + f"UPDATE {DRIVER} SET correlationId=10")

    def test_graph_wrapper_in_runtime_table_is_not_a_second_replay(self):
        # A single nested driver call may alias the runtime's correlation. It
        # cannot own an independent subset of the graph, or hide two calls.
        wrapper = (f"INSERT INTO {RUNTIME} VALUES(121,127,{TID},11,8,0,1);"
                   "UPDATE DIAGNOSTIC_EVENT SET text='Number of CUDA events collected: 67.' WHERE text LIKE 'Number of CUDA%';")
        result = run("graph-layer", wrapper)
        self.assertEqual((result["graph_replays"], result["nested_driver_wrappers"]), (2, 1))
        with self.assertRaisesRegex(ValueError, "nested driver wrapper"):
            run("graph-layer", wrapper + f"INSERT INTO {RUNTIME} VALUES(122,126,{TID},77,8,0,1)")
        with self.assertRaisesRegex(ValueError, "split wrapper correlation"):
            run("graph-layer", wrapper + f"UPDATE {RUNTIME} SET correlationId=77 WHERE nameId=8;"
                                         f"UPDATE {KERNEL} SET correlationId=77 WHERE rowid=1")

    def test_ranges_cannot_hide_or_split_work(self):
        self.reject("full", "UPDATE NVTX_EVENTS SET end=NULL WHERE start=100",
                    "UPDATE NVTX_EVENTS SET end=1110 WHERE start=100",
                    "UPDATE NVTX_EVENTS SET text='vox.step.41' WHERE start=100",
                    "UPDATE NVTX_EVENTS SET endGlobalTid=globalTid+1 WHERE start=100",
                    f"UPDATE {RUNTIME} SET start=99 WHERE correlationId=11",
                    f"UPDATE {RUNTIME} SET end=501 WHERE correlationId=11",
                    f"UPDATE {RUNTIME} SET start=80,end=90 WHERE correlationId=11",
                    f"INSERT INTO {RUNTIME} VALUES(140,150,{TID},88,2,0,0)",
                    f"INSERT INTO {RUNTIME} VALUES(550,560,{TID},88,3,0,0)")

    def test_extra_kernels_hidden_copies_or_missing_activities(self):
        self.reject("full", f"INSERT INTO {KERNEL} SELECT * FROM {KERNEL} WHERE rowid=1",
                    f"UPDATE {COPY} SET correlationId=11 WHERE rowid=1",
                    f"UPDATE {COPY} SET bytes=8 WHERE rowid=2", f"UPDATE {COPY} SET graphNodeId=3",
                    f"UPDATE {COPY} SET srcDeviceId=4", f"UPDATE {COPY} SET copyCount=2",
                    f"UPDATE {SYNC} SET start=400 WHERE rowid=1", f"DELETE FROM {COPY} WHERE rowid=3",
                    f"DELETE FROM {SYNC} WHERE rowid=1",
                    f"UPDATE {SYNC} SET syncType=99", f"DROP TABLE {KERNEL}",
                    "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(x); INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES(1)",
                    "CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(x); INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES(1)")

    def test_counts_are_per_submission_not_just_totals(self):
        self.reject("layerwise", f"UPDATE {KERNEL} SET correlationId=12 WHERE correlationId=11",
                    f"UPDATE {KERNEL} SET correlationId=23-correlationId WHERE correlationId IN (11,12)",
                    f"UPDATE {KERNEL} SET end=end+10 WHERE rowid=1",
                    f"UPDATE {KERNEL} SET launchType=1", f"UPDATE {KERNEL} SET graphId=3")
        self.reject("graph-layer", f"UPDATE {KERNEL} SET correlationId=111 WHERE rowid=1",
                    f"UPDATE {KERNEL} SET graphNodeId=graphNodeId-1 WHERE rowid=2",
                    f"UPDATE {KERNEL} SET graphId=NULL", f"UPDATE {RUNTIME} SET nameId=3 WHERE nameId=4")

    def test_graph_requires_node_order_and_exact_symbols_including_entry_and_exit(self):
        self.reject("graph", f"UPDATE {KERNEL} SET demangledName=21,mangledName=31 WHERE rowid=1",
                    f"UPDATE {KERNEL} SET demangledName=27,mangledName=37 WHERE rowid=159",
                    f"UPDATE {KERNEL} SET demangledName=43-demangledName,mangledName=63-mangledName WHERE rowid IN (2,3)",
                    f"UPDATE {KERNEL} SET gridId=500 WHERE rowid=160", f"UPDATE {KERNEL} SET gridId=1",
                    f"UPDATE {KERNEL} SET launchType=2",
                    f"UPDATE {KERNEL} SET graphNodeId=NULL", f"DELETE FROM {KERNEL} WHERE rowid=50")
        self.reject("full", f"UPDATE {KERNEL} SET mangledName=31", f"UPDATE {KERNEL} SET graphNodeId=1",
                    f"UPDATE {RUNTIME} SET nameId=4 WHERE nameId=3", f"UPDATE {RUNTIME} SET nameId=9 WHERE nameId=3")

    def test_physical_device_context_and_stream_are_bound(self):
        self.reject("graph-layer", "UPDATE TARGET_INFO_GPU SET name='different'", "UPDATE TARGET_INFO_GPU SET uuid=NULL",
                    "UPDATE TARGET_INFO_CUDA_CONTEXT_INFO SET processId=47", "UPDATE PROCESSES SET pid=43",
                    "UPDATE TARGET_INFO_CUDA_STREAM SET flag=99 WHERE streamId=141",
                    f"UPDATE {KERNEL} SET deviceId=1", f"UPDATE {KERNEL} SET contextId=2 WHERE rowid=2",
                    f"UPDATE {KERNEL} SET streamId=7 WHERE rowid=1", f"UPDATE {COPY} SET streamId=141",
                    f"UPDATE {KERNEL} SET gridX=188")

    def test_invalid_schema_enums_and_loss_signals(self):
        self.reject("full", "UPDATE META_DATA_EXPORT SET value='3.25' WHERE name='EXPORT_SCHEMA_VERSION'",
                    "UPDATE META_DATA_CAPTURE SET value='Graph' WHERE name='CUDA_GRAPH_TRACE_OPTIONS:MODE'",
                    "UPDATE ENUM_CUDA_KERNEL_LAUNCH_TYPE SET name='unknown' WHERE id=2",
                    f"UPDATE {KERNEL} SET launchType=0", f"UPDATE {RUNTIME} SET eventClass=5",
                    "UPDATE DIAGNOSTIC_EVENT SET text='3 records dropped' WHERE severity=2",
                    "UPDATE DIAGNOSTIC_EVENT SET text='Number of CUDA events collected: 999.' WHERE text LIKE 'Number of CUDA%'")

    def test_token_log_bounds_stop_and_types(self):
        for change in (dict(ids=[32, 2, 4]), dict(ids=[32, 33, 2]), dict(ids=[32, True, 4]),
                       dict(ids=[-1, 32, 4]), dict(positions=[39.0, 40]), dict(positions=[39, 41]),
                       dict(audio_rows=43), dict(mode="graph"), dict(binary_sha256="bad")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ci.token_log(json.dumps({**log("full"), **change}), "full")

    def test_read_only_cli_hashes_session_and_cross_arm_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "test.so"
            binary.write_bytes(BINARY)
            for mode in ci.MODES:
                (root / f"{mode}.json").write_text(json.dumps(log(mode)))
                with closing(sqlite3.connect(root / f"{mode}.sqlite")) as db:
                    session = fixture(db, mode)
                # Stand-in for the header/session cross-check, not an Nsight report.
                (root / f"{mode}.nsys-rep").write_bytes(b"NVIDIA Tegra Profiler Report 2025@6@3@541-" + session.encode())
            original = {p: p.read_bytes() for p in root.iterdir()}
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(ci.main([str(root), "--binary", str(binary)]), 0)
            result = json.loads(output.getvalue())
            self.assertEqual(result["status"], "PASS")
            self.assertNotIn("uuid", result["hardware"])
            self.assertTrue(result["binary_verified"])
            self.assertEqual(original, {p: p.read_bytes() for p in root.iterdir()})
            for mode in ci.MODES:
                for key, suffix in (("raw", ".nsys-rep"), ("sqlite", ".sqlite"), ("token", ".json")):
                    self.assertEqual(result["modes"][mode][key + "_sha256"],
                                     hashlib.sha256(original[root / (mode + suffix)]).hexdigest())
            for target, wrong in ((binary, b"not the same binary"),
                                  (root / "graph.json", json.dumps({**log("graph"), "ids": [32, 33, 99]}).encode()),
                                  (root / "graph.nsys-rep", original[root / "full.nsys-rep"]),
                                  (root / "graph.sqlite", b"invalid sqlite")):
                target.write_bytes(wrong)
                with self.subTest(target=target), redirect_stdout(io.StringIO()) as output:
                    self.assertNotEqual(ci.main([str(root), "--binary", str(binary)]), 0)
                    self.assertEqual(json.loads(output.getvalue())["status"], "FAIL")
                target.write_bytes(original[target])
