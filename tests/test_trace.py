import sqlite3
import unittest

from vox.trace import audit, KERNEL, RUNTIME


class TraceTests(unittest.TestCase):
    """Synthetic rows only. This is not a recorded GPU trace."""

    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(
            f"""
          CREATE TABLE META_DATA_EXPORT(name,value);
          INSERT INTO META_DATA_EXPORT VALUES ('EXPORT_SCHEMA_VERSION','3.24.8');
          CREATE TABLE ENUM_CUDA_KERNEL_LAUNCH_TYPE(id,name);
          INSERT INTO ENUM_CUDA_KERNEL_LAUNCH_TYPE VALUES(2,'CUDA_KERNEL_LAUNCH_TYPE_COOPERATIVE_SINGLE_DEVICE');
          CREATE TABLE NVTX_EVENTS (start, end, text,globalTid);
          INSERT INTO NVTX_EVENTS VALUES(0,100,'vox.step.39',16777219);
          CREATE TABLE StringIds (id, value);
          INSERT INTO StringIds VALUES(1, 'cudaLaunchCooperativeKernel_v9000'),
                (2,'vox_step'), (3,'cudaStreamSynchronize'), (4,'cudaGraphLaunch_v10000');
          CREATE TABLE {RUNTIME} (start, end, correlationId, nameId,globalTid,returnValue);
          INSERT INTO {RUNTIME} VALUES(10,20,77,1,16777219,0), (21,94,78,3,16777219,0);
          CREATE TABLE {KERNEL} (start, end, correlationId, shortName, graphNodeId, graphId,globalPid,launchType,deviceId,contextId,streamId);
          INSERT INTO {KERNEL} VALUES (15,90,77,2,0,NULL,16777216,2,0,1,7);
        """
        )

    def test_direct_only(self):
        self.assertEqual(audit(self.db, [39]), 1)
        with self.assertRaises(ValueError):
            audit(self.db, [39, 40])

    def test_single_node_graph_replay_fails_by_api_alone(self):
        self.db.execute(f"UPDATE {RUNTIME} SET nameId=4 WHERE nameId=1")
        with self.assertRaisesRegex(ValueError, "graph API"):
            audit(self.db, [39])

    def test_hidden_driver_graph_fails(self):
        self.db.executescript(
            "INSERT INTO StringIds VALUES(5,'cuGraphLaunch');"
            "CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER (start,end,correlationId,nameId,globalTid,returnValue);"
            "INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES(11,14,77,5,16777219,0);"
        )
        with self.assertRaisesRegex(ValueError, "graph API"):
            audit(self.db, [39])

    def test_graph_node_metadata_alone_fails(self):
        for col in ("graphNodeId", "graphId"):
            self.db.execute(f"UPDATE {KERNEL} SET {col}=42")
            with self.assertRaisesRegex(ValueError, "CUDA Graph"):
                audit(self.db, [39])
            self.db.execute(f"UPDATE {KERNEL} SET {col}=0")

    def test_one_sync_many_kernels_fails(self):
        self.db.execute(f"INSERT INTO {KERNEL} VALUES (90,92,77,2,0,0,16777216,2,0,1,7)")
        with self.assertRaisesRegex(ValueError, "2 device kernels"):
            audit(self.db, [39])

    def test_mismatched_correlation_fails(self):
        self.db.execute(f"UPDATE {KERNEL} SET correlationId=9")
        with self.assertRaisesRegex(ValueError, "correlated"):
            audit(self.db, [39])

    def test_missing_metadata_or_kernel_activity_fails(self):
        self.db.executescript(f"DROP TABLE {KERNEL};")
        with self.assertRaises(ValueError):
            audit(self.db, [39])
        self.db.execute(f"CREATE TABLE {KERNEL} (start,end,correlationId,shortName)")
        with self.assertRaisesRegex(ValueError, "graph provenance"):
            audit(self.db, [39])

    def test_hidden_transfer_fails(self):
        self.db.executescript(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start,end,globalPid,correlationId);"
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(5,9,16777216,77);"
        )
        with self.assertRaisesRegex(ValueError, "extra device activity"):
            audit(self.db, [39])

    def test_completion_after_cpu_range(self):
        self.db.execute(f"UPDATE {KERNEL} SET start=120, end=260")
        self.assertEqual(audit(self.db, [39]), 1)

    def test_unpaired_async_kernel_on_another_stream(self):
        self.db.execute(f"INSERT INTO {KERNEL} VALUES (150,160,81,2,0,0,16777216,2,0,1,8)")
        with self.assertRaisesRegex(ValueError, "uncorrelated"):
            audit(self.db, [39])

    def test_process_local_correlation_id(self):
        self.db.execute(f"INSERT INTO {KERNEL} VALUES (15,16,77,2,0,0,33554432,2,0,2,8)")
        self.assertEqual(audit(self.db, [39]), 1)
        self.db.execute(f"DELETE FROM {KERNEL} WHERE globalPid=16777216")
        with self.assertRaisesRegex(ValueError, "0 device kernels"):
            audit(self.db, [39])

    def test_reject_unverified_schema(self):
        self.db.execute("UPDATE META_DATA_EXPORT SET value='99.1'")
        with self.assertRaisesRegex(ValueError, "version"):
            audit(self.db, [39])

    def test_nested_driver_may_own_correlation(self):
        self.db.executescript(
            "INSERT INTO StringIds VALUES(5,'cuLaunchCooperativeKernel');"
            "CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER (start,end,correlationId,nameId,globalTid,returnValue);"
            "INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES(11,14,153,5,16777219,0);"
        )
        self.db.execute(f"UPDATE {KERNEL} SET correlationId=153")
        self.assertEqual(audit(self.db, [39]), 1)
        self.db.execute("UPDATE CUPTI_ACTIVITY_KIND_DRIVER SET end=23")
        with self.assertRaisesRegex(ValueError, "wrapper"):
            audit(self.db, [39])

    def test_regular_launch_type_rejected(self):
        self.db.execute(f"UPDATE {KERNEL} SET launchType=1")
        with self.assertRaisesRegex(ValueError, "launch type"):
            audit(self.db, [39])

    def test_two_steps_can_be_submitted_before_either_kernel_starts(self):
        self.db.executescript(
            f"""
            UPDATE {KERNEL} SET start=215,end=230;
            INSERT INTO NVTX_EVENTS VALUES(100,200,'vox.step.40',16777219);
            INSERT INTO {RUNTIME} VALUES(110,120,89,1,16777219,0);
            INSERT INTO {KERNEL} VALUES(232,240,89,2,NULL,0,16777216,2,0,1,7);
        """
        )
        self.assertEqual(audit(self.db, [39, 40]), 2)
        self.db.execute(f"UPDATE {KERNEL} SET streamId=8 WHERE correlationId=89")
        with self.assertRaisesRegex(ValueError, "stream"):
            audit(self.db, [39, 40])
        self.db.execute(
            f"UPDATE {KERNEL} SET streamId=7, start=200, end=205 WHERE correlationId=89"
        )
        with self.assertRaisesRegex(ValueError, "order"):
            audit(self.db, [39, 40])
