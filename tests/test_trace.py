import sqlite3
import unittest

from vox.trace import audit, KERNEL, RUNTIME


class TraceTests(unittest.TestCase):
    """Synthetic rows only. This is not a recorded GPU trace."""
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(f"""
          CREATE TABLE NVTX_EVENTS (start, end, text);
          INSERT INTO NVTX_EVENTS VALUES(0,100,'vox.step.39');
          CREATE TABLE StringIds (id, value);
          INSERT INTO StringIds VALUES(1, 'cudaLaunchCooperativeKernel_v9000'),
                (2,'vox_step'), (3,'cudaStreamSynchronize'), (4,'cudaGraphLaunch_v10000');
          CREATE TABLE {RUNTIME} (start, end, correlationId, nameId);
          INSERT INTO {RUNTIME} VALUES(10,20,77,1), (21,94,78,3);
          CREATE TABLE {KERNEL} (start, end, correlationId, shortName, graphNodeId, graphId);
          INSERT INTO {KERNEL} VALUES (15,90,77,2,0,NULL);
        """)

    def test_direct_only(self):
        self.assertEqual(audit(self.db, [39]), 1)
        with self.assertRaises(ValueError):
            audit(self.db, [39, 40])

    def test_single_node_graph_replay_fails_by_api_alone(self):
        self.db.execute(f"UPDATE {RUNTIME} SET nameId=4 WHERE nameId=1")
        with self.assertRaisesRegex(ValueError, "graph API"):
            audit(self.db, [39])

    def test_hidden_driver_graph_fails(self):
        self.db.executescript("INSERT INTO StringIds VALUES(5,'cuGraphLaunch');"
                              "CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER (start,end,correlationId,nameId);"
                              "INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES(11,14,77,5);")
        with self.assertRaisesRegex(ValueError, "graph API"):
            audit(self.db, [39])

    def test_graph_node_metadata_alone_fails(self):
        for col in ("graphNodeId", "graphId"):
            self.db.execute(f"UPDATE {KERNEL} SET {col}=42")
            with self.assertRaisesRegex(ValueError, "CUDA Graph"):
                audit(self.db, [39])
            self.db.execute(f"UPDATE {KERNEL} SET {col}=0")

    def test_one_sync_many_kernels_fails(self):
        self.db.execute(f"INSERT INTO {KERNEL} VALUES (90,92,79,2,0,0)")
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
        self.db.executescript("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start,end);"
                              "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(5,9);")
        with self.assertRaisesRegex(ValueError, "extra device activity"):
            audit(self.db, [39])
