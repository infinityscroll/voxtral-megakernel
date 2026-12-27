"""Only SQLite schema fixtures; not evidence of vLLM GPU replay."""

from contextlib import closing
import sqlite3
import unittest

from bench.vllm_nodes import inspect


def recorded(edit=""):
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(
            """
        CREATE TABLE META_DATA_EXPORT(name, value);
        INSERT INTO META_DATA_EXPORT VALUES ('EXPORT_SCHEMA_VERSION','3.24.8'), ('EXPORT_PARAM_TABLES_TO_EXPORT',''),
        ('EXPORT_PARAM_TIMES_TO_EXPORT',''), ('EXPORT_PRODUCT_VERSION','synthetic');
        CREATE TABLE META_DATA_CAPTURE(name, value);
        INSERT INTO META_DATA_CAPTURE VALUES ('CUDA_GRAPH_TRACE_OPTIONS:MODE','Node');
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES (1,'cudaGraphLaunch_v10000'),(2,'cudaLaunchKernel');
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId,nameId,returnValue);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (10,12,16777218,1,1,0),(40,42,16777218,2,1,0);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,globalPid,correlationId,deviceId,contextId,graphNodeId,graphId);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
          (20,25,16777216,1,0,1,(23<<32),23),(24,28,16777216,1,0,1,(23<<32)+1,23),
          (50,55,16777216,2,0,1,(23<<32),23),(54,58,16777216,2,0,1,(23<<32)+1,23),
          (56,59,16777216,3,0,1,0,0);
        """
        )
        db.executescript(edit)
        return inspect(db)


class Audit(unittest.TestCase):
    def test_interval_union_and_repeated_graph(self):
        x = recorded()
        self.assertEqual(x["active_union_ms"], 17 / 1e6)
        self.assertEqual(x["graph_calls_with_children"], 2)
        self.assertEqual(x["graphs"][0]["physical_nodes"], {"KERNEL": 2})
        self.assertEqual(x["outside_graph"], {"KERNEL": 1})

    def test_compact_copy_ids_require_context_complete_ordinals_and_correlation(self):
        copy = """CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,globalPid,correlationId,deviceId,contextId,graphNodeId,copyKind,bytes);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(28,29,16777216,1,0,1,2,8,6144),(58,59,16777216,2,0,1,2,8,6144);"""
        self.assertEqual(recorded(copy)["compact_copy_ids"], 2)
        for edit in (
            "bytes=0",
            "contextId=2",
            "copyKind=1",
            "correlationId=99",
            "graphNodeId=1",
            "graphNodeId=3",
        ):
            with self.assertRaises(ValueError):
                recorded(copy + "UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET " + edit)

    def test_unlinked_partial_and_wrong_graph(self):
        for change in (
            "UPDATE META_DATA_CAPTURE SET value='Graph'",
            "DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start=20",
            "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphId=91 WHERE start=20",
            "UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET globalTid=33554444 WHERE correlationId=1",
            "UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET returnValue=1 WHERE correlationId=1",
            "UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET nameId=2",
        ):
            with self.assertRaises(ValueError):
                recorded(change)
