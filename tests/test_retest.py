"""Synthetic, CPU-only controls for the follow-up. Never transcribe the protected set."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from bench.cohort import DESIGN, PRIMARY, choose, disjoint, frames
from bench.retest_metrics import (
    PROTOCOL,
    POLICIES,
    arm_binary,
    file_order,
    matrix_meta,
    policy_order,
    select,
    verify_rows,
)
from vox.assets import digest


def selection_fixture():
    clip = next(x for x in PRIMARY["clips"] if x["split"] == "calibration")
    return dict(
        design=digest(PROTOCOL),
        clip_id=clip["id"],
        clip_sha256=clip["sha256"],
        binaries={
            k: dict(capacity=dict(file_policy=i), sha256="b" * 64) for i, k in enumerate(POLICIES)
        },
        stock=dict(ids=[32, 33], text="ok"),
        rows=[
            dict(policy=k, rep=i, order=j, ms=1 if k == "native" else 2, ids=[32, 33], text="ok")
            for i, j, k in policy_order()
        ],
    )


def fake_files():
    meta = dict(incumbent_binary="a" * 64, runner_binary="b" * 64)
    clips = [
        dict(id=str(i), speaker=str(i), text="hi", duration_s=3.1, split="validation", sha256=str(i))
        for i in range(32)
    ]
    rows = [
        dict(
            **meta,
            mode=m,
            binary_sha256=arm_binary(meta, m),
            clip_id=str(i),
            sha256=str(i),
            rep=r,
            order=j,
            reference="hi",
            truth="hi",
            duration_s=3.1,
            text="hi",
            normalized="hi",
            ids=[32, 2],
            stop="eos",
            cached_steps=1,
            positions=[39],
            latency_ms=10 if m == "full" else 11,
        )
        for i, r, j, m in file_order()
        if r >= 0
    ]
    return rows, meta, dict(clips=clips)


class Retest(unittest.TestCase):
    def test_ranking_independent_of_order_and_original_speakers(self):
        lengths = {x["id"]: x["samples"] for x in PRIMARY["clips"]}
        for i in range(10000, 10050):
            lengths[f"{i}-100-0001"] = 16000
            lengths[f"{i}-100-0002"] = 480001
        self.assertEqual(choose(lengths), choose(dict(reversed(list(lengths.items())))))
        self.assertTrue(
            all(x.endswith("0001") and int(x.split("-")[0]) >= 10000 for x in choose(lengths))
        )
        self.assertEqual(len(choose(lengths)), 32)
        with self.assertRaises(ValueError):
            disjoint(PRIMARY["clips"][-32:])
        with self.assertRaises(ValueError):
            choose({})
        with self.assertRaises(ValueError):
            frames(b"not a FLAC stream")

    def test_calibration_excludes_changed_ids_before_a_tie(self):
        data = selection_fixture()
        self.assertEqual(select(data)["selected"], "native")
        first = next(x for x in data["rows"] if x["policy"] == "native")
        first["ids"] = [32, 32]
        self.assertEqual(select(data)["selected"], "share")
        self.assertEqual(select(data)["rejected"], ["native"])
        data["rows"].reverse()
        with self.assertRaisesRegex(ValueError, "policy order"):
            select(data)

    def test_incumbent_must_be_the_actual_qualified_binary(self):
        choice = selection_fixture()
        choice.update(selected="native", revision="x", factor=3)
        current = dict(revision="x", factor=3, binary_sha256="b" * 64)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "incumbent"):
                matrix_meta(Path(d), current, dict(binary_sha256="0" * 64), choice)

    def test_independent_file_matrix(self):
        rows, meta, data = fake_files()
        self.assertEqual(len(rows), 1120)
        self.assertEqual(Counter(r["mode"] for r in rows), {k: 160 for k in DESIGN["arms"]})
        r = verify_rows(rows, meta, data)
        self.assertTrue(r["primary_win"] and r["lowest_median"])
        broken = deepcopy(rows)
        broken[-1]["ids"][0] = 33
        self.assertFalse(verify_rows(broken, meta, data)["primary_win"])
        for bad in (rows[1:], rows + [rows[-1]], list(reversed(rows))):
            with self.assertRaises(ValueError):
                verify_rows(bad, meta, data)
        old = next(r for r in rows if r["mode"] == "incumbent")
        old["binary_sha256"] = meta["runner_binary"]
        with self.assertRaisesRegex(ValueError, "wrong engine"):
            verify_rows(rows, meta, data)

    def test_transposed_short_rows_retain_order_and_do_not_alias_probabilities(self):
        for length in range(45, 129, 2):
            work = {}
            for i in range(256):
                for t in range(i // 16, length, 16):
                    index = 128 + 2 * (t * 17 + i % 16)
                    self.assertNotIn(index, work)
                    self.assertGreaterEqual(index, length)
                    self.assertLess(index + 1, 9216)
                    work[index] = (t, i % 16)
            for t in range(length):
                self.assertEqual(
                    [work[128 + 2 * (t * 17 + l)] for l in range(16)], [(t, l) for l in range(16)]
                )
            self.assertEqual(len(work), length * 16)
