"""Offline tests of timing eligibility. No simulated GPU result qualifies a build."""

import unittest
from bench.resident import checked_arm, check_counts, BASE


def counts(n, kind="exact"):
    filled = min(n, 149)
    graph = kind == "graph"
    return dict(
        kind=kind,
        setup_device_cursor_check=True,
        failed=False,
        prefix_positions=156,
        eager_prefills=1,
        captures=1 if graph else 150,
        setup_replays=1 if graph else 150,
        eager_fill_ticks=filled if graph else 0,
        fill_replays=0 if graph else filled,
        encoder_positions=156 + 4 * n,
        staged_continuations=n,
        replays=n - filled if graph else n,
        blocking_h2d_continuations=n,
        cuda_cast_continuations=0,
    )


class ScheduleTest(unittest.TestCase):
    def test_arms(self):
        self.assertEqual(len(set(map(checked_arm, BASE))), len(BASE))
        for name in ("padded/full", "exact/stock", "x", "graph/full/cache", "exact/full/cached/"):
            with self.assertRaises(ValueError):
                checked_arm(name)

    def test_replay_boundaries(self):
        for n in (1, 148, 149, 150, 217, 11260):
            for kind in ("graph", "exact", "fused"):
                expected = counts(n, kind)
                check_counts(kind + "/full", expected, n)
                for field, value in expected.items():
                    if field == "kind":
                        value = "eager"
                    else:
                        value = not value if type(value) is bool else value + 1
                    with self.assertRaises(ValueError, msg=field):
                        check_counts(kind + "/full", dict(expected, **{field: value}), n)

    def test_cannot_rename_cpu_staging_as_cuda(self):
        with self.assertRaises(ValueError):
            check_counts("exact/full/cuda", counts(217), 217)
        check_counts(
            "exact/full/cuda",
            dict(counts(217), blocking_h2d_continuations=0, cuda_cast_continuations=217),
            217,
        )
