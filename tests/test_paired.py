import unittest

from vox.paired import compare


def demo():
    return [dict(manifest_sha256="a"*64, bucket=b, block=i,
                 graph_ms=[10, 8, 9], full_ms=[5, 4, 4.5])
            for b in ("short", "long") for i in range(3)]


def run(data):
    return compare(data, buckets=["short", "long"], blocks=3, steps=3, draws=200)


class PairTests(unittest.TestCase):
    def test_ratio_and_stratification(self):
        data = demo()
        self.assertEqual(run(data)["paired_percentile_95"], [.5, .5])
        for r in data:
            if r["bucket"] == "long":
                r["full_ms"] = [15, 12, 13.5]
        # Resampling by frame or across buckets would broaden this interval.
        result = run(data)
        self.assertEqual(result["paired_percentile_95"], [1, 1])
        self.assertEqual(result["interpretation"], "inconclusive")
        self.assertEqual(result["per_context_median"], {"short": .5, "long": 1.5})
        self.assertEqual(run(reversed(data)), result)

    def test_missing_duplicate_mixed_or_bad_data(self):
        for broken in (dict(manifest_sha256="b"*64), dict(block=1), dict(bucket="wrong"),
                       dict(full_ms=[5]), dict(graph_ms=[8, 8, float('nan')])):
            data = demo()
            data[0].update(broken)
            with self.assertRaises(ValueError):
                run(data)
        with self.assertRaises(ValueError):
            run(demo()[1:])
