import math
import struct
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from vox.contract import REAL, TINY, EOS, STREAM_PAD, can_generate, prompt, scheduling, traffic
from vox.oracle import (Cached, Entry, Result, attend, bf, delay_embedding, full_prefix,
                        inputs, rms, smoke, split_rope, tiny)


class ContractTests(unittest.TestCase):
    def test_alignment_and_stops(self):
        self.assertEqual(prompt(), [1] + [32] * 38)
        self.assertEqual(len(prompt(30)), 63)
        self.assertTrue(can_generate(STREAM_PAD, 40, 41))
        self.assertFalse(can_generate(EOS, 40, 41))
        self.assertFalse(can_generate(7, 41, 41))
        self.assertFalse(can_generate(7, REAL.max_position, 200000))

    def test_real_bytes_and_wrap(self):
        self.assertEqual((REAL.layers, REAL.q, REAL.kv), (26, 4096, 1024))
        first = traffic(0)
        self.assertEqual(first["block_matrices"], 6052380672)
        self.assertEqual(first["tied_head"], 805306368)
        self.assertEqual(first["kv_read"], 106496)
        self.assertEqual(traffic(8191)["total"], 7730208768)
        self.assertEqual(traffic(8191), traffic(8192))
        self.assertEqual(traffic(8191)["kv_read"] - traffic(8190)["kv_read"], 106496)
        for p in (-1, 131072):
            with self.assertRaises(ValueError):
                traffic(p)
        with self.assertRaises(ValueError):
            tiny(s=REAL)

    def test_host_cost_is_not_gpu_traffic(self):
        self.assertEqual(scheduling(750)["revisit_all"], sum(range(1, 751)))
        self.assertEqual(scheduling(11250)["incremental"], 11250)
        self.assertEqual(scheduling(11250)["revisit_all"], 63286875)


class OracleTests(unittest.TestCase):
    def test_round_to_nearest_even(self):
        self.assertEqual(bf(1 + 1/256), 1)
        self.assertEqual(bf(-1 - 3/256), -1 - 2/128)
        with self.assertRaises(ValueError):
            bf(math.nan)
        self.assertEqual(rms((0, 0), (1, 1)), (0, 0))

    def test_rotary_not_interleaved_or_modulo(self):
        self.assertEqual(split_rope((1, 2, 3, 4), 0, 4), (1, 2, 3, 4))
        self.assertEqual(split_rope((1, 2, 3, 4), 1, 4), (-1.9765625, 1.9921875, 2.453125, 4))
        self.assertNotEqual(split_rope((1, 2, 3, 4), 8192, 4), (1, 2, 3, 4))

    def test_grouped_values_and_stable_softmax(self):
        vals = (1.,)*4 + (2.,)*4
        keys = (1e3,)*8
        r = Entry(0, keys, vals)
        self.assertEqual(attend(TINY, (100.,)*16, [r]), (1.,)*8 + (2.,)*8)
        r2 = Entry(1, keys, tuple(v*3 for v in vals))
        self.assertEqual(attend(TINY, (100.,)*16, [r, r2]), (2.,)*8 + (4.,)*8)

    def test_time_embedding_and_input_injection(self):
        self.assertEqual(delay_embedding(0, 8), (1.,)*4 + (0.,)*4)
        self.assertEqual(delay_embedding(6, 8)[1], 0.82421875)
        m = tiny()
        a = inputs(1)[0]
        d6 = Cached(m)
        self.assertNotEqual(d6.scales[0], d6.scales[1])
        out = d6.step(1, a)
        self.assertNotEqual(out, Cached(m, delay=30).step(1, a))
        self.assertNotEqual(out, Cached(m).step(1, (0,)*8))
        self.assertNotEqual(out, Cached(m).step(2, a))
        self.assertEqual(out.logits[:3], (0.251953125, 0.1572265625, 0.921875))
        self.assertEqual(Result(0, (-1, 2, 2)).token, 1)

    def test_every_logit_matches_full_recomputation_across_wraps(self):
        for window, delay in ((1, 6), (4, 12), (5, 30)):
            m = tiny(seed=66, s=replace(TINY, window=window))
            pairs = [(i, a) for i, a in enumerate(inputs(15))]
            c = Cached(m, delay)
            actual = [c.step(token, x) for token, x in pairs]
            self.assertEqual(actual, full_prefix(m, pairs, delay))
            for ring in c.rings:
                self.assertEqual(sorted(r.pos for r in ring), list(range(15-window, 15)))

    def test_detect_stale_history_and_bad_input(self):
        c = Cached(tiny())
        for token, audio in ((-1, [0]*8), (37, [0]*8), (1, [0]*7)):
            with self.assertRaises(ValueError):
                c.step(token, audio)
        c.step(1, [0]*8)
        c.rings[0][0] = None
        with self.assertRaisesRegex(ValueError, "stale KV"):
            c.step(1, [0]*8)

    def test_reproducible_smoke_interchange(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"tiny.bin"
            self.assertEqual(smoke(path), [35, 19, 19, 22, 8, 33, 33, 4, 9, 36, 15])
            raw = path.read_bytes()
            self.assertEqual(struct.unpack("<4sII", raw[:12]), (b"VXT1", 1696, 11))
            self.assertEqual(len(raw), 12 + 1696*2 + 11*(8 + 2*(8+37+2*2*8)))
            smoke(path)
            self.assertEqual(path.read_bytes(), raw)
