"""CPU-only checks of the arithmetic contract and the CUDA verifier's failure gates."""

from importlib.util import find_spec
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

from bench.check_audio_ops import bits, exact, outputs, reference, sample, scheduled_mean
from vox.audio_ops import _load


class ContractTests(unittest.TestCase):
    def test_one_token_one_reduction(self):
        for value in (0, 1, -2):
            self.assertEqual(scheduled_mean([value] * 1280), value**2)
        for n in (4, 1279, 1281, 5120):
            with self.assertRaises(ValueError):
                scheduled_mean([0] * n)

    def test_chain_and_tree_rounding_witnesses(self):
        def mean(*ones):
            row = [0] * 1280
            row[0] = 4096  # square = 2^24. Adding 1 ties to even, adding 2 does not.
            for i in ones:
                row[i] = 1
            return struct.pack("!f", scheduled_mean(row)).hex()

        unchanged, increment = "464ccccd", "464ccccf"
        self.assertEqual(mean(128, 256, 384), unchanged)  # left fold, not paired sums
        self.assertEqual(mean(128, 640), increment)  # both ones in the same chain
        self.assertEqual(mean(1, 65), increment)  # offset 64 combines the ones first
        self.assertEqual(mean(1, 2), unchanged)  # offsets 2 and 1 see separate ties
        self.assertEqual(mean(1279), unchanged)

    def test_reject_missing_or_stale_extension_before_import(self):
        root = Path(".build/audio-ops")
        with patch.object(Path, "is_file", return_value=False), self.assertRaises(FileNotFoundError):
            _load(root, {})
        expected = dict(torch="2.15.0+cu132", source_sha256="source", cxx11_abi=1)
        with patch.object(Path, "is_file", return_value=True), patch("vox.audio_ops.digest", return_value="so"):
            for field in (*expected, "binary_sha256"):
                stale = dict(expected, binary_sha256="so")
                stale[field] = "wrong"
                with patch("vox.audio_ops.load", return_value=stale), self.assertRaisesRegex(RuntimeError, field):
                    _load(root, expected)


@unittest.skipUnless(find_spec("torch"), "optional CPU tensor tests need PyTorch")
class TensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_prealigned_bias_preserves_every_sdpa_shape_and_key(self):
        import torch
        from vox.fused_graph import bias_for

        q = torch.arange(4)[:, None]
        key = torch.arange(753)
        mask = ((q <= key) & (key <= q + 749))[None, None]
        template = torch.empty(1, dtype=torch.bfloat16)
        for n in [*range(144, 753, 4), 753]:
            bias = bias_for(mask, n, template)
            self.assertEqual(tuple(bias.shape), (1, 1, 4, n))
            self.assertTrue(all(x % 8 == 0 for x in bias.stride()[:-1]))
            self.assertEqual(bias.stride()[-1], 1)
            self.assertTrue(torch.equal(bias == 0, mask[..., -n:]))
            self.assertTrue(torch.equal(bias == -torch.inf, ~mask[..., -n:]))

    def test_real_strides_and_bf16_boundaries(self):
        import torch

        with torch.inference_mode():
            d = sample(9, "cpu")
            out, stats = reference(d)
            self.assertEqual(stats.shape, (2, 4))
            self.assertEqual(stats.dtype, torch.float32)
            layouts = {
                "x": ((1, 4, 1280), (5120, 1, 4)),
                "gain": ((1280,), (1,)),
                "q": ((1, 32, 4, 64), (8192, 64, 2048, 1)),
                "cos": ((1, 4, 64), (256, 64, 1)),
                "gate": ((1, 4, 5120), (20480, 5120, 1)),
            }
            layouts.update(k=layouts["q"], sin=layouts["cos"], up=layouts["gate"], rms=layouts["x"])
            for name, t in [*d.items(), *out.items()]:
                self.assertEqual((t.shape, t.stride()), layouts[name])
                self.assertEqual(t.dtype, torch.bfloat16)
            x = d["x"].float() * stats[1, :, None]
            exact("rms", d["gain"] * x.bfloat16(), out["rms"])
            self.assertFalse(torch.equal((x * d["gain"].float()).bfloat16(), out["rms"]))
            gate = torch.nn.functional.silu(d["gate"].float()) * d["up"].float()
            self.assertFalse(torch.equal(gate.bfloat16(), out["gate"]))

    def test_vectorized_worker_tree_matches_scalar_schedule(self):
        import torch

        with torch.inference_mode():
            x = sample(0, "cpu")["x"][0]
            v = x.float().square().reshape(4, 10, 128)
            a, b = v[:, 0] + v[:, 4] + v[:, 8], v[:, 1] + v[:, 5] + v[:, 9]
            c, d = v[:, 2] + v[:, 6], v[:, 3] + v[:, 7]
            s = a + b + c + d
            while s.shape[1] > 1:
                lo, hi = s.chunk(2, dim=1)
                s = lo + hi
            # Do not use CPU torch.mean as an oracle for a CUDA reduction order.
            exact("mean", s.flatten() * (1 / 1280), torch.tensor([scheduled_mean(r) for r in x.tolist()]))

    def test_rope_half_indices_and_rounded_products(self):
        import torch

        with torch.inference_mode():
            for i in (0, 1):
                d = sample(i, "cpu")
                out, _ = reference(d)
                c0, c1 = d["cos"][:, None].float().chunk(2, -1)
                s0, s1 = d["sin"][:, None].float().chunk(2, -1)
                for name in ("q", "k"):
                    a, b = d[name].float().chunk(2, -1)
                    pair = torch.empty_like(d[name])
                    pair[..., :32] = (a * c0).bfloat16() + (-b * s0).bfloat16()
                    pair[..., 32:] = (b * c1).bfloat16() + (a * s1).bfloat16()
                    exact(name, pair, out[name])
                    self.assertFalse(torch.equal((a * c0 - b * s0).bfloat16(), pair[..., :32]))

    def test_full_finite_gate_input_set(self):
        import torch

        with torch.inference_mode():
            gate = torch.cat([sample(i, "cpu")["gate"] for i in (0, 2, 4, 6)])
            self.assertTrue(torch.isfinite(gate).all())
            self.assertEqual(bits(gate).unique().numel(), 65280)

    def test_exact_rejects_sign_zero_nonfinite_stride_stats_bit_and_alias(self):
        import torch

        with torch.inference_mode():
            d = sample(0, "cpu")
            out, stats = reference(d)
            outputs("cpu", out, out, d)
            with self.assertRaisesRegex(AssertionError, "alias"):
                outputs("cpu", dict(out, k=d["k"]), out, d)
            with self.assertRaises(AssertionError):
                exact("stride", out["rms"].contiguous(), out["rms"])
            altered = stats.clone()
            bits(altered)[0, 1] += 1
            with self.assertRaisesRegex(AssertionError, "1 bad"):
                exact("mean", altered, stats)
            for a, b in ((0.0, -0.0), (float("nan"), float("nan")), (float("inf"), float("inf"))):
                with self.assertRaisesRegex(AssertionError, "1 bad"):
                    exact("bits", torch.tensor([a]).bfloat16(), torch.tensor([b]).bfloat16())


if __name__ == "__main__":
    unittest.main()
