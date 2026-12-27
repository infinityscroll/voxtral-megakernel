"""Host guards plus optional tiny random CPU SDPA chains; no CUDA, assets or downloads."""

from contextlib import closing
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import os
import sqlite3
from types import SimpleNamespace
import unittest

from bench.check_audio_graph import addresses, audit, verify
from vox.audio_graph import AudioGraph, _Chain, _Output, _State
from vox.contract import REAL, prompt


class ChainTests(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(num_mel_bins=128, sliding_window=750)
        self.chain = _Chain(self.config)
        self.prefix = SimpleNamespace(shape=(1, 128, 312))
        self.tick = SimpleNamespace(shape=(1, 128, 8))
        self.modes = []

    def submit(self, mode, x):
        self.modes.append(mode)
        length = self.chain.seen + x.shape[-1] // 2
        return SimpleNamespace(cache=SimpleNamespace(get_seq_length=lambda: length))

    def test_200_tick_schedule_and_delay(self):
        for delay in (6, 5, 4, 3):
            self.chain = _Chain(self.config)
            self.modes.clear()
            n = len(prompt(delay))
            x = SimpleNamespace(shape=(1, 128, 8 * n))
            out = self.chain.advance(x, None, self.submit)
            for _ in range(200):
                out = self.chain.advance(self.tick, out, self.submit)
            fill = 149 + (6 - delay)
            self.assertEqual(self.modes, ["prefix"] + ["fill"] * fill + ["replay"] * (200 - fill))
            self.assertEqual(self.chain.seen, 4 * (n + 200))
            self.assertEqual((self.chain.fill, self.chain.replays), (fill, 200 - fill))

    def test_no_foreign_stale_reentrant_or_implicit_reset(self):
        def busy(mode, x):
            with self.assertRaisesRegex(RuntimeError, "concurrent"):
                self.chain.advance(x, None, self.submit)
            return self.submit(mode, x)

        prefix = self.chain.advance(self.prefix, None, busy)
        out = self.chain.advance(self.tick, prefix, self.submit)
        for prev in (None, prefix, object()):
            with self.assertRaisesRegex(ValueError, "most recent"):
                self.chain.advance(self.tick, prev, self.submit)
        with self.assertRaisesRegex(ValueError, "most recent"):
            _Chain(self.config).advance(self.tick, out, self.submit)
        self.assertEqual(self.modes, ["prefix", "fill"])

    def test_fail_closed_after_partial_enqueue(self):
        def fail(*args):
            raise RuntimeError("failed launch")

        with self.assertRaisesRegex(RuntimeError, "failed launch"):
            self.chain.advance(self.prefix, None, fail)
        with self.assertRaisesRegex(RuntimeError, "discard"):
            self.chain.advance(self.prefix, None, self.submit)
        bad = SimpleNamespace(cache=SimpleNamespace(get_seq_length=lambda: 0))
        with self.assertRaisesRegex(RuntimeError, "did not advance"):
            _Chain(self.config).advance(self.prefix, None, lambda *_: bad)

    def test_shape_clock_and_capacity(self):
        for shape in [(1, 128), (2, 128, 312), (1, 64, 312), (1, 128, 8), (1, 128, 313)]:
            with self.assertRaises(ValueError):
                self.chain.advance(SimpleNamespace(shape=shape), None, self.submit)
        out = self.chain.advance(self.prefix, None, self.submit)
        with self.assertRaisesRegex(ValueError, "eight mel"):
            self.chain.advance(self.prefix, out, self.submit)
        self.chain.replays = REAL.max_position - 39
        with self.assertRaisesRegex(ValueError, "exhausted"):
            self.chain.advance(self.tick, out, self.submit)
        self.assertEqual(self.modes, ["prefix"])


class TraceTests(unittest.TestCase):
    def check(self, changes=""):
        # Adapt the existing *synthetic* export: H2D instead of decoder D2D,
        # no ID readback, and two audio-specific labels containing a run nonce.
        from tests.test_control_inventory import COPY, KERNEL, RUNTIME, fixture

        labels = [f"vox.audio.{'a' * 32}.{p}" for p in (1564, 1568)]
        with closing(sqlite3.connect(":memory:")) as db:
            fixture(db, "graph-layer")
            db.executescript(
                f"""
                UPDATE NVTX_EVENTS SET start=start-80 WHERE eventType=59;
                UPDATE NVTX_EVENTS SET text='{labels[0]}' WHERE start=20;
                UPDATE StringIds SET value='{labels[1]}' WHERE id=14;
                DELETE FROM {RUNTIME} WHERE correlationId IN (50,150);
                DELETE FROM {COPY} WHERE bytes=4;
                UPDATE {COPY} SET bytes=2048,copyKind=1,srcKind=1;
                UPDATE {KERNEL} SET demangledName=13;
                UPDATE DIAGNOSTIC_EVENT SET text='Number of CUDA events collected: 62.'
                    WHERE text LIKE 'Number of CUDA%';
                {changes}
            """
            )
            return audit(db, dict(status="PASS", trace_labels=labels, trace_final_encoder_rows=1572))

    def test_annotated_replay_counts_physical_kernels_not_launches(self):
        result = self.check()
        self.assertEqual((result["graph_launches"], result["kernel_nodes_per_replay"]), (2, 26))
        self.assertEqual(result["h2d_bytes_before_each_replay"], 2048)

    def test_reject_wrong_trace_or_extra_work(self):
        from bench.control_inventory import COPY, KERNEL, RUNTIME

        for sql in [
            "UPDATE NVTX_EVENTS SET text='other run' WHERE start=20;",
            f"UPDATE {RUNTIME} SET nameId=9 WHERE nameId=4;",
            f"UPDATE {KERNEL} SET graphId=NULL WHERE rowid=1;",
            f"UPDATE {KERNEL} SET graphNodeId=7 WHERE rowid=1;",
            f"UPDATE {KERNEL} SET correlationId=999 WHERE rowid=1;",
            f"UPDATE {COPY} SET bytes=1024;",
            f"INSERT INTO {KERNEL} SELECT * FROM {KERNEL} LIMIT 1;",
        ]:
            with self.subTest(sql=sql), self.assertRaises(ValueError):
                self.check(sql)


try:
    PINNED = version("transformers") == "5.27.1" and find_spec("torch") is not None
except PackageNotFoundError:
    PINNED = False


@unittest.skipUnless(PINNED, "optional CPU test needs torch and transformers==5.27.1")
class TinyAudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import VoxtralRealtimeConfig, VoxtralRealtimeForConditionalGeneration

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        small = dict(hidden_size=32, head_dim=8, num_attention_heads=4, intermediate_size=64)
        cfg = VoxtralRealtimeConfig(
            text_config=dict(**small, num_hidden_layers=1, num_key_value_heads=2, vocab_size=128),
            audio_config=dict(
                **small,
                num_hidden_layers=2,
                sliding_window=750,
                rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
            ),
        )
        cfg._attn_implementation = {"": "eager", "audio_config": "sdpa", "text_config": "eager"}
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2602)
            cls.model = VoxtralRealtimeForConditionalGeneration(cfg).to(torch.bfloat16).eval()

    def test_no_public_cpu_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            AudioGraph(self.model)

    def chain(self, seed, ticks, features=None):
        import torch

        state = _State(self.model)
        ptrs = addresses(state)
        # Synthetic setup is deliberately not the request's history. Poison
        # unused rows so any premature SDPA access propagates a nonfinite.
        for _ in range(4):
            state.forward()
        state.kv.fill_(float("nan"))
        gen = torch.Generator().manual_seed(seed)
        ref = None
        seen = 0
        for i in range(ticks + 1):
            x = features(i) if features else torch.randn(1, 128, 312 if not i else 8, generator=gen)
            seen += x.shape[-1] // 2
            ref = self.model.model.get_audio_features(
                input_features=x.to(torch.bfloat16),
                use_cache=True,
                return_dict=True,
                cache=ref.cache if ref else None,
                padding_cache=ref.padding_cache if ref else None,
            )
            if i == 0:
                out = state.prefix(x)
            else:
                state.features.copy_(x)
                out = state.forward()  # ordinary CPU ops, never pretend to replay
                state.seen += 4
            actual = _Output(out.pooler_output, out.last_hidden_state, state, state.padding)
            verify(actual, ref, seen)
            self.assertEqual(ptrs, addresses(state))
            yield actual, ref

    def test_interleaved_real_hf_sdpa_layers_and_full_ring(self):
        import torch

        with torch.inference_mode():
            self.assertEqual(self.model.model.audio_tower.config._attn_implementation, "sdpa")
            left = self.chain(812, 352)
            right = self.chain(213, 352)
            for tick, ((a, _), (b, _)) in enumerate(zip(left, right, strict=True)):
                self.assertTrue(set(addresses(a.cache)).isdisjoint(addresses(b.cache)))
            self.assertEqual(tick, 352)
            self.assertEqual(a.cache.seen, 1564)
            self.assertEqual(int(a.cache.slots[0]), 62)

    @unittest.skipUnless(os.getenv("VOX_TEST_AUDIO_GRAPH_PCM") == "1", "opt-in tokenizer + public PCM")
    def test_local_debug_pcm_over_four_delays(self):
        import numpy as np
        import torch
        from vox.assets import FILES, MODEL_DIR, cases, digest, verify_configs
        from vox.incremental import chunk
        from vox.online import configured_processor
        from vox.runtime import pcm

        verify_configs(MODEL_DIR)
        self.assertEqual(digest(MODEL_DIR / "tekken.json"), FILES["tekken.json"])
        source = np.resize(np.concatenate([pcm(p) for _, p in cases("debug")]), 364 * 1280)
        for delay in (6, 5, 4, 3):
            with torch.inference_mode(), self.subTest(delay=delay):
                proc = configured_processor(delay * 80)

                def features(i):
                    return chunk(proc, source, i - 1).input_features

                for i, (out, _) in enumerate(self.chain(2602, 352, features)):
                    self.assertEqual(out.cache.seen, 4 * (len(prompt(delay)) + i))

    def test_negative_controls(self):
        import torch

        with torch.inference_mode():
            out, ref = next(self.chain(11, 0))
            for name, tensor in [
                ("K layer 0", out.cache.kv[0, 0]),
                ("V layer 0", out.cache.kv[0, 1]),
                ("conv2", out.padding_cache.layers["conv2"].cache),
                ("adapter", out.pooler_output),
                ("encoder hidden", out.last_hidden_state),
                ("device position", out.cache.positions),
                ("ring order", out.cache.slots),
            ]:
                value = tensor[(0,) * tensor.ndim]
                old = value.clone()
                value.add_(1)
                with self.assertRaisesRegex(AssertionError, name):
                    verify(out, ref, 156)
                value.copy_(old)
            verify(out, ref, 156)


if __name__ == "__main__":
    unittest.main()
