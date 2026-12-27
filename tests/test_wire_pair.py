"""Transport and timing invariants only. Test doubles never enter measured visits."""

from array import array
import base64
from collections import Counter
import json
from types import SimpleNamespace
import unittest

from bench import wire_pair as p
from vox.live import Session


class Fake:
    def step(self, samples, i):
        return [42, p.WORD, 43, 44][i] if i < 4 else p.STREAM_PAD

    def piece(self, i):
        return {42: b" Hi", 43: b" \xc3", 44: b"\xa9"}[i]

    def reset(self):
        pass

    def close(self):
        pass


class Wire(unittest.TestCase):
    def test_rounds_and_paired_order(self):
        v = p.visits()
        self.assertEqual(Counter(v), {p.VLLM: 4, p.NATIVE: 4})
        self.assertEqual(Counter(v[::2]), {p.VLLM: 2, p.NATIVE: 2})
        rows = [{"id": str(i)} for i in range(27)]
        for i in range(4):
            self.assertNotEqual(v[2 * i], v[2 * i + 1])
            self.assertEqual(p.ordered(rows, 2 * i), p.ordered(rows[::-1], 2 * i + 1))

    def test_no_marker_special_treatment_and_reset(self):
        def create(**kw):
            return Session(Fake(), **kw)

        s = p.NativeServer(SimpleNamespace(create_streaming_session=create), "test")
        packet = base64.b64encode(array("h", [1] * 320).tobytes()).decode()
        for total in (40, 44):
            inp = iter(
                [
                    dict(type="session.update", model="test"),
                    dict(type="input_audio_buffer.commit"),
                    *[dict(type="input_audio_buffer.append", audio=packet)] * total,
                    dict(type="input_audio_buffer.commit", final=True),
                ]
            )
            out = []
            ws = SimpleNamespace(
                request=SimpleNamespace(path="/v1/realtime"),
                recv=lambda timeout: json.dumps(next(inp)),
                send=lambda data: out.append(json.loads(data)),
            )
            s(ws)
            self.assertEqual(out[1]["delta"], " Hi")
            self.assertEqual(out[2]["delta"], "")
            self.assertEqual(out[4]["delta"], "é")
            self.assertEqual(out[-1]["text"], " Hi é")
            self.assertEqual(out[-1]["usage"]["completion_tokens"], total // 4 + 10)
            self.assertEqual(len(out), total // 4 + 12)

    def test_clock_rejects_missing_blank_and_early_receipt(self):
        layout = p.Layout(480)
        n = 16000
        size = layout.decisions(n)
        ends = [min(n, ((layout.bounds(i)[1] + 319) // 320) * 320) for i in range(size)]
        rows = [dict(received_ns=end * 62500 + 100, sent_samples=end) for end in ends]
        data = dict(
            status="COMPLETE",
            complete=True,
            samples=n,
            round_eof=True,
            sent_samples=n,
            pcm_f32le_sha256="hash",
            decoded_f32le_sha256="hash",
            dropped_samples=0,
            eof_padding_samples=(-n) % 1280,
            origin_ns=0,
            final_ns=n * 62500 + 1_000_000,
            packets=[],
            deltas=rows,
            usage=dict(prompt_tokens=39, completion_tokens=size, total_tokens=39 + size),
        )
        for i in range(1, 51):
            due = i * 20_000_000
            data["packets"].append(
                dict(
                    end_sample=i * 320,
                    due_ns=due,
                    ready_ns=due,
                    dequeued_ns=due,
                    send_ns=due,
                    sent_ns=due,
                )
            )
        self.assertTrue(p.ordinal(data))
        with self.assertRaises(ValueError):
            p.ordinal(dict(data, deltas=rows[:-1]))
        rows[0]["received_ns"] = 1
        with self.assertRaises(ValueError):
            p.ordinal(data)
