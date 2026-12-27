"""CPU-only protocol checks: no vLLM, networking, NumPy, soundfile, model or CUDA required."""

from array import array
import asyncio
import base64
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import vllm_live as live
from bench.word_score import score


def fixture(samples=641):
    data = array('f', ((i % 101 - 50) / 32768 for i in range(samples)))
    origin = live.clock() - 1_000_000_000
    packets = [('start', origin, samples)]
    for offset in range(0, samples, 320):
        piece = data[offset:offset + 320]
        due = origin + (offset + len(piece)) * 62500
        packets.append(('pcm', offset, due, due + 1, piece))
    packets.append(('end', samples, samples, 0, sha256(data.tobytes()).hexdigest()))
    return data, packets


class Socket:
    """In-memory vLLM peer. The third send waits for a concurrent delta read."""

    def __init__(self, finish='ok'):
        self.finish = finish
        self.incoming = asyncio.Queue()
        self.read_delta = asyncio.Event()
        self.frames = []
        self.emit(type='session.created', id='test')

    def emit(self, **message):
        self.incoming.put_nowait(json.dumps(message))

    async def recv(self):
        msg = await self.incoming.get()
        if 'transcription.delta' in msg:
            self.read_delta.set()
        return msg

    async def send(self, payload):
        message = json.loads(payload)
        self.frames.append(message)
        if message['type'] == 'input_audio_buffer.append':
            if self.finish == 'stall':
                await asyncio.Event().wait()
            if len(self.frames) == 4:
                if self.finish == 'early':
                    self.emit(type='transcription.done', text='')
                elif self.finish == 'error':
                    self.emit(type='error', code='processing_error', error='rejected')
                else:
                    for text in ('Hé', '', 'llo', ' wo', 'rld!'):
                        self.emit(type='transcription.delta', delta=text)
            if len(self.frames) == 5:
                await self.read_delta.wait()
        elif message.get('final') and self.finish != 'timeout':
            usage = dict(prompt_tokens=39, completion_tokens=5, total_tokens=7 if self.finish == 'badcount' else 44)
            self.emit(type='transcription.done', text='wrong' if self.finish == 'mismatch' else 'Héllo world!', usage=usage)


def record():
    s = dict(schema='vox.vllm.launch.1', model=live.MODEL, model_revision=live.REV, model_sha256=live.NATIVE,
             vllm_revision=live.VLLM['revision'], catalog_sha256=live.digest(live.CATALOG),
             launcher_sha256=live.digest(live.__file__), versions={'vllm': '0.36.0'},
             wheel_pin_sha256=live.VLLM['distribution']['sha256'], script_sha256=live.digest(live.ROOT / 'scripts/vllm-live.sh'),
             alias=f'voxtral-rt-{live.REV[:12]}-mock', model_dir='/fixture', port=8123,
             graph_request=live.MODES[0], performance_mode='interactivity', metrics=False)
    s['argv'] = live.server_args(s)
    return s


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def trial(self, ws, packets, *, rounded=False, timeout=1):
        r = live.new_run(rounded)
        r['samples'] = packets[0][2]
        await live.exchange(ws, r, nullcontext(iter(packets)), 'test-model', timeout)
        return r

    async def test_paced_pcm_and_endpoint_rounding_are_distinct(self):
        data, packets = fixture()
        for rounded in (False, True):
            ws = Socket()
            r = await self.trial(ws, packets, rounded=rounded)
            self.assertEqual(ws.frames[:2], [{'type': 'session.update', 'model': 'test-model'},
                                            {'type': 'input_audio_buffer.commit'}])
            self.assertEqual(ws.frames[-1], {'type': 'input_audio_buffer.commit', 'final': True})
            uploaded = [base64.b64decode(x['audio'], validate=True) for x in ws.frames[2:-1]]
            self.assertEqual([len(x) for x in uploaded], [640, 640, 2] + ([1278] if rounded else []))
            self.assertEqual(b''.join(uploaded[:3]), b''.join(struct.pack('<h', int(x * 32768)) for x in data))
            if rounded:
                self.assertEqual(uploaded[-1], bytes(1278))
                self.assertLessEqual(r['eof_ns'], r['padding_sent_ns'])
            self.assertEqual(r['eof_padding_samples'], 639 if rounded else 0)
            self.assertEqual(r['sent_samples'], len(data))
            self.assertEqual(r['decoded_f32le_sha256'], packets[-1][-1])
            self.assertEqual(r['pcm_f32le_sha256'], r['decoded_f32le_sha256'])
            self.assertEqual([p['due_ns'] - r['origin_ns'] for p in r['packets']], [20000000, 40000000, 40062500])
            self.assertEqual(len(r['deltas']), 5)
            self.assertEqual(r['session_id'], 'test')
            self.assertFalse(r['graph_replay_verified'])
            for key in ('tick_deadlines', 'effective_graph_mode', 'graph_ids', 'token_ids'):
                self.assertIsNone(r[key])
            self.assertNotIn('id_ns', r['events'][0])
            self.assertEqual(r['final_text'], 'Héllo world!')
            self.assertEqual(r['events'][-1]['kind'], 'final')
            self.assertEqual(r['events'][-1]['audio_samples'], len(data))
            self.assertEqual(''.join(x['text'] for x in r['events'] if x['kind'] == 'commit'), 'Héllo world!')
            self.assertTrue(ws.read_delta.is_set())
            result = score([{'word': 'Héllo', 'end_sample': 120}, {'word': 'world', 'end_sample': 555}],
                           r['events'], r['origin_ns'], r['final_text'], len(data))
            self.assertTrue(result['complete'])
            self.assertEqual((result['revisions'], result['early_receipts'], result['matches']), (0, 0, 2))

    async def test_wrong_clock_gap_and_missing_input(self):
        for kind in ('early', 'wrong_due', 'gap', 'short', 'loss', 'digest', 'missing_end'):
            _, messages = fixture()
            first = list(messages[1])
            if kind == 'early':
                first[3] = first[2] - 1
            elif kind == 'wrong_due':
                first[2] -= 1
            elif kind == 'gap':
                first[1] += 1
            elif kind == 'short':
                first[4] = first[4][:-1]
            elif kind == 'loss':
                messages[-1] = ('end', 641, 640, 1, messages[-1][-1])
            elif kind == 'digest':
                messages[-1] = ('end', 641, 641, 0, '0' * 64)
            else:
                messages.pop()
            messages[1] = tuple(first)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                await self.trial(Socket(), messages)

    async def test_protocol_errors_and_timeouts_cancel_the_peer(self):
        _, packets = fixture()
        for case, expected in [('mismatch', ValueError), ('early', ValueError), ('error', RuntimeError),
                               ('badcount', ValueError), ('stall', TimeoutError), ('timeout', TimeoutError)]:
            with self.subTest(case=case), self.assertRaises(expected):
                await self.trial(Socket(case), packets, timeout=0.1 if expected is TimeoutError else 1)
        ws = Socket()
        ws.incoming.get_nowait()
        ws.emit(type='transcription.delta', delta='bad handshake')
        with self.assertRaisesRegex(ValueError, 'session.created'):
            await self.trial(ws, packets)
        self.assertFalse(ws.frames)


class Controls(unittest.TestCase):
    def test_exact_conversion_not_scaling_by_32767_or_clipping(self):
        data = array('f', [-1., -1 / 32768, 0., 1 / 32768, 32767 / 32768])
        audio, decoded = live.pcm16(data)
        self.assertEqual(audio, struct.pack('<5h', -32768, -1, 0, 1, 32767))
        self.assertEqual(decoded, data.tobytes())
        for bad in ([], [0.1], [-0.0], [1.], [-1.001], [float('nan')], [float('inf')], [0.] * 321):
            with self.assertRaises(ValueError):
                live.pcm16(array('f', bad))

    def test_whitespace_commit_is_not_a_delta_or_hidden_token(self):
        r = live.new_run(False)
        r.update(samples=200, sent_samples=200, origin_ns=live.clock() - 100_000_000)
        sink = live.Receipts(r)
        for part in ('hel', 'lo', ',', '你', '好'):
            sink.accept({'type': 'transcription.delta', 'delta': part}, live.clock())
            self.assertTrue(all(e['kind'] == 'partial' for e in r['events']))
        sink.accept({'type': 'transcription.delta', 'delta': ' world\npar'}, live.clock())
        self.assertEqual([e['text'] for e in r['events'] if e['kind'] == 'commit'], ['hello,你好 world\n'])
        self.assertEqual(r['events'][-1]['text'], 'par')
        r.update(eof_ns=live.clock(), final_commit_ns=live.clock())
        self.assertTrue(sink.accept({'type': 'transcription.done', 'text': 'hello,你好 world\npar'}, live.clock()))
        self.assertEqual(r['events'][-2]['text'], 'par')
        self.assertTrue(r['events'][-2]['draining'])

    def test_launch_record_rejects_mislabelled_server(self):
        s = record()
        live.check_launch(s)
        self.assertEqual(s['argv'][s['argv'].index('--host') + 1], '127.0.0.1')
        self.assertNotIn('--enforce-eager', s['argv'])
        self.assertNotIn('--profiler-config', s['argv'])
        self.assertIn('--profiler-config', live.server_args(dict(s,trace=True)))
        self.assertEqual(s['argv'][s['argv'].index('--kv-cache-memory-bytes') + 1], str(8*2**30))
        for mode in live.MODES:
            updated = dict(s, graph_request=mode, metrics=True)
            cmd = live.server_args(updated)
            self.assertIn('--cudagraph-metrics', cmd)
            self.assertEqual(json.loads(cmd[cmd.index('--compilation-config') + 1]), {'cudagraph_mode': mode})
        for key, value in (('port', 0), ('model_revision', 'wrong'), ('versions', {'vllm': '0.29.0'}),
                           ('model_sha256', {}), ('graph_request', 'FULL'), ('metrics', True), ('argv', [])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                live.check_launch(dict(s, **{key: value}))

    def test_same_pcm_requires_exact_digest_and_matching_paced_peer(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            audio, peer = root / 'clip.wav', root / 'local.json'
            audio.write_bytes(b'mock container')
            r = live.new_run(False)
            r.update(samples=640, pcm_f32le_sha256='a' * 64)
            ok = dict(clock='paced', complete=True, status='COMPLETE', protocol=r['protocol'], model_revision=live.REV,
                      delay_ms=480, samples=640, pcm_f32le_sha256='a' * 64)
            live.save(peer, ok)
            live.verify_input(r, audio, None, peer)
            self.assertEqual(r['pcm_peer_sha256'], live.digest(peer))
            for key, value in [('clock', 'burst'), ('complete', False), ('status', 'FAIL'), ('model_revision', 'wrong'),
                               ('delay_ms', 240), ('samples', 639), ('pcm_f32le_sha256', 'b' * 64)]:
                live.save(peer, dict(ok, **{key: value}))
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'mismatch'):
                    live.verify_input(r, audio, None, peer)

    def test_native_versus_hf_weight_files(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            for name in live.NATIVE:
                (directory / name).touch()
            with self.assertRaisesRegex(ValueError, 'wrong native model'):
                live.verify_native(directory)
            (directory / 'model.safetensors').touch()
            with self.assertRaisesRegex(ValueError, 'dedicated Mistral directory'):
                live.verify_native(directory)

    def test_transport_errors_persist_and_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            args = SimpleNamespace(show=False, round_eof=False, timeout=1, audio=root / 'fixture.wav',
                                   server_record=root / 'server.json', out=root / 'result.json')
            live.save(args.server_record, record())
            sf = SimpleNamespace(__version__='mock', info=lambda path: SimpleNamespace(
                channels=1, samplerate=16000, subtype='PCM_16', frames=641))
            with patch.dict('sys.modules', {'soundfile': sf}), patch.object(live.metadata, 'version', return_value='mock'), \
                 patch.object(live, 'transport', side_effect=TimeoutError('synthetic timeout')):
                with self.assertRaises(TimeoutError):
                    live.replay(args)
            failed = live.load(args.out)
            self.assertEqual((failed['status'], failed['complete'], failed['unsent_samples']), ('FAIL', False, 641))
            self.assertIn('TimeoutError', failed['failure'])
            with self.assertRaises(FileExistsError):
                live.replay(args)
            self.assertEqual(live.load(args.out), failed)
