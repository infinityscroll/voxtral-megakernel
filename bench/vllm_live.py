"""One paced Voxtral stream over vLLM's loopback WebSocket, not a local decoder arm."""

import argparse
from array import array
import asyncio
import base64
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic_ns as clock
from uuid import uuid4

from vox.assets import DATA, ROOT, RUN, FILES, digest, fetch, load, require_gpu, save
from vox.contract import MODEL, REV
from vox.live import Layout, RATE
from .live_replay import SPEC, describe, source
from .word_score import NS_PER_SAMPLE, score


CATALOG = ROOT / 'manifests/competitors.json'
PINS = load(CATALOG)
VLLM = PINS['sources']['vllm']
NATIVE = {f: PINS['checkpoint']['sha256'][f] for f in ('params.json', 'tekken.json', 'consolidated.safetensors')}
MODES = ('FULL_AND_PIECEWISE', 'FULL_DECODE_ONLY', 'PIECEWISE')
MAX_LEN = 16384
PACKET = 320
DEPTH = 256
LAYOUT = Layout(480)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_native(directory, *, download=False):
    """No remote loading by the server. Never look up an unpinned checkpoint."""
    require(PINS['contract']['model'] == MODEL and PINS['contract']['revision'] == REV
            and PINS['contract']['delay_ms'] == 480 and VLLM['tag'] == 'v0.36.0'
            and all(NATIVE[f] == FILES[f] for f in ('tekken.json', 'params.json')), 'competitor pins drifted')
    if download:
        for name, expected in NATIVE.items():
            fetch(f'https://huggingface.co/{MODEL}/resolve/{REV}/{name}', directory / name, expected)
    require({p.name for p in directory.iterdir() if not p.name.startswith('.')} == set(NATIVE),
            'use a dedicated Mistral directory with exactly params.json, tekken.json and consolidated.safetensors')
    if not download:  # fetch() already verifies each file, including cache hits.
        for name, expected in NATIVE.items():
            require(digest(directory / name) == expected, f'wrong native model: {name}')


def server_args(record):
    require(record['graph_request'] in MODES and record['performance_mode'] in ('interactivity', 'balanced'),
            'unsupported graph or performance mode')
    require(type(record['port']) is int and 1 <= record['port'] <= 65535, 'invalid loopback port')
    return [
        'serve', record['model_dir'], '--host', '127.0.0.1', '--port', str(record['port']),
        '--served-model-name', record['alias'], '--config-format', 'mistral', '--load-format', 'mistral',
        '--tokenizer-mode', 'mistral', '--dtype', 'bfloat16', '--kv-cache-dtype', 'auto',
        '--max-model-len', str(MAX_LEN), '--max-num-seqs', '1', '--no-enable-prefix-caching',
        # Do not allocate a fraction of a 96 GiB development card for one speaker.
        '--kv-cache-memory-bytes', str(8 * 2**30), '--max-num-batched-tokens', '2048',
        '--performance-mode', record['performance_mode'], '--compilation-config',
        json.dumps({'cudagraph_mode': record['graph_request']}),
    ] + (['--cudagraph-metrics'] if record['metrics'] else []) + (
        ['--profiler-config', '{"profiler":"cuda"}'] if record.get('trace') else [])


def serve(args):
    start = clock()
    verify_native(args.model_dir)
    versions = {k: metadata.version(k) for k in ('vllm', 'mistral-common', 'transformers', 'torch', 'websockets')}
    require(versions['vllm'] == '0.36.0' and versions['mistral-common'] == '1.13.1'
            and versions['transformers'] == '5.27.1' and versions['torch'].split('+')[0] == '2.14.0'
            and versions['websockets'] == '16.0', 'unexpected server versions; use vllm-live.sh install')
    dist = metadata.distribution('vllm')
    for name, expected in VLLM['source_sha256'].items():
        if name.startswith('vllm/'):
            require(digest(dist.locate_file(name)) == expected, f'vLLM source mismatch: {name}')
    device = require_gpu()
    executable = Path(sys.executable).with_name('vllm')
    record = dict(
        schema='vox.vllm.launch.1', device=device, versions=versions, model=MODEL, model_revision=REV,
        hardware_role='development' if 'PRO 6000' in device else 'desktop',
        model_dir=str(args.model_dir.resolve()), model_sha256=NATIVE, vllm_revision=VLLM['revision'],
        wheel_pin_sha256=VLLM['distribution']['sha256'], script_sha256=digest(ROOT / 'scripts/vllm-live.sh'),
        catalog_sha256=digest(CATALOG), launcher_sha256=digest(__file__), executable_sha256=digest(executable),
        alias=f'voxtral-rt-{REV[:12]}-{uuid4().hex}', port=args.port, graph_request=args.graph_mode,
        performance_mode=args.performance_mode, metrics=args.metrics, trace=args.trace, preflight_ms=(clock() - start) / 1e6,
        native_libraries={p.name: digest(p) for p in sorted(dist.locate_file('vllm').glob('_C*.so'))},
    )
    record['argv'] = server_args(record)
    args.server_record.parent.mkdir(parents=True, exist_ok=True)
    with args.server_record.open('x') as f:
        json.dump(record, f, indent=2)
    print(f'Launch requested: {args.server_record} (not proof of readiness or graph replay)', flush=True)
    os.execv(executable, [str(executable), *record['argv']])


def check_launch(s):
    require(s['schema'] == 'vox.vllm.launch.1' and s['model'] == MODEL and s['model_revision'] == REV
            and s['model_sha256'] == NATIVE and s['versions']['vllm'] == '0.36.0'
            and s['vllm_revision'] == VLLM['revision'] and s['catalog_sha256'] == digest(CATALOG)
            and s['wheel_pin_sha256'] == VLLM['distribution']['sha256']
            and s['script_sha256'] == digest(ROOT / 'scripts/vllm-live.sh')
            and s['launcher_sha256'] == digest(__file__) and s['alias'].startswith(f'voxtral-rt-{REV[:12]}-')
            and s['argv'] == server_args(s), 'stale or mismatched vLLM launch record')


def pcm16(pcm):
    """Exact inverse of the server's float32(s16) / 32768. Never clip or dither."""
    view = memoryview(pcm)
    require(sys.byteorder == 'little' and view.format == 'f' and view.ndim == 1 and view.c_contiguous,
            'expected contiguous mono float32 LE')
    require(0 < len(view) <= PACKET, 'invalid packet length')
    values = array('h')
    for x in view:
        y = x * 32768
        require(-32768 <= y <= 32767 and y.is_integer(), 'input cannot round-trip as PCM16')
        values.append(int(y))
    decoded = array('f', (x / 32768 for x in values)).tobytes()
    require(decoded == view.cast('B').tobytes(), 'PCM16 round-trip changed input bytes')
    return values.tobytes(), decoded


def new_run(round_eof, show=False):
    return dict(
        schema='vox.vllm.websocket.1', clock='paced', mode='vllm-websocket', boundary='loopback WebSocket',
        commit_policy='whitespace-or-done', index_unit='WebSocket delta, not decoder decision',
        audio_samples_unit='real samples sent at receipt, not server acknowledgement', delay_ms=480,
        protocol=digest(SPEC), status='INCOMPLETE', complete=False, sent_samples=0, dropped_samples=None,
        packet_samples=PACKET, queue_capacity=DEPTH, round_eof=round_eof, eof_padding_samples=0,
        # Realtime 0.36.0 has no token IDs, sample ACKs, graph IDs or effective per-batch mode.
        effective_graph_mode=None, graph_ids=None, graph_replay_verified=False, token_ids=None,
        server_consumed_samples=None, tick_deadlines=None, printing=show,
        events=[], deltas=[], packets=[],
    )


class Receipts:
    """Append-only deltas aren't words. A separator or confirmed EOF closes the open suffix."""

    def __init__(self, run):
        self.r = run
        self.tail = ''

    def emit(self, kind, text, index):
        r = self.r
        now = clock()
        r['events'].append(dict(kind=kind, text=text, index=index, received_ns=now,
                                audio_samples=r['sent_samples'], draining='eof_ns' in r))
        if r['printing']:
            print(f"{(now-r['origin_ns'])/1e6:10.2f} ms  {kind:7} {text!r}", flush=True)

    def accept(self, message, now):
        r = self.r
        index = len(r['deltas'])
        if message['type'] == 'transcription.delta':
            delta = message.get('delta')
            require(isinstance(delta, str) and r['sent_samples'] > 0, 'invalid delta or text before audio')
            delta.encode('utf-8', errors='strict')
            r['deltas'].append(dict(text=delta, received_ns=now, sent_samples=r['sent_samples']))
            if delta:
                self.tail += delta
                cut = next((i + 1 for i in range(len(self.tail) - 1, -1, -1) if self.tail[i].isspace()), 0)
                if self.tail[:cut].strip():
                    self.emit('commit', self.tail[:cut], index)
                    self.tail = self.tail[cut:]
                if self.tail.strip():
                    self.emit('partial', self.tail, index)
            return False
        require(message['type'] == 'transcription.done', 'unexpected realtime event')
        r['done_ns'] = now
        require('final_commit_ns' in r and r['sent_samples'] == r['samples'], 'done before final input commit')
        text = message.get('text')
        require(isinstance(text, str), 'missing final text')
        r['wire_text'] = text
        require(text == ''.join(d['text'] for d in r['deltas']), 'final text differs from deltas')
        usage = message.get('usage')
        if usage is not None:
            keys = ('prompt_tokens', 'completion_tokens', 'total_tokens')
            require(isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0 for k in keys)
                    and usage['prompt_tokens'] + usage['completion_tokens'] == usage['total_tokens'],
                    'inconsistent server usage')
            r['usage'] = {k: usage[k] for k in keys}
        if self.tail.strip():
            self.emit('commit', self.tail, index)
        r['final_text'] = text.strip()
        self.emit('final', r['final_text'], index)
        r['final_ns'] = r['events'][-1]['received_ns']
        require(''.join(e['text'] for e in r['events'] if e['kind'] == 'commit').strip() == r['final_text'],
                'committed text differs from final')
        return True


async def send(ws, timeout, kind, **kwargs):
    try:
        await asyncio.wait_for(ws.send(json.dumps(dict(type=kind, **kwargs))), timeout)
    except TimeoutError as exc:
        raise TimeoutError(f'sending {kind}') from exc


async def receive(ws, timeout):
    try:
        payload = await asyncio.wait_for(ws.recv(), timeout)
    except TimeoutError as exc:
        raise TimeoutError('waiting for vLLM event') from exc
    now = clock()
    require(isinstance(payload, str), 'expected a WebSocket text message')
    message = json.loads(payload)
    require(isinstance(message, dict) and isinstance(message.get('type'), str), 'invalid event envelope')
    if message['type'] == 'error':
        raise RuntimeError(f"vLLM {message.get('code')}: {str(message.get('error'))[:500]}")
    return message, now


async def transmit(ws, timeout, packets, r):
    decoded, wire = hashlib.sha256(), hashlib.sha256()
    while True:
        item = await asyncio.to_thread(next, packets, None)
        dequeued = clock()
        require(item is not None, 'lost sender completion')
        if item[0] == 'end':
            _, total, sent, dropped, expected = item
            r.update(dropped_samples=dropped, pcm_f32le_sha256=expected,
                     decoded_f32le_sha256=decoded.hexdigest(), pcm_s16le_sha256=wire.hexdigest())
            require(not dropped and total == sent == r['sent_samples'] == r['samples'], 'missing or dropped input')
            require(expected == decoded.hexdigest(), 'wire PCM differs from sender')
            break
        label, offset, due, ready, pcm = item
        if offset != r['sent_samples']:
            r['gap_samples'] = offset - r['sent_samples']
            raise ValueError('gap or overlapping input packet')
        end = offset + len(pcm)
        require(label == 'pcm' and end == min(offset + PACKET, r['samples']) and 0 < len(pcm) <= PACKET,
                'wrong packet geometry')
        require(due == r['origin_ns'] + end * NS_PER_SAMPLE and due <= ready <= dequeued,
                'early or incorrectly scheduled PCM')
        raw, floats = pcm16(pcm)
        row = dict(end_sample=end, due_ns=due, ready_ns=ready, dequeued_ns=dequeued, send_ns=clock())
        r['packets'].append(row)
        await send(ws, timeout, 'input_audio_buffer.append', audio=base64.b64encode(raw).decode('ascii'))
        row['sent_ns'] = clock()
        r['sent_samples'] = end
        decoded.update(floats)
        wire.update(raw)
    r['eof_ns'] = clock()
    pad = (-total % 1280) if r['round_eof'] else 0
    if pad:
        await send(ws, timeout, 'input_audio_buffer.append', audio=base64.b64encode(bytes(pad * 2)).decode('ascii'))
        r.update(eof_padding_samples=pad, padding_sent_ns=clock())
    r['final_commit_ns'] = clock()
    await send(ws, timeout, 'input_audio_buffer.commit', final=True)
    r['final_commit_sent_ns'] = clock()


async def exchange(ws, r, audio_source, alias, timeout):
    greeting, r['session_created_ns'] = await receive(ws, timeout)
    require(greeting['type'] == 'session.created' and isinstance(greeting.get('id'), str)
            and greeting['id'], 'missing session.created or session id')
    r['session_id'] = greeting['id']  # Connection correlation only; not an engine request or graph ID.
    await send(ws, timeout, 'session.update', model=alias)
    await send(ws, timeout, 'input_audio_buffer.commit')
    r['start_commit_sent_ns'] = clock()
    sink = Receipts(r)

    async def listen():
        while True:
            message, received = await receive(ws, timeout)
            if sink.accept(message, received):
                return

    # Only start the independent producer after WebSocket setup, never on text feedback.
    with audio_source as packets:
        start = await asyncio.to_thread(next, packets, None)
        require(start and start[0] == 'start' and start[2] == r['samples'], 'wrong sender length')
        r['origin_ns'] = start[1]
        tasks = [asyncio.create_task(listen()), asyncio.create_task(transmit(ws, timeout, packets, r))]
        try:
            async with asyncio.timeout(r['samples'] / RATE + 2 * timeout):
                await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


async def transport(path, r, launch, timeout):
    from websockets.asyncio.client import connect

    uri = f"ws://127.0.0.1:{launch['port']}/v1/realtime"
    r.update(uri=uri, connect_ns=clock())
    async with connect(uri, host='127.0.0.1', port=launch['port'], proxy=None, compression=None,
                       open_timeout=timeout, close_timeout=timeout) as ws:
        await exchange(ws, r, source(path, packet_size=PACKET, depth=DEPTH), launch['alias'], timeout)


def summarize(r):
    origin = r['origin_ns']
    end = origin + r['samples'] * NS_PER_SAMPLE
    first = {}
    for e in r['events']:
        if e['text'].strip():
            first.setdefault(e['kind'], (e['received_ns'] - origin) / 1e6)
    return dict(
        first_partial_ms=first.get('partial'), first_commit_ms=first.get('commit'),
        commits_before_scheduled_eof=sum(e['kind'] == 'commit' and e['received_ns'] < end for e in r['events']),
        visible_deltas_before_last_send=sum(bool(d['text'].strip()) and d['received_ns'] < r['packets'][-1]['sent_ns']
                                           for d in r['deltas']),
        finalization_ms=(r['final_ns'] - end) / 1e6, wire_deltas=len(r['deltas']),
        queue_ms=describe([(p['dequeued_ns'] - p['ready_ns']) / 1e6 for p in r['packets']]),
        source_jitter_ms=describe([(p['ready_ns'] - p['due_ns']) / 1e6 for p in r['packets']]),
        due_to_sent_ms=describe([(p['sent_ns'] - p['due_ns']) / 1e6 for p in r['packets']]),
        sends_over_20ms=sum(p['sent_ns'] - p['due_ns'] > 20_000_000 for p in r['packets']),
    )


def verify_input(run, audio, reference, local_run):
    # Post-timer: the live producer only reads released samples. Check registered files by name.
    run['file_sha256'] = digest(audio)
    if reference:
        run['reference_sha256'] = digest(reference)
    from .live_corpus import frozen
    for case in frozen()['clips']:
        if audio.name == case['file']:
            require(case['samples'] == run['samples'] and case['wav_sha256'] == run['file_sha256']
                    and case['pcm_f32le_sha256'] == run['pcm_f32le_sha256'], 'live corpus PCM mismatch')
            if reference:
                require(case['reference_sha256'] == run['reference_sha256'], 'wrong live corpus alignment')
            run.update(clip_id=case['id'], corpus_group=case['group'])
    if local_run:
        local = load(local_run)
        require(local['clock'] == 'paced' and local['status'] == 'COMPLETE' and local['complete'] is True
                and local['samples'] == run['samples'] and local['delay_ms'] == run['delay_ms']
                and local['protocol'] == run['protocol'] and local['model_revision'] == REV
                and local['pcm_f32le_sha256'] == run['pcm_f32le_sha256'], 'local run PCM, model or delay mismatch')
        if reference and 'reference_sha256' in local:
            require(local['reference_sha256'] == run['reference_sha256'], 'local alignment mismatch')
        run['pcm_peer_sha256'] = digest(local_run)


def replay(args):
    r = new_run(args.round_eof, args.show)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(r, f)  # Interrupted processes leave INCOMPLETE, never a false success.
    try:
        import soundfile as sf

        require(math.isfinite(args.timeout) and 0 < args.timeout <= 300, 'invalid timeout')
        launch = load(args.server_record)
        check_launch(launch)
        info = sf.info(args.audio)
        require(info.channels == 1 and info.samplerate == RATE and info.subtype == 'PCM_16' and info.frames > 0,
                'require nonempty mono PCM16 at 16000 Hz (WAV or FLAC)')
        require(LAYOUT.prefix - 1 + LAYOUT.decisions(info.frames) < MAX_LEN, 'would reach vLLM max_model_len')
        r.update(samples=info.frames, audio=args.audio.name, server=launch, server_sha256=digest(args.server_record),
                 client_sha256=digest(__file__), timeout_s=args.timeout, websockets=metadata.version('websockets'),
                 soundfile=sf.__version__)
        asyncio.run(transport(args.audio, r, launch, args.timeout))
        r['summary'] = summarize(r)
        verify_input(r, args.audio, args.reference, args.local_run)
        if args.reference:
            r['score'] = score(load(args.reference), r['events'], r['origin_ns'], r['final_text'], r['samples'])
            require(r['score']['complete'] and not r['score']['early_receipts'], 'invalid delivery evidence')
            r['summary'].update(wer=r['score']['wer'], coverage=r['score']['coverage'],
                                word_latency_ms=r['score']['latency_ms'], missing_words=r['score']['missing_words'])
        r.update(status='COMPLETE', complete=True)
    except BaseException as exc:
        r.update(status='FAIL', failure=f'{type(exc).__name__}: {exc}', failed_ns=clock())
        raise
    finally:
        if 'samples' in r:
            r['unsent_samples'] = r['samples'] - r['sent_samples']
        save(args.out, r)
    print(json.dumps(r['summary'], allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    model = commands.add_parser('prepare-model', help='fetch only the pinned native Mistral files')
    server = commands.add_parser('serve', help='verify the native model and exec the loopback-only server')
    client = commands.add_parser('replay', help='send one paced PCM16 file; concurrent text receipt')
    for p in (model, server):
        p.add_argument('--model-dir', type=Path, default=Path(os.environ.get('VOX_VLLM_MODEL', DATA / 'vllm-native')))
    for p in (server, client):
        p.add_argument('--server-record', type=Path, default=RUN / 'vllm-server.json')
    server.add_argument('--port', type=int, default=8000)
    server.add_argument('--graph-mode', choices=MODES, default=MODES[0])
    server.add_argument('--performance-mode', choices=('interactivity', 'balanced'), default='interactivity')
    server.add_argument('--trace', action='store_true', help='enable loopback-only worker CUDA profiler control; diagnostic only')
    server.add_argument('--metrics', action='store_true', help='diagnostic only: log vLLM CUDA graph metrics')
    client.add_argument('--audio', type=Path, required=True)
    client.add_argument('--out', type=Path, required=True)
    client.add_argument('--reference', type=Path, help='word/end_sample array for bench.word_score')
    client.add_argument('--local-run', type=Path, help='require a matching paced local PCM digest, sample count and delay')
    client.add_argument('--timeout', type=float, default=30, help='seconds per WebSocket operation')
    client.add_argument('--round-eof', action='store_true', help='append zeros up to the next 1280-sample boundary after EOF')
    client.add_argument('--show', action='store_true', help='print live client events (not for timed runs)')
    args = parser.parse_args()
    if args.command == 'serve':
        serve(args)
    elif args.command == 'prepare-model':
        verify_native(args.model_dir, download=True)
        print(f'Verified {MODEL}@{REV} in {args.model_dir}')
    else:
        replay(args)


if __name__ == '__main__':
    main()
