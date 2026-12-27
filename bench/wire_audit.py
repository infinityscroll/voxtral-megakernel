"""Read-only, post-collection checks for vox.wire.1. No audio, model or server access."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import re

from . import wire_pair as pair, word_score
from .evidence import require
from .wire_pair import NATIVE, VLLM, digest, speakers, wire

SPEC = '5291dbc0d025e36f137abbfae7f7ea200537d1cc75199f5801728e12ac71426e'
WARM = dict(id='174-84280-0009', samples=49600,
            pcm_f32le_sha256='3cb0969c9a99f0124d8f9a7eacfaedbc3ed641dfbffc29a176e039caa680d086')


def read(path):
    def unique(items):
        obj = dict(items)
        require(len(obj) == len(items), f'duplicate field: {path}')
        return obj

    raw = path.read_bytes()
    if path.suffix == '.gz':
        raw = gzip.decompress(raw)
    data = json.loads(raw, object_pairs_hook=unique)
    json.dumps(data, allow_nan=False)
    return data


def same(actual, expected, label):
    # Unlike Python ==, reject e.g. true in place of integer 1.
    require(json.dumps(actual, sort_keys=True, allow_nan=False) ==
            json.dumps(expected, sort_keys=True, allow_nan=False), label)


def chain(*times):
    require(all(type(t) is int and t > 0 for t in times) and list(times) == sorted(times),
            'bad or reversed clock')


class Replay(wire.Receipts):
    """Replay the exact commit policy, substituting recorded client timestamps for clock()."""

    def __init__(self, r):
        super().__init__(dict(samples=r['samples'], events=[], deltas=[], final_commit_ns=r['final_commit_ns']))
        self.events = iter(r['events'])
        self.eof = r['eof_ns']

    def emit(self, kind, text, index):
        e = next(self.events, None)
        require(e is not None, 'missing client event')
        now = e['received_ns']
        chain(self.last, now)
        require(bisect_right(self.sent, now) == self.count and not self.last < self.eof <= now,
                'transmit advanced within synchronous callback')
        same(e, dict(kind=kind, text=text, index=index, received_ns=now,
                     audio_samples=self.r['sent_samples'], draining=now >= self.eof), 'event mismatch')
        self.last = now
        self.r['events'].append(e)

    def check(self, r):
        self.sent = [p['sent_ns'] for p in r['packets']]
        self.last = r['origin_ns']
        for i, d in enumerate(r['deltas']):
            now = d['received_ns']
            chain(self.last, now)
            self.last = now
            self.count = bisect_right(self.sent, now)
            require(self.count and d['sent_samples'] == r['packets'][self.count - 1]['end_sample'],
                    'impossible send cursor')
            self.r['sent_samples'] = r['packets'][self.count - 1]['end_sample']
            end = 9000 if not i else (7 + i) * 1280 + 200
            if end > r['samples']:
                # Rounding can release one more window before final commit. Further windows
                # require the server's drain. Reject ambiguous in-flight send timestamps.
                gate = ('padding_sent_ns' if end <= r['samples'] + r['eof_padding_samples']
                        else 'final_commit_sent_ns')
                require(now >= r[gate], 'delta before padding or final commit')
            self.accept(dict(type='transcription.delta', delta=d['text']), now)
        chain(self.last, r['done_ns'])
        self.last = r['done_ns']
        self.accept(dict(type='transcription.done', text=r['wire_text'], usage=r['usage']), self.last)
        for k in ('events', 'deltas', 'usage', 'final_text', 'final_ns'):
            same(self.r[k], r[k], f'replayed {k} differs')


def timeline(r):
    seq = pair.ordinal(r)
    chain(r['connect_ns'], r['session_created_ns'], r['start_commit_sent_ns'], r['origin_ns'])
    ready = sent = r['origin_ns']
    for p in r['packets']:
        require(type(p['end_sample']) is int, 'non-integral packet cursor')
        chain(ready, p['ready_ns'])
        chain(p['due_ns'], p['ready_ns'], p['dequeued_ns'], p['send_ns'], p['sent_ns'])
        chain(sent, p['dequeued_ns'])
        ready, sent = p['ready_ns'], p['sent_ns']
    require(('padding_sent_ns' in r) == bool(r['eof_padding_samples']), 'padding evidence')
    chain(sent, r['eof_ns'], r.get('padding_sent_ns', r['eof_ns']), r['final_commit_ns'],
          r['final_commit_sent_ns'], r['done_ns'], r['final_ns'])
    require(len(r['deltas']) == (r['samples'] + 1279) // 1280 + 10, 'nominal count')
    Replay(r).check(r)
    same(r['summary'], wire.summarize(r), 'changed summary')
    return seq


def request(r, clip, name, server, ref):
    base = wire.new_run(True)
    for k in ('packets', 'events', 'deltas'):
        del base[k]
    base.update(status='COMPLETE', complete=True, mode=name + '-websocket', samples=clip['samples'],
                sent_samples=clip['samples'], dropped_samples=0, eof_padding_samples=-clip['samples'] % 1280,
                spec=SPEC, client_sha256=digest(pair.__file__), transport_sha256=digest(wire.__file__),
                alias=server['alias'], uri=f"ws://127.0.0.1:{server['port']}/v1/realtime",
                clip_id=clip['id'], pcm_f32le_sha256=clip['pcm_f32le_sha256'])
    same({k: r[k] for k in base}, base, 'wrong input, policy or client')
    require(not {'error', 'failure', 'gap_samples', 'trace', 'metrics', 'server'} & r.keys()
            and re.fullmatch('[a-f0-9]{64}', r['pcm_s16le_sha256']), 'unexpected request fields')
    seq = timeline(r)
    same(seq, r['wire_ordinal_ms'], 'changed ordinal times')
    if ref is not None:
        score = word_score.score(ref, r['events'], r['origin_ns'], r['final_text'], r['samples'])
        same(score, r['score'], 'changed score')
        require(score['complete'] and not score['early_receipts'], 'incomplete score')
    return seq


def telemetry(sample):
    require(set(sample) == {'sm_mhz', 'memory_mhz', 'power_w', 'temperature_c', 'memory_mib'}
            and all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in sample.values())
            and sample['memory_mib'] < 30720, 'bad telemetry or sampled memory ceiling')
    return sample['memory_mib']


def stock_words(folder, lock, rows, refs):
    """Recompute just the HF 480 ms rows. Do not read audio or run the local study."""
    plan = read(folder / 'plan.json')
    locked = read(lock)
    same(plan, speakers.make_plan(locked, digest(lock), rows, speakers.FULL, plan['sweep']), 'stock plan')
    report = read(folder / '480/report.json')
    plan_hash = digest(folder / 'plan.json')
    require(not (folder / 'failure.json').exists() and report['plan_sha256'] == plan_hash
            and report['delay_ms'] == 480 and report['mode'] == speakers.FULL, 'stock provenance')
    clips = {c['id']: c for c in rows}
    scores, stable = defaultdict(list), {}
    for j in plan['jobs']:
        if j['arm'] != speakers.STOCK:
            continue
        path = folder / '480' / f"{j['sequence']:04d}.json.gz"
        require(digest(path) == report['records_sha256'][path.name], 'stock receipt digest')
        r = read(path)
        clip = clips[j['clip_id']]
        speakers.validate_identity(r, speakers.metadata(j, clip, 480, plan_hash, locked), locked)
        s = speakers.rescore(r, refs[clip['id']])
        same(s, r['score'], 'stock score')
        signature = r['ids'], r['final_text'], r['stop_reason']
        require(stable.setdefault(j['speaker'], signature) == signature, 'unstable stock')
        scores[j['speaker']].append(s)
    require(len(scores) == 27, 'stock roster')
    pooled = word_score._pool([word_score._unit(x, 4) for x in scores.values()])
    same(pooled, report['arms'][speakers.STOCK]['words'], 'stock totals')
    return pooled


def gates(words, stock, reduction):
    native, peer = words['candidate'], words['baseline']
    require(native['reference_words'] == peer['reference_words'] == stock['reference_words'],
            'unmatched denominator')
    checks = dict(coverage=native['reference_coverage'] >= .8,
                  wer_vs_stock=native['word_errors'] <= stock['word_errors'],
                  omissions_vs_stock=native['deletions'] <= stock['deletions'],
                  wer_vs_peer=native['word_errors'] <= peer['word_errors'],
                  omissions_vs_peer=native['deletions'] <= peer['deletions'],
                  useful=words['p95_saving_ms'] >= 10,
                  positive_lower_limit=words['paired_95']['p95_saving_ms'][0] > 0)
    return dict(native_checks=checks, native_word_gate=all(checks.values()),
                peer_coverage=peer['reference_coverage'] >= .8,
                peer_quality_vs_stock=all(peer[k] <= stock[k] for k in ('word_errors', 'deletions')),
                ordinal_stretch_goal=reduction >= 1 - .8)


def audit(opts):
    require(digest(pair.STUDY) == SPEC and digest(wire.SPEC) == pair.PLAN['live_study_sha256']
            and digest(opts.lock) == '8e7d53dcc295445e05abea17123f0fe73d0d285d3290806fe126926140920a9f',
            'wrong frozen study or chosen board-B lock')
    locked = read(opts.lock)
    pins = locked['code'] | {
        'bench/wire_pair.py': 'f3fc16dea7acfe942ffe2d32af35262135f77d8f03f696f075bedcee48dd06b8',
        'bench/vllm_live.py': '768ba37858fcb73d8b22d036ac4abd0e87d7c3c1740127d5b156d734a9ba8b87',
        'scripts/wire-pair.sh': '1019705101cd95c4d11410617d318b828e574e74368172029da5f94249fcf812',
    }
    for filename, expected in pins.items():
        require(digest(wire.ROOT / filename) == expected, f'frozen source changed: {filename}')
    rows = [c for c in speakers.live_corpus.frozen()['clips'] if c['group'] == 'accented']
    require(len(rows) == len({c['speaker'] for c in rows}) == 27, 'roster')
    order = pair.visits()
    require({p.name for p in opts.out.iterdir() if p.is_dir()} == set(map(str, range(8)))
            and not (opts.out / 'failure.json').exists(), 'need eight visits')
    refs = {c['id']: speakers.reference(opts.references, c) for c in rows}
    units = {a: defaultdict(list) for a in (NATIVE, VLLM)}
    times, before, after, first, final = (defaultdict(list) for _ in range(5))
    sessions, aliases, stable, pcm, builds = set(), set(), {}, {}, {}
    last = wall = 1
    for i, name in enumerate(order):
        visit = opts.out / str(i)
        d = visit / 'wire'
        start, ready, stop = map(int, (visit / 'clock.txt').read_text().splitlines())
        chain(wall, start, ready, stop)
        wall = stop
        server, receipt = read(visit / 'server.json'), read(d / 'receipt.json')
        pair.validate_server(server, name, opts.lock)
        require(server['port'] == 17310 + i and server['alias'] not in aliases
                and not server.get('trace') and not server.get('metrics'), 'port, alias or profile')
        aliases.add(server['alias'])
        if name == VLLM:
            require(server['trace'] is False and server['metrics'] is False
                    and server['performance_mode'] == 'interactivity' and server['graph_request'] == opts.graph
                    and server['device'] == locked['identity']['device'], 'vLLM configuration')
            build = {k: server[k] for k in ('versions', 'executable_sha256', 'native_libraries', 'model_dir')}
            versions = build['versions']
            require(versions['mistral-common'] == '1.13.1' and versions['websockets'] == '16.0'
                    and versions['transformers'] == '5.27.1' and versions['torch'].split('+')[0] == '2.14.0'
                    and build['native_libraries'] and builds.setdefault(name, build) == build, 'vLLM build')
        plan = dict(status='OPEN', server=server, arm=name, visit=i, short=False,
                    start=receipt['start'], plan=SPEC, records=[])
        same(read(d / 'plan.json'), plan, f'visit {i} plan')
        same(receipt, dict(plan, status='COMPLETE', records=receipt['records'], end=receipt['end']),
             f'visit {i} receipt')
        chain(last, receipt['start'], receipt['end'])
        if not i:
            initial_wall, initial_client = ready, receipt['start']
        require(receipt['end'] - receipt['start'] <= stop - ready
                and receipt['end'] - initial_client <= stop - initial_wall, 'visit exceeds wall clock')
        last = receipt['start']
        expected = {'warm.json.gz', 'plan.json', 'receipt.json'} | {c['id'] + '.json.gz' for c in rows}
        require({p.name for p in d.iterdir()} == expected, 'extra or missing wire files')
        for c, item in zip([WARM, *pair.ordered(rows, i)], [None, *receipt['records']], strict=True):
            path = d / ('warm.json.gz' if c is WARM else c['id'] + '.json.gz')
            if c is not WARM:
                require(item['file'] == path.name and item['sha256'] == digest(path), f'order/hash: {path}')
                before[name].append(telemetry(item['before']))
                after[name].append(telemetry(item['after']))
            r = read(path)
            try:
                seq = request(r, c, name, server, refs.get(c['id']))
                chain(last, r['connect_ns'], r['final_ns'], receipt['end'])
                last = r['final_ns']
                sid = r['session_id']
                require(type(sid) is str and sid and sid not in sessions, 'session reuse')
                sessions.add(sid)
                require(pcm.setdefault(c['id'], r['pcm_s16le_sha256']) == r['pcm_s16le_sha256'], 'PCM drift')
                texts = tuple(x['text'] for x in r['deltas'])
                require(stable.setdefault((name, c['id']), texts) == texts, 'delta repeat drift')
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f'{path}: {exc}') from exc
            if c is not WARM:
                units[name][c['speaker']].append(r['score'])
                times[name].extend(seq)
                first[name].append((r['deltas'][0]['received_ns'] - r['origin_ns']) / 1e6)
                final[name].append(r['summary']['finalization_ms'])
        last = receipt['end']
    stock = stock_words(opts.stock, opts.lock, rows, refs)
    words = word_score.paired(units[VLLM], units[NATIVE], repeats=4, seed=20261227, draws=10000)
    service = {a: dict(wire.describe(t), over_80ms=sum(x > 80 for x in t)) for a, t in times.items()}
    reduction = 1 - service[NATIVE]['p95'] / service[VLLM]['p95']
    report = dict(scope=pair.PLAN['scope'], mode=opts.graph, order=order, words=words,
                  wire_ordinal_ms=service, native_p95_ordinal_reduction=reduction,
                  max_sampled_mib={a: max(before[a]) for a in units}, eligible_server_id_comparison=False)
    same(read(opts.out / 'report.json'), report, 'frozen report mismatch')
    return dict(verified_report=report, stock_480=stock, gates=gates(words, stock, reduction),
                observed_peak_mib={a: max(before[a] + after[a]) for a in units},
                first_delta_from_origin_ms={a: wire.describe(first[a]) for a in units},
                finalization_ms={a: wire.describe(final[a]) for a in units},
                omitted_reference_indices={a: {sp: rows[0]['omissions'] for sp, rows in group.items()}
                                           for a, group in units.items()},
                graph_replay_verified_by_wire=False, server_ack_verified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('out', 'lock', 'references', 'stock'):
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--graph', required=True, choices=wire.MODES)
    opts = parser.parse_args()
    try:
        result = audit(opts)
    except (ValueError, TypeError, OSError, KeyError, EOFError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result['gates']['native_word_gate']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
