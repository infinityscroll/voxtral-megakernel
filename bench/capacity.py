"""Opt-in local native capacity probe; never a production admission policy."""

import argparse
from contextlib import ExitStack, contextmanager
import gc
import gzip
import json
import math
import multiprocessing as mp
from pathlib import Path
import queue
import re
import time

from vox import doctor
from vox.assets import ROOT, digest, load, save
from vox.pcm_source import _sender
from . import live_isolation, live_replay, live_soak, live_speakers as sp
from .evidence import require

CAP = sp.STUDY['capacity']
SAMPLES = CAP['per_stream_s'] * 16000
LIMIT = 30 * 2**30


def pinned(root, entry):
    name = Path(entry['file'])
    path = (root / name).resolve(strict=True)
    require(not name.is_absolute() and path.is_relative_to(root) and path.is_file(), 'local files only')
    require(digest(path) == entry['sha256'], 'file checksum mismatch')
    return path


def eligible(words, stock, timing):
    return (words['reference_words'] == stock['reference_words'] > 0
            and 0 <= timing['late_fraction'] < 0.001
            and sp.speaker_gate(words, stock, timing)
            and words['latency_ms']['p95'] <= CAP['max_word_p95_ms'])


def admission(root, plan):
    def read(key):
        return load(pinned(root, plan[key]))

    require(plan['authorized_for_capacity'] is True and plan['audited'] is True,
            'need explicit approval and audited evidence')
    lock, summary, schedule, iso = map(read, ('lock', 'summary', 'schedule', 'isolation'))
    identity = lock['identity']
    name = lock['selection']['selected']
    audio, decoder, frontend = sp.arm(name)
    require(identity['role'] == 'release' and decoder != 'stock' and frontend != 'cuda'
            and lock['protocol'] == digest(live_replay.SPEC)
            and lock['packet_samples'] == 320 and lock['passes'] == 4
            and {'vox/online.py', 'vox/pcm_source.py', 'bench/live_speakers.py'} <= lock['code'].keys()
            and all((ROOT / k).resolve().is_relative_to(ROOT) and digest(ROOT / k) == v
                    for k, v in lock['code'].items()), 'release lock mismatch')
    # Recreate the whole randomized schedule from its public, pinned roster.
    # Counting 27 distinct speakers doesn't prove four visits by every arm.
    roster = [r for r in sp.live_corpus.frozen()['clips'] if r['group'] == 'accented']
    expected = sp.make_plan(lock, plan['lock']['sha256'], roster, sp.FULL, schedule['sweep'])
    require(schedule == expected, 'changed speaker schedule')
    report = summary['by_delay']['480']
    candidate, stock = (report['arms'][k] for k in (name, sp.STOCK))
    require(schedule['lock_sha256'] == plan['lock']['sha256']
            and report['plan_sha256'] == summary['plan_sha256'] == plan['schedule']['sha256']
            and report['mode'] == schedule['mode'] == sp.FULL and report['role'] == 'release'
            and report['speakers'] == 27 and report['passes'] == 4 and report['delay_ms'] == 480
            and len(report['records_sha256']) == len(schedule['jobs']) == 108 * len(lock['arms'])
            and set(report['records_sha256']) == {f'{i:04d}.json.gz' for i in range(len(schedule['jobs']))}
            and all(re.fullmatch('[0-9a-f]{64}', h) for h in report['records_sha256'].values())
            and len(set(report['records_sha256'].values())) == len(schedule['jobs'])
            and candidate['sessions'] == 108 and candidate['speaker_gate'] is True
            and eligible(candidate['words'], stock['words'], candidate), 'single speaker study failed')
    require(iso['status'] == 'PASS' and iso['delay_ms'] == 480
            and [(r['left'], r['right']) for r in iso['repeats']] == [(0, 1), (1, 0), (2, 3), (4, 0), (0, 1)]
            and iso['driver_sha256'] == digest(live_isolation.__file__)
            and (iso['audio'], iso['decoder'], iso['frontend']) == (audio, decoder, frontend)
            and all(iso[k] == identity[k] for k in sp.META if k != 'factor'), 'isolation failed')
    order = live_soak.order(lock)
    soak = []
    require(len(plan['soak']) == 4, 'need four audited soaks')
    for i, entry in enumerate(plan['soak']):
        with gzip.open(pinned(root, entry), 'rt') as f:
            raw = json.load(f)
        enc, mode, front = sp.arm(order[i])
        sp.validate_identity(raw, dict(arm=order[i], slot=i, order=order, identity=identity,
                                       encoder=enc, mode=mode, frontend=front,
                                       driver_sha256=digest(live_soak.__file__), clock='paced',
                                       samples=SAMPLES, delay_ms=480, lock_sha256=plan['lock']['sha256']), lock)
        sp.timeline(raw)
        report = raw['report']
        require(report['timing']['late_fraction'] == raw['summary']['late_fraction']
                and report['last_position'] == raw['ticks'][-1]['position'], 'soak report mismatch')
        soak.append(dict(report, arm=raw['arm'], slot=i))
        del raw
    for i, r in enumerate(soak):
        require(r['slot'] == i and r['arm'] == order[i] and r['last_position'] >= 8192
                and r['timing']['sessions'] == 1 and r['elapsed_input_to_final_ms'] >= 900000,
                'short or unmatched soak')
        if r['arm'] == name:
            for base in (x for x in soak if x['arm'] == sp.STOCK):
                require(eligible(r['words'], base['words'], r['timing']), 'long session gate failed')
    return lock


def check_sources(rows, reserved):
    require(len(rows) in CAP['loads'], 'supply one complete load prefix')
    reserved = {item.strip().casefold() for item in reserved}
    seen = set()
    for row in rows:
        require(row['authorized'] is True and row['fresh_speaker_disjoint'] is True
                and row['reserved'] is False and row['samples'] == SAMPLES
                and isinstance(row['license'], str) and row['license'].strip(), 'unauthorized source')
        for key in ('speaker', 'recording', 'pcm_f32le_sha256'):
            value = row[key]
            require(isinstance(value, str) and value.strip() and value.strip().casefold() not in reserved
                    and value.strip().casefold() not in seen, 'reserved or duplicate source')
            seen.add(value.strip().casefold())
        for h in (row['pcm_f32le_sha256'], row['wav']['sha256']):
            require(re.fullmatch('[0-9a-f]{64}', h) and h not in reserved, 'reserved recording')
        require(row['wav']['sha256'] not in seen, 'duplicate WAV')
        seen.add(row['wav']['sha256'])


def sources(root, plan, lock):
    rows = [load(pinned(root, e)) for e in plan['sources']]
    reserved = '\n'.join((ROOT / 'manifests' / f).read_text()
                         for f in ('live-corpus.json', 'audio.json', 'retest-audio.json'))
    check_sources(rows, set(re.findall(r'"([^"\n]*)"', reserved)))
    for row in rows:
        row['path'] = pinned(root, row['wav'])
        row['ref'] = load(pinned(root, row['reference']))
        with gzip.open(pinned(root, row['stock']), 'rt') as f:
            r = json.load(f)
        sp.validate_identity(r, dict(arm=sp.STOCK, mode='stock', encoder='eager', frontend='processor',
                                     delay_ms=480, clock='paced', samples=SAMPLES, identity=lock['identity'],
                                     pcm_f32le_sha256=row['pcm_f32le_sha256']), lock)
        row['base'] = sp.rescore(r, row['ref'])
        require(row['base']['reference_words'] > 0, 'empty reference')
    return rows


@contextmanager
def producer(path, start):
    # Same independent clock as pcm_source.source, but nonblocking fan-in.
    ctx = mp.get_context('spawn')
    q, stop = ctx.Queue(sp.STUDY['bounded_sender_packets']), ctx.Event()
    worker = ctx.Process(target=_sender, args=(str(path), q, 320, stop, start))
    worker.start()
    try:
        yield q
    finally:
        stop.set()
        worker.join(2)
        if worker.is_alive():
            worker.terminate()
            worker.join()
        q.close()
        q.join_thread()


def origins(n, phase, start):
    require(phase in CAP['source_phases'], 'unknown start phase')
    return [start + (i * 80_000_000 // n if phase == 'staggered' else 0) for i in range(n)]


def dispatch(queues, clients, rows, starts, monitor, now=time.monotonic_ns):
    """One packet per ready client per round. Never wait on an individual sender."""
    active = list(range(len(queues)))
    received = [0] * len(active)
    last = starts.copy()
    check = now()
    while active:
        idle = True
        for i in active.copy():
            if now() - last[i] > 30_000_000_000 or now() > starts[i] + SAMPLES * 62500 + 30_000_000_000:
                raise TimeoutError(f'stalled session {i}')
            try:
                item = queues[i].get_nowait()
            except queue.Empty:
                continue
            idle = False
            last[i] = now()
            c = clients[i]
            r = c.data
            if item[0] == 'start':
                require('origin_ns' not in r and item[1:] == (starts[i], SAMPLES)
                        and last[i] < starts[i], 'bad or late sender setup')
                r.update(origin_ns=starts[i], samples=SAMPLES)
            elif item[0] == 'pcm':
                _, offset, due, ready, pcm = item
                require(offset == received[i] and len(pcm) == 320 and offset + 320 <= SAMPLES
                        and due == r['origin_ns'] + (offset + 320) * 62500
                        and due <= ready <= last[i] and not c.session.stop_reason, 'gap or invalid clock')
                received[i] += 320
                c._last = dict(end_sample=received[i], due_ns=due, ready_ns=ready, dequeued_ns=last[i])
                r['packets'].append(c._last)
                c.feed(pcm)
            elif item[0] == 'end':
                _, total, sent, dropped, h = item
                r.update(sender_total=total, sender_sent=sent, dropped=dropped, pcm_f32le_sha256=h)
                require(received[i] == total == sent == SAMPLES and dropped == 0
                        and h == rows[i]['pcm_f32le_sha256'], 'input loss or wrong recording')
                c.finish()
                if now() > starts[i] + SAMPLES * 62500 + 30_000_000_000:
                    raise TimeoutError(f'finalization timeout {i}')
                active.remove(i)
            else:
                raise RuntimeError(f'sender failure {i}')
        if now() >= check:
            monitor()
            check = now() + 1_000_000_000
        if idle:
            time.sleep(0.0002)


def summarize(r, row):
    s = sp.rescore(r, row['ref'])
    r['score'] = s
    t = r['summary']
    base = row['base']
    return dict(speaker=row['speaker'], passed=eligible(s, base, t), timing=t,
                packet_queue_ms=live_replay.describe([(p['dequeued_ns'] - p['ready_ns']) / 1e6
                                                      for p in r['packets']]),
                words={k: v for k, v in s.items() if k not in ('pairs', 'edits', 'omissions')},
                stock={k: base[k] for k in ('reference_words', 'wer', 'word_errors', 'deletions')})


def phase_run(out, lock, rows, result):
    import torch
    from vox.online import LiveTranscriber

    gpu = torch.cuda
    name = lock['selection']['selected']
    audio, decoder, frontend = sp.arm(name)
    clients = []
    result.update(memory=[], streams=[], session_allocated_bytes=[], session_setup_ms=[],
                  speaker_order=[row['speaker'] for row in rows])
    gc.collect()  # Session callbacks can keep the preceding phase's model alive.
    gpu.empty_cache()
    gpu.reset_peak_memory_stats()

    def monitor():
        free, total = gpu.mem_get_info()
        used, reserved = total - free, gpu.memory_reserved()
        peak = gpu.max_memory_reserved()
        result['memory'].append(dict(ns=time.monotonic_ns(), used=used, reserved=reserved,
                                     allocated=gpu.memory_allocated(), peak_reserved=peak,
                                     peak_allocated=gpu.max_memory_allocated()))
        require(max(used, peak, used - reserved + peak) < LIMIT, 'GPU ceiling')

    monitor()
    engine = LiveTranscriber(audio=audio, decoder=decoder, frontend=frontend,
                             experimental_sessions=len(rows))
    monitor()
    tape = live_replay.tape(sp.STUDY['warmup_burst_ticks'], engine.layout)
    with ExitStack() as leases:
        for _ in rows:
            before = gpu.memory_allocated()
            start_ns = time.monotonic_ns()
            with gpu.stream(gpu.Stream()):
                client = live_replay.Client(engine, 'burst')
                leases.callback(client.close)
                clients.append(client)
                warm = client.burst(tape)
                require(warm['ids'] == lock['debug']['ids'] and warm['final_text'] == lock['debug']['final_text'],
                        'warmup mismatch')
                result['session_setup_ms'].append(warm['session_setup_ms'])
                client.reuse()
                client.data.update(arm=name, mode=decoder, frontend=frontend, encoder=audio,
                                   identity=lock['identity'], status='INCOMPLETE')
            gpu.synchronize()
            client.data.update(start_ns=start_ns, session_ready_ns=time.monotonic_ns())
            result['session_allocated_bytes'].append(gpu.memory_allocated() - before)
            monitor()
        backends = [c.session.backend for c in clients]
        spans = sorted(span for c in clients for span in live_isolation.spans(c.session))
        require(all(x[1] <= y[0] for x, y in zip(spans, spans[1:]))
                and len({b.stream.cuda_stream for b in backends}) == len(rows)
                and all(b.native.weights is engine.weights for b in backends), 'workspace isolation')
        try:
            starts = origins(len(rows), result['phase'], time.monotonic_ns() + 15_000_000_000)
            with ExitStack() as senders:
                queues = [senders.enter_context(producer(r['path'], start)) for r, start in zip(rows, starts)]
                dispatch(queues, clients, rows, starts, monitor)
            gpu.synchronize()
            monitor()
            for c, row in zip(clients, rows):
                b = c.session.backend
                cursor = int(b.native.ctrl[1].item())
                require(cursor == b.native.position, 'decoder cursor changed')
                c.data.update(plan=b.plan, cursor=cursor, decoder_graphs=sorted(b.native.graphs),
                              peak_allocated=gpu.max_memory_allocated(), peak_reserved=gpu.max_memory_reserved(),
                              end_ns=time.monotonic_ns(), telemetry=None)
                sp.validate_identity(c.data, dict(arm=name, delay_ms=480, clock='paced'), lock)
                c.data['status'] = 'COMPLETE'
                result['streams'].append(summarize(c.data, row))
            waits = [s['packet_queue_ms']['p99'] for s in result['streams']]
            result['queue_p99_spread_ms'] = max(waits) - min(waits)
        finally:
            for i, c in enumerate(clients):
                sp.write(out / f'{i}.json.gz', c.data)
    require(not engine._count, 'session leak')


def ladder(out, doc, n, run):
    require(n in CAP['loads'], 'unsupported size')
    doc.update(attempts=[], highest_both_passed=None, completed_audio_hours=0)
    for count in CAP['loads']:
        for phase in CAP['source_phases']:
            folder = out / f'{count}-{phase}'
            folder.mkdir()
            result = dict(load=count, phase=phase, status='INCOMPLETE', start_ns=time.monotonic_ns())
            doc['attempts'].append(result)
            save(out / 'results.json', doc)
            try:
                run(folder, count, result)
                successes = sum(s['passed'] is True for s in result['streams'])
                require(len(result['streams']) == count, 'missing stream')
                result['completed_audio_hours'] = successes * SAMPLES / 16000 / 3600
                doc['completed_audio_hours'] += result['completed_audio_hours']
                require(successes == count, 'per-stream quality or latency gate failed')
                result['status'] = 'PASS'
            except BaseException as exc:
                result.update(status='FAIL', error=repr(exc))
                raise
            finally:
                result['end_ns'] = time.monotonic_ns()
                save(out / 'results.json', doc)
        doc['highest_both_passed'] = count
        save(out / 'results.json', doc)
        if count == n:
            return


def completed(doc):
    hours = 0
    steps = [(n, phase) for n in CAP['loads'] for phase in CAP['source_phases']]
    attempts = doc['attempts']
    require([(a['load'], a['phase']) for a in attempts] == steps[:len(attempts)], 'invalid load sequence')
    require(all(a['status'] == 'PASS' for a in attempts[:-1]), 'resumed after failure')
    for a in attempts:
        if a['status'] == 'PASS':
            require('completed_audio_hours' in a and all(s['passed'] is True for s in a['streams']),
                    'unqualified pass')
        if 'completed_audio_hours' in a:
            require(a['status'] in ('FAIL', 'PASS') and len(a['streams']) == a['load'], 'incomplete phase')
            for s in a['streams']:
                require(s['passed'] is eligible(s['words'], s['stock'], s['timing']), 'changed gate')
            good = sum(s['passed'] for s in a['streams'])
            require(a['completed_audio_hours'] == good * SAMPLES / 16000 / 3600, 'bad phase hours')
            hours += a['completed_audio_hours']
    require(hours == doc['completed_audio_hours'], 'bad campaign hours')
    return hours


def cost(hours, charges):
    require(charges and all(math.isfinite(x) and x > 0 for x in charges), 'need full invoice amounts')
    total = math.fsum(charges)
    return dict(all_in_usd=total, completed_audio_hours=hours,
                usd_per_completed_audio_hour=total / hours if hours else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='mode', required=True)
    launch = subs.add_parser('run')
    launch.add_argument('--approved-plan-sha256', required=True)
    launch.add_argument('plan', type=Path)
    launch.add_argument('out', type=Path)
    invoice = subs.add_parser('cost')
    invoice.add_argument('results', nargs='+', type=Path)
    invoice.add_argument('--all-in-usd', nargs='+', type=float, required=True)
    args = parser.parse_args()
    if args.mode == 'cost':
        require(len({digest(p) for p in args.results}) == len(args.results), 'duplicate results')
        docs = [load(p) for p in args.results]
        require(len({d['plan_sha256'] for d in docs}) == 1, 'different plans')
        print(json.dumps(cost(sum(completed(d) for d in docs), args.all_in_usd)))
        return
    require(digest(args.plan) == args.approved_plan_sha256, 'approval digest mismatch')
    root, plan = args.plan.resolve().parent, load(args.plan)
    lock = admission(root, plan)
    rows = sources(root, plan, lock)
    require(sp.card(doctor.diagnose(role='release')) == lock['identity'], 'different release')
    args.out.mkdir(parents=True, exist_ok=False)
    doc = dict(plan_sha256=args.approved_plan_sha256, driver_sha256=digest(__file__), identity=lock['identity'])
    ladder(args.out, doc, len(rows), lambda folder, n, result: phase_run(folder, lock, rows[:n], result))


if __name__ == '__main__':
    main()
