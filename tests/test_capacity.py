"""Synthetic only: no checkpoint, recordings, CUDA or live senders."""

from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import capacity as cap
from tests.test_live_speakers import fake_log


class Capacity(unittest.TestCase):
    def test_approval_and_checksums(self):
        with self.assertRaisesRegex(ValueError, 'approval'):
            cap.admission(None, dict(authorized_for_capacity=False))
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            f = root / 'approval.json'
            f.write_text('{}')
            receipt = dict(file=f.name, sha256=cap.digest(f))
            self.assertEqual(cap.pinned(root, receipt), f)
            f.write_text('null')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                cap.pinned(root, receipt)

    def test_no_sources_before_quality_and_isolation(self):
        name = 'eager/full'
        keys = ('vox/online.py', 'vox/pcm_source.py', 'bench/live_speakers.py')
        lock = dict(identity=dict(role='release'), arms=[cap.sp.STOCK, name],
                    selection=dict(selected=name), protocol=cap.digest(cap.live_replay.SPEC),
                    packet_samples=320, passes=4, code={k: cap.digest(cap.ROOT / k) for k in keys})
        words = dict(reference_words=10, word_errors=1, deletions=0,
                     reference_coverage=.9, latency_ms=dict(p95=900))
        candidate = dict(words=words, sessions=108, speaker_gate=True, late_fraction=.001)
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            plan = dict(authorized_for_capacity=True, audited=True)

            def pin(key, data):
                path = root / key
                cap.save(path, data)
                plan[key] = dict(file=key, sha256=cap.digest(path))

            pin('lock', lock)
            roster = [r for r in cap.sp.live_corpus.frozen()['clips'] if r['group'] == 'accented']
            schedule = cap.sp.make_plan(lock, plan['lock']['sha256'], roster, cap.sp.FULL, False)
            pin('schedule', schedule)
            pin('isolation', dict(status='FAIL'))
            report = dict(mode=cap.sp.FULL, plan_sha256=plan['schedule']['sha256'], role='release',
                          speakers=27, passes=4, delay_ms=480,
                          records_sha256={f'{i:04d}.json.gz': f'{i:064x}' for i in range(216)},
                          arms={name: candidate, cap.sp.STOCK: dict(words=words)})
            for late, error in ((.001, 'speaker study'), (0, 'isolation')):
                candidate['late_fraction'] = late
                pin('summary', dict(plan_sha256=plan['schedule']['sha256'], by_delay={'480': report}))
                with self.assertRaisesRegex(ValueError, error):
                    cap.admission(root, plan)

            schedule['jobs'][-1] = schedule['jobs'][0]
            pin('schedule', schedule)
            with self.assertRaisesRegex(ValueError, 'changed speaker schedule'):
                cap.admission(root, plan)

    def test_authorized_unique_sources(self):
        a = dict(authorized=True, fresh_speaker_disjoint=True, reserved=False, license='test only',
                 speaker='alpha', recording='one', samples=cap.SAMPLES,
                 pcm_f32le_sha256='a' * 64, wav=dict(sha256='b' * 64))
        b = dict(a, speaker='beta', recording='two', pcm_f32le_sha256='c' * 64,
                 wav=dict(sha256='d' * 64))
        cap.check_sources([a, b], set())
        for change in (dict(speaker='ALPHA'), dict(recording='one'), dict(authorized=False),
                       dict(pcm_f32le_sha256='a' * 64), dict(wav=a['wav']), dict(samples=320),
                       dict(reserved=True), dict(fresh_speaker_disjoint=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cap.check_sources([a, dict(b, **change)], set())
        with self.assertRaisesRegex(ValueError, 'reserved'):
            cap.check_sources([a], {'b' * 64})
        with self.assertRaisesRegex(ValueError, 'reserved'):
            cap.check_sources([dict(a, speaker='  ALPHA ')], {'alpha'})

    def test_phases(self):
        for n in cap.CAP['loads']:
            self.assertEqual(cap.origins(n, 'synchronized', 51), [51] * n)
            phases = cap.origins(n, 'staggered', 51)
            self.assertEqual(len(set(phases)), n)
            self.assertLess(max(phases) - min(phases), 80_000_000)

    @patch.object(cap, 'SAMPLES', 640)
    def test_two_ready_clients_fair_and_gaps_fatal(self):
        starts = cap.origins(2, 'staggered', 100)
        rows = [dict(pcm_f32le_sha256=str(i)) for i in range(2)]
        for failure in ('none', 'gap', 'early', 'drop', 'digest', 'stall'):
            order, clients, queues = [], [], []
            for i, start in enumerate(starts):
                q = Queue()
                queues.append(q)
                clients.append(SimpleNamespace(
                    data=dict(packets=[]), session=SimpleNamespace(stop_reason=None),
                    feed=lambda pcm, j=i: order.append(j), finish=lambda j=i: order.append(('end', j))))
                q.put(('start', start, 640))
                for offset in (0, 320):
                    due = start + (offset + 320) * 62500
                    q.put(('pcm', offset + int(failure == 'gap'), due, due - int(failure == 'early'),
                           bytes(320)))
                q.put(('end', 640, 640, int(failure == 'drop'), 'bad' if failure == 'digest' else str(i)))
            # Two start headers before origin, then both packet queues simultaneously ready.
            times = iter([0, 1, 1, 1, 1, 1, 1])

            def clock():
                return next(times, 40_000_000_000 if failure == 'stall' else 90_000_000)

            if failure == 'none':
                cap.dispatch(queues, clients, rows, starts, lambda: None, now=clock)
                self.assertEqual(order, [0, 1, 0, 1, ('end', 0), ('end', 1)])
                self.assertEqual(clients[1].data['packets'][0]['due_ns'], starts[1] + 20_000_000)
            else:
                with self.subTest(failure=failure), self.assertRaises(
                        TimeoutError if failure == 'stall' else ValueError):
                    cap.dispatch(queues, clients, rows, starts, lambda: None, now=clock)

    def test_rescore_and_strict_thresholds(self):
        r = fake_log()
        ref = [dict(word='test', end_sample=8000)]
        base = cap.sp.rescore(r, ref)
        row = dict(ref=ref, base=base, speaker='synthetic')
        result = cap.summarize(r, row)
        self.assertTrue(result['passed'])
        self.assertEqual(result['words']['wer'], 0)
        at_limit = dict(base, reference_coverage=.8, latency_ms=dict(p95=1200))
        self.assertTrue(cap.eligible(at_limit, base, dict(late_fraction=.00099)))
        self.assertFalse(cap.eligible(at_limit, base, dict(late_fraction=.001)))
        for change in (dict(reference_coverage=.799), dict(latency_ms=dict(p95=1200.01)),
                       dict(word_errors=1), dict(deletions=1)):
            self.assertFalse(cap.eligible(dict(at_limit, **change), base, r['summary']))
        r['packets'][1]['ready_ns'] = 1
        with self.assertRaisesRegex(ValueError, 'packet'):
            cap.summarize(r, row)

    def test_halt_at_first_bad_stream_and_keep_metered_attempts(self):
        def run(folder, n, record):
            words = dict(reference_words=10, word_errors=0, deletions=0,
                         reference_coverage=1, latency_ms=dict(p95=1100))
            record['streams'] = [dict(passed=i == 0, words=words, stock=words,
                                      timing=dict(late_fraction=i * .001)) for i in range(n)]

        with TemporaryDirectory() as d:
            out = Path(d)
            with self.assertRaisesRegex(ValueError, 'per-stream'):
                cap.ladder(out, {}, 32, run)
            doc = cap.load(out / 'results.json')
            self.assertEqual(doc['highest_both_passed'], 1)
            self.assertEqual([(a['load'], a['phase'], a['status']) for a in doc['attempts']],
                             [(1, 'synchronized', 'PASS'), (1, 'staggered', 'PASS'),
                              (2, 'synchronized', 'FAIL')])
            self.assertEqual(cap.completed(doc), .75)
            doc['attempts'][-1]['streams'][-1]['passed'] = True
            with self.assertRaisesRegex(ValueError, 'changed gate'):
                cap.completed(doc)
            self.assertEqual(cap.cost(.75, [1, 2, 3])['usd_per_completed_audio_hour'], 8)
            self.assertIsNone(cap.cost(0, [3])['usd_per_completed_audio_hour'])
            with self.assertRaises(ValueError):
                cap.cost(1, [float('nan')])

    def test_changed_load_history_is_not_billable(self):
        primary = dict(phase='synchronized', load=1, status='FAIL')
        peer = dict(phase='staggered', load=1, status='INCOMPLETE')
        for attempts in ([peer], [primary, primary], [primary, peer]):
            with self.assertRaises(ValueError):
                cap.completed(dict(attempts=attempts, completed_audio_hours=0))

    def test_failed_resource_check_cannot_advance(self):
        def fail(*args):
            raise MemoryError('budget')

        with TemporaryDirectory() as d:
            doc = {}
            with self.assertRaises(MemoryError):
                cap.ladder(Path(d), doc, 4, fail)
            self.assertIsNone(doc['highest_both_passed'])
            self.assertEqual(len(doc['attempts']), 1)
            self.assertEqual(doc['completed_audio_hours'], 0)
