"""CPU-only checks using published development receipts, never holdout audio."""

from copy import deepcopy
from pathlib import Path
import unittest

from bench import wire_audit as a


BOARD = Path(__file__).resolve().parents[1] / 'results/live/board-b'
LOCK = BOARD / 'chosen/lock.json'


class WireAudit(unittest.TestCase):
    def setUp(self):
        self.r = a.read(BOARD / 'vllm/combined/warm.json')

    def test_geometry(self):
        # Historical receipts exercise the clock only, not launch provenance.
        self.assertEqual(len(a.timeline(self.r)), 31)
        self.assertEqual(self.r['deltas'][0]['sent_samples'], 9280)
        self.assertEqual(len(self.r['deltas']), 49)
        self.assertEqual(self.r['eof_padding_samples'], 320)
        r = a.read(BOARD / 'vllm/combined/slice.json')
        for k in ('wer', 'coverage', 'word_latency_ms', 'missing_words'):
            del r['summary'][k]  # additional fields in the standalone development client
        self.assertEqual(len(a.timeline(r)), 192)
        self.assertNotIn('padding_sent_ns', r)

    def test_request_requires_full_provenance(self):
        # Adapt a development row in memory only to exercise the visit-specific envelope.
        r = self.r
        server = r.pop('server')
        r.update(alias=server['alias'], spec=a.SPEC, client_sha256=a.digest(a.pair.__file__),
                 transport_sha256=a.digest(a.wire.__file__), clip_id=a.WARM['id'],
                 wire_ordinal_ms=a.pair.ordinal(r))
        self.assertEqual(len(a.request(r, a.WARM, a.VLLM, server, None)), 31)
        for change in (dict(transport_sha256='unknown'), dict(graph_replay_verified=True),
                       dict(trace=True), dict(printing=True), dict(dropped_samples=False),
                       dict(samples=r['samples'] - 1), dict(wire_ordinal_ms=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                a.request(dict(r, **change), a.WARM, a.VLLM, server, None)

    def test_spliced_clock_and_text(self):
        for change in (
            lambda r: r['deltas'][0].update(received_ns=r['packets'][28]['sent_ns'] - 1),
            lambda r: r['deltas'][0].update(sent_samples=r['samples']),
            lambda r: r['deltas'].pop(0),
            lambda r: r['usage'].update(completion_tokens=48),
            lambda r: r['packets'][2].update(due_ns=r['origin_ns']),
            lambda r: r['events'][0].update(text='x'),
            lambda r: r['events'][0].update(received_ns=r['origin_ns']),
            lambda r: r['events'][-1].update(draining=False),
            lambda r: r.update(wire_text=' ' + r['wire_text']),
            lambda r: r.update(final_ns=r['final_ns'] + 1),
            lambda r: r.update(done_ns=r['final_commit_ns'] - 1),
            lambda r: r.pop('padding_sent_ns'),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                r = deepcopy(self.r)
                change(r)
                with self.assertRaises(ValueError):
                    a.timeline(r)

    def test_rounding_and_server_drain_are_distinct(self):
        # Index 32 needs sample 50120, beyond 49920 rounded. Original ordinal()
        # accepts it at last real send, but it cannot precede final commit.
        r = self.r
        r['deltas'][32]['received_ns'] = r['eof_ns']
        self.assertTrue(a.pair.ordinal(r))
        with self.assertRaisesRegex(ValueError, 'before padding or final'):
            a.timeline(r)

    def test_trace_not_a_timed_visit(self):
        launch = a.read(BOARD / 'vllm/worker-trace/vllm-server.json')
        self.assertTrue(launch['trace'])
        with self.assertRaises(ValueError):
            a.pair.validate_server(launch, a.VLLM, LOCK)
        with self.assertRaises(ValueError):
            a.pair.validate_server(self.r['server'], a.VLLM, LOCK)

    def test_cohort_and_continuity(self):
        rows = [c for c in a.speakers.live_corpus.frozen()['clips'] if c['group'] == 'accented']
        counts = [(c['samples'] + 1279) // 1280 + 10 for c in rows]
        self.assertEqual(sum(counts), 5398)
        self.assertEqual(sum((c['samples'] - 200) // 1280 - 7 for c in rows), 4910)
        with self.assertRaises(ValueError):
            a.chain(1, 100, 99, 201)
        with self.assertRaises(ValueError):
            a.telemetry(dict(sm_mhz=1, memory_mhz=1, power_w=1, temperature_c=50, memory_mib=30720))

    def test_quality_and_timing_are_not_substitutable(self):
        base = dict(reference_words=100, reference_coverage=.8, deletions=2, word_errors=7)
        w = dict(candidate=dict(base), baseline=dict(base), p95_saving_ms=10,
                 paired_95=dict(p95_saving_ms=[.01, 14]))
        self.assertTrue(a.gates(w, base, .1)['native_word_gate'])
        for key, value in [('reference_coverage', .79), ('word_errors', 8), ('deletions', 3)]:
            bad = dict(w, candidate=dict(base, **{key: value}))
            self.assertFalse(a.gates(bad, base, .3)['native_word_gate'])
        self.assertFalse(a.gates(w, dict(base, deletions=1), .3)['native_word_gate'])
        w['paired_95']['p95_saving_ms'][0] = 0
        self.assertFalse(a.gates(w, base, .3)['native_word_gate'])


if __name__ == '__main__':
    unittest.main()
