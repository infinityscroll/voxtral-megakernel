import json
import unittest
from dataclasses import replace

from vox.stream import Frame, example, quantiles, report, word_error_rate


class StreamTests(unittest.TestCase):
    def test_deadline_is_absolute_not_a_per_service_budget(self):
        frames = example()
        # Tick 2 takes only 20 ms, yet finishes at 265, after its deadline of 240.
        self.assertEqual(frames[2].emit_ms - frames[2].start_ms, 20)
        r = report(frames, expected=4, audio_seconds=0.32, extra_gpu_ms=8)
        self.assertEqual((r["missed"], r["missed_pct"]), (2, 50))
        self.assertEqual((r["underflows"], r["underflow_ms"]), (1, 10))
        self.assertEqual((r["max_backlog_frames"], r["max_overdue_ms"]), (2, 85))
        self.assertEqual(r["queue_ms"]["p99"], 85)
        self.assertEqual(r["decoder_event_s_per_audio_hour"], 360)
        self.assertEqual(r["steady_active_gpu_s_per_audio_hour"], 540)
        self.assertEqual(r["total_active_gpu_s_per_audio_hour"], 630)
        self.assertAlmostEqual(r["logical_decoder_GB_s"], 857.77664)

    def test_exact_boundary_and_drop(self):
        frames = [Frame(0, 0, 0, 5, 80, 12, 15), Frame(1)]
        r = report(frames, expected=2, audio_seconds=.16)
        self.assertEqual((r["dropped"], r["missed"], r["max_backlog_frames"]), (1, 1, 0))
        self.assertIsNone(r["logical_decoder_GB_s"])
        self.assertIsNone(r["total_active_gpu_s_per_audio_hour"])
        r = report([Frame(0)], expected=1, audio_seconds=.08)
        self.assertIsNone(r["service_ms"])
        self.assertEqual(r["missed_pct"], 100)

    def test_late_input_is_masked_by_work_in_flight(self):
        frames = [Frame(0, 0, 0, 5, 125, 12, 15), Frame(1, 110, 125, 130, 150, 8, 12)]
        r = report(frames, expected=2, audio_seconds=.16)
        self.assertEqual((r["late_inputs"], r["underflows"], r["missed"]), (1, 0, 1))

    def test_reject_untrustworthy_timeline(self):
        first = example()[0]
        for frames in ([Frame(1)], [first], [Frame(0, 1)], [replace(first, start_ms=0)],
                       [replace(first, emit_ms=float('nan'))], [replace(first, gpu_active_ms=-1)]):
            with self.assertRaises(ValueError):
                report(frames, expected=(2 if frames == [first] else 1), audio_seconds=.08)

    def test_burst_is_not_a_deadline_run(self):
        frames = [Frame(i, 0, i*20, i*20+2, i*20+20, 9, 12) for i in range(3)]
        with self.assertRaisesRegex(ValueError, 'early service'):
            report(frames, expected=3, audio_seconds=.24)
        r = report(frames, expected=3, audio_seconds=.24, mode="burst")
        self.assertNotIn("missed_pct", r)
        self.assertNotIn("underflows", r)

    def test_sustained_windows_and_linear_host_drift(self):
        def data():
            last = 0
            for i in range(15*750):
                t = 80*i
                start = max(last, t)
                queued = start + 1 + i//750*5
                last = queued+15
                yield Frame(i, t, start, queued, last, 10, 13)
        r = report(data(), expected=15*750, audio_seconds=900)
        first, *_, last = r["by_audio_minute"]
        self.assertEqual((first["scheduler_ms"]["p50"], last["scheduler_ms"]["p50"]), (1, 71))
        self.assertEqual(first["decoder_gpu_ms"], last["decoder_gpu_ms"])
        self.assertEqual((first["missed"], last["missed"]), (0, 750))
        self.assertGreater(last["max_backlog_frames"], 1)
        self.assertEqual(r["decoder_event_s_per_audio_hour"], 450)
        json.dumps(r, allow_nan=False)

    def test_nearest_rank(self):
        self.assertEqual(quantiles(range(1, 101)), {"p50": 50, "p95": 95, "p99": 99})
        self.assertIsNone(quantiles([]))

    def test_corpus_wer_not_mean_of_file_rates(self):
        r = word_error_rate([("a b c d", "a b c d"), ("a", "b"), ("", "noise")])
        self.assertEqual(r, {"word_errors": 2, "reference_words": 5, "wer": .4})
        self.assertEqual(word_error_rate([("a b c", "b")])["word_errors"], 2)
        with self.assertRaises(ValueError):
            word_error_rate([("", "")])

    def test_unavailable_device_activity_is_not_an_event_interval(self):
        r=report([Frame(0,0,0,3,14,10,None)],expected=1,audio_seconds=.08)
        self.assertEqual(r['decoder_event_s_per_audio_hour'],450)
        self.assertIsNone(r['steady_active_gpu_s_per_audio_hour'])
        self.assertIsNone(r['total_active_gpu_s_per_audio_hour'])
