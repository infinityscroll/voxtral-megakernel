"""Only synthetic JSON; no study inputs, replay logs or model imports."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench import live_scorecard as card


CANDIDATE = "graph/full"


def timing(sessions):
    dist = dict(n=sessions, p50=20, p95=50, p99=65, max=75)
    return dict(
        sessions=sessions,
        first_partial_ms=None,
        first_committed_word_ms=dist,
        finalization_ms=dist,
        session_setup_ms=dist,
        missing_telemetry=0,
        scheduled_to_id_ms=dist,
        scheduled_to_delivery_ms=dist,
        late_ticks=0,
        late_fraction=0,
        late_deliveries=0,
        max_backlog=0,
    )


def words(p95):
    return dict(
        reference_words=100,
        endpoint_words=97,
        timed_matches=95,
        missing_endpoints=2,
        reference_coverage=0.95,
        word_errors=2,
        substitutions=1,
        insertions=0,
        deletions=1,
        wer=0.02,
        latency_ms=dict(p50=400, p95=p95, p99=800),
    )


def effect(before, after):
    return dict(
        baseline=before,
        candidate=after,
        units=27,
        repeats=4,
        common_endpoints=95,
        p95_saving_ms=before["latency_ms"]["p95"] - after["latency_ms"]["p95"],
        wer_delta=0,
        paired_95=dict(p95_saving_ms=[-2, 300], wer_delta=[-0.001, 0.004]),
    )


def sweep():
    result = dict(
        mode=card.FULL,
        role="development",
        device="test device",
        plan_sha256="a" * 64,
        startup=dict(date_utc="2026-12-27", preflight_ms=1, corpus_verification_and_staging_ms=2),
        by_delay={},
    )
    for delay in card.DELAYS:
        arms = {}
        for name, offset in ((card.STOCK, 220), (CANDIDATE, 200)):
            arms[name] = dict(
                timing(108),
                words=words(delay + offset),
                speaker_gate=True,
                stock_mismatches=dict(ids=[], final_text=[], stop_reason=[]),
            )
        changes = {}
        if delay != 480:
            primary = result["by_delay"]["480"]["arms"]
            for name in arms:
                changes[name] = dict(effect(primary[name]["words"], arms[name]["words"]), delay_gate=True)
        result["by_delay"][str(delay)] = dict(
            mode=card.FULL,
            role="development",
            plan_sha256=result["plan_sha256"],
            speakers=27,
            passes=4,
            delay_ms=delay,
            arms=arms,
            setup=dict(resident_init_ms=10, warmup={name: dict(ms=1) for name in arms}),
            cost=dict(teardown_ms=10, block_wall_ms=15000),
            vs_480=changes,
            vs_stock={CANDIDATE: effect(arms[card.STOCK]["words"], arms[CANDIDATE]["words"])},
        )
    return result


def visit():
    return dict(
        arm="<arm>|\n# title",
        slot=0,
        raw_sha256="b" * 64,
        last_position=9000,
        timing=dict(timing(1), packet_jitter_ms=dict(n=45000)),
        words=dict(words(650), complete=True, unconsumed_samples=0, tail_errors=0),
        elapsed_input_to_final_ms=900500,
        allocated_drift_bytes=-100,
        reserved_drift_bytes=200,
    )


class ScorecardTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "summary.json"

    def run_card(self, data, expected=0):
        self.path.write_text(json.dumps(data))
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(card.main([str(self.path)]), expected)
        return out.getvalue()

    def test_sweep_and_isolated_delay(self):
        data = sweep()
        report = data["by_delay"]["400"]
        report["vs_480"][CANDIDATE]["delay_gate"] = False
        text = self.run_card(data)
        self.assertIn("graph/full | 320, 240", text)
        self.assertIn("80.00 (-2.00, 300.00)", text)
        self.assertIn("0.00 (-0.10, 0.40)", text)
        self.assertIn("95/100 (95.0%)", text)
        self.assertIn("— | 108", text)
        self.assertIn("device not reported", self.run_card(report))

    def test_smoke_cannot_become_a_study(self):
        report = sweep()["by_delay"]["480"]
        report.update(mode=card.SMOKE, speakers=1, passes=1, vs_stock={})
        for arm in report["arms"].values():
            arm.update(timing(1), speaker_gate=None, packet_jitter_ms=dict(n=800))
            arm["words"].update(complete=True, unconsumed_samples=0)
        text = self.run_card(report)
        self.assertIn("16 s development slice only", text)
        self.assertNotIn("bootstrap", text)
        report["arms"][CANDIDATE]["packet_jitter_ms"]["n"] = 799
        self.run_card(report, 1)

    def test_missing_result_and_plan_drift(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(card.main([str(self.path)]), 1)
        self.assertIn("INCOMPLETE", out.getvalue())
        self.path.with_name("plan.json").write_text("{}")
        self.run_card(sweep(), 1)

    def test_diagnostic_is_not_a_decision(self):
        report = sweep()["by_delay"]["480"]
        report.update(mode="ONE_PASS_DIAGNOSTIC", passes=1)
        for arm in report["arms"].values():
            arm.update(timing(27), speaker_gate=None)
        report["vs_stock"][CANDIDATE]["repeats"] = 1
        text = self.run_card(report)
        self.assertIn("diagnostic only", text)
        self.assertNotIn("| pass |", text)

    def test_visit_boundaries(self):
        data = visit()
        text = self.run_card(data)
        self.assertIn("900 s AMI", text)
        self.assertNotIn("<arm>", text)
        self.assertNotIn("# title\n", text)
        data["last_position"] = 180
        self.run_card(data, 1)
        data["timing"]["packet_jitter_ms"]["n"] = 800
        self.assertIn("development only", self.run_card(data))
        data["clock"] = "burst"
        self.run_card(data, 1)
        del data["clock"]
        data["words"]["unconsumed_samples"] = 1
        self.run_card(data, 1)

    def test_no_scores_for_mixed_or_incomplete_evidence(self):
        for field, bad in (
            ("role", "release"),
            ("plan_sha256", "wrong"),
            ("speakers", 26),
            ("mode", card.SMOKE),
            ("delay_ms", 480),
            ("status", "INCOMPLETE"),
        ):
            data = sweep()
            data["by_delay"]["320"][field] = bad
            self.assertNotIn("WER", self.run_card(data, 1))
        data = sweep()
        del data["by_delay"]["240"]
        self.run_card(data, 1)
        data = sweep()
        data["by_delay"]["240"]["vs_480"][CANDIDATE]["p95_saving_ms"] = float("nan")
        self.run_card(data, 1)
        self.assertIn("FAILED", self.run_card(dict(status="FAILED"), 1))

    def test_failure_marker_beats_stale_result(self):
        self.path.with_name("failure.json").write_text('{"status":"INCOMPLETE","failure":"private"}')
        self.path = self.path.parent / "480" / "report.json"
        self.path.parent.mkdir()
        text = self.run_card(sweep()["by_delay"]["480"], 1)
        self.assertIn("INCOMPLETE", text)
        self.assertNotIn("private", text)

    def test_never_overwrite(self):
        self.run_card(visit())
        raw = self.path.read_bytes()
        output = self.path.with_name("card.md")
        args = [str(self.path), "-o", str(output)]
        self.assertEqual(card.main(args), 0)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            card.main(args)
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertEqual(set(output.parent.iterdir()), {output, self.path})
