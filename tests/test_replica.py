"""CPU only. Synthetic records exercise the replica gate, never certify a device."""

from collections import Counter
from copy import deepcopy
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bench import cohort, replica, replica_metrics as gate, retest_metrics
from vox.assets import ROOT, digest, load, save


def synthetic_output(clip):
    return dict(
        ids=[32, 2],
        text=clip["text"],
        stop="eos",
        cached_steps=1,
        positions=[39],
        audio_rows=49 + (clip["samples"] + 1279) // 1280,
    )


def synthetic_plan(policy):
    return dict(
        device=gate.DEVICE,
        sm=120,
        cooperative=True,
        sm_count=170,
        grid=510,
        active_per_sm=3,
        file_policy=policy,
        phases=0,
        matrix_packets=1,
        partial_head=2,
        stripe=1,
        short_limit=128,
    )


class Replica(unittest.TestCase):
    def test_dry_run_from_elsewhere_requires_local_public_history(self):
        git = shutil.which("git")
        env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="")
        for rev, _ in replica.SOURCES.values():
            if (
                not git
                or subprocess.run(
                    [git, "cat-file", "-e", rev], cwd=ROOT, env=env, capture_output=True
                ).returncode
            ):
                self.skipTest("two public commits needed only for archive integration")
        with TemporaryDirectory() as d:
            out = Path(d).resolve() / "new"
            cmd = [ROOT / "scripts/replicate.sh", "plan", "new"]
            subprocess.run(cmd, cwd=d, check=True, capture_output=True)
            info = load(out / "plan.json")
            self.assertTrue(info["dry_run"])
            self.assertEqual(info["timed_files"], 1120)
            for role, (rev, _) in replica.SOURCES.items():
                self.assertEqual((out / role / ".revision").read_text().strip(), rev)
                self.assertFalse(
                    any((out / role / p).exists() for p in [".build", "run", "results", ".git"])
                )
            self.assertNotEqual(subprocess.run(cmd, cwd=d, capture_output=True).returncode, 0)
            with self.assertRaisesRegex(ValueError, "dry run"):
                replica.reconstruct(out)
            (out / "candidate/bench/retest_metrics.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "differs"):
                replica.check_sources(out)

    def test_setup_rejects_unsupported_host_before_running_tools(self):
        with patch("platform.system", return_value="Darwin"), patch("subprocess.check_output") as run:
            with self.assertRaisesRegex(ValueError, "Linux"):
                replica.preflight()
            run.assert_not_called()

    def test_stage_does_not_inherit_build_or_load_overrides(self):
        with (
            TemporaryDirectory() as d,
            patch("subprocess.run") as run,
            patch.dict(
                os.environ,
                VOX_INCUMBENT_SO="other",
                VOX_RUN="stale",
                VOX_FILE_POLICY="2",
                PYTHONPATH="foreign",
                BASH_ENV="other",
                LD_PRELOAD="other",
            ),
        ):
            root = Path(d)
            with patch("builtins.print"):
                replica.stage(
                    root, root / "data", "candidate", "test", "scripts/file-retest.sh", "select"
                )
            options = run.call_args.kwargs
            self.assertEqual(options["cwd"], root / "candidate")
            self.assertEqual(options["env"]["VOX_RUN"], str(root / "candidate/run"))
            for key in ["VOX_INCUMBENT_SO", "VOX_FILE_POLICY", "PYTHONPATH", "BASH_ENV", "LD_PRELOAD"]:
                self.assertNotIn(key, options["env"])

    def test_stale_or_foreign_extension(self):
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            folder = root / "first/.build/cubin.unit"
            folder.mkdir(parents=True)
            lib = folder / "_vox.so"
            lib.write_bytes(b"not a library; hash only")
            (folder / "digest").write_text(digest(lib))
            (folder.parent / "current").symlink_to(folder)
            self.assertEqual(gate.library(root / "first"), (lib, digest(lib)))
            other = root / "candidate/.build"
            other.mkdir(parents=True)
            (other / "current").symlink_to(folder)
            with self.assertRaisesRegex(ValueError, "foreign"):
                gate.library(other.parent)
            lib.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                gate.library(root / "first")

    def test_completed_build_links_move_without_loading_any_extensions(self):
        with TemporaryDirectory() as d:
            root = Path(d).resolve() / "old"
            for role in replica.SOURCES:
                build = root / role / ".build"
                for tag in gate.POLICIES if role == "candidate" else ["first"]:
                    folder = build / ("cubin." + tag)
                    folder.mkdir(parents=True)
                    lib = folder / "_vox.so"
                    lib.write_text("hash-only test: " + tag)
                    (folder / "digest").write_text(digest(lib))
                    if role == "candidate":
                        (build / ("trial-" + tag)).symlink_to(folder)
                (build / "current").symlink_to(folder)
            before = [gate.library(root / role)[1] for role in replica.SOURCES]
            replica.portable_build_links(root)
            moved = root.rename(root.with_name("new"))
            self.assertEqual(before, [gate.library(moved / role)[1] for role in replica.SOURCES])

    def test_reject_mixed_qualifications(self):
        for role, revision in (("first", gate.FIRST), ("candidate", gate.CANDIDATE)):
            meta = dict(
                device=gate.DEVICE,
                model_revision=gate.REV,
                factor=3,
                revision=revision,
                binary_sha256="a" * 64,
            )
            for key in meta:
                with (
                    self.subTest(role=role, key=key),
                    patch.object(gate, "library", return_value=(None, "a" * 64)),
                    patch.object(
                        gate.evidence, "qualification", return_value=(dict(meta, **{key: "changed"}), {})
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, "executable or model"):
                        gate.proof(ROOT, role)

    def test_registration_rebinds_only_new_cohort_before_calibration(self):
        files = (retest_metrics.PROTOCOL, cohort.LIST)
        frozen = [digest(p) for p in files]
        with (
            TemporaryDirectory() as d,
            patch.object(gate, "proof", return_value=dict(binary_sha256="a" * 64)),
            patch.object(gate, "library", side_effect=[(None, str(i) * 64) for i in range(4)]),
        ):
            root = Path(d)
            save(root / "plan.json", dict(started_utc="synthetic"))
            design = gate.registration(root)
            self.assertNotEqual(design["original_binary_sha256"], cohort.DESIGN["original_binary_sha256"])
            save(root / "design.json", design)
            new = gate.bound_cohort(root)
            self.assertEqual(new["protocol_sha256"], digest(root / "design.json"))
            self.assertEqual(new["clips"], cohort.frozen()["clips"])
            self.assertNotEqual(new["protocol_sha256"], frozen[0])
            with self.assertRaisesRegex(ValueError, "protocol mismatch"):
                retest_metrics.select(dict(design=new["protocol_sha256"]))
            save(root / "cohort.json", cohort.frozen())
            with patch.object(gate, "registration", return_value=design):
                with self.assertRaisesRegex(ValueError, "cohort changed"):
                    gate.comparison(root)
                save(root / "design.json", dict(design, original_binary_sha256="0" * 64))
                with self.assertRaisesRegex(ValueError, "registration changed"):
                    gate.comparison(root)
            self.assertEqual([digest(p) for p in files], frozen)

    def test_every_trial_is_bound_not_just_winner(self):
        clip = next(c for c in cohort.PRIMARY["clips"] if c["split"] == "calibration")
        hashes = {name: str(i) * 64 for i, name in enumerate(gate.POLICIES)}
        design = dict(trial_sha256=hashes, calibration_template_sha256="template")
        report = dict(
            revision=gate.CANDIDATE,
            factor=3,
            design="template",
            stock=synthetic_output(clip),
            selected="vector",
            binaries={
                k: dict(sha256=hashes[k], capacity=synthetic_plan(i)) for i, k in enumerate(gate.POLICIES)
            },
        )
        self.assertEqual(gate.check_selection(report, design)["sha256"], hashes["vector"])
        for k, v in dict(
            phases=1, file_policy=-1, active_per_sm=2, grid=170, stripe=0, device="other"
        ).items():
            bad = deepcopy(report)
            bad["binaries"]["native"]["capacity"][k] = v
            with self.subTest(key=k), self.assertRaisesRegex(ValueError, "policy"):
                gate.check_selection(bad, design)
        report["binaries"]["transpose"]["sha256"] = hashes["vector"]
        with self.assertRaisesRegex(ValueError, "trial changed"):
            gate.check_selection(report, design)

    def test_predecessors_include_cross_pass_and_last_warmup(self):
        counts = Counter()
        for passes in gate.schedule():
            self.assertEqual(len(passes), 6)
            prev = passes[0][-1]
            for order in passes[1:]:
                self.assertCountEqual(order, cohort.DESIGN["arms"])
                for mode in order:
                    self.assertNotEqual(mode, prev)
                    counts[prev, mode] += 1
                    prev = mode
        self.assertEqual(len(counts), 42)
        self.assertEqual(set(counts.values()), {26, 27})
        self.assertEqual(counts["incumbent", "full"], 26)

    def test_only_the_complete_balanced_matrix_can_score(self):
        meta = dict(incumbent_binary="a" * 64, runner_binary="b" * 64)
        rows = []
        for clip, passes in zip(cohort.frozen()["clips"], gate.schedule(), strict=True):
            for rep, order in enumerate(passes, -1):
                for j, mode in enumerate(order):
                    rows.append(
                        dict(
                            synthetic_output(clip),
                            rep=rep,
                            order=j,
                            mode=mode,
                            clip_id=clip["id"],
                            sha256=clip["sha256"],
                            binary_sha256=retest_metrics.arm_binary(meta, mode),
                            manifest_sha256="unit",
                            latency_ms=1000 if rep < 0 else 1 if mode == "full" else 2,
                        )
                    )
        result = gate.score(rows, meta, "unit")
        self.assertEqual(result["timed_files"], 1120)
        self.assertEqual(result["effects"]["graph"]["paired_95"], [0.5, 0.5])
        self.assertEqual(result["effects"]["incumbent"]["speedup"], 2)
        self.assertTrue(result["primary_win"])
        for bad in (rows[1:], rows[:-1], rows + rows[:1], rows[::-1]):
            with self.assertRaises(ValueError):
                gate.score(bad, meta, "unit")
        for key, value in dict(
            order=9,
            binary_sha256="wrong",
            manifest_sha256="other",
            latency_ms=float("nan"),
            audio_rows=10,
            positions=[41],
            stop="audio-cap",
            ids=[31, 2],
            text="different",
        ).items():
            bad = [dict(rows[0], **{key: value}), *rows[1:]]
            with self.subTest(key=key), self.assertRaises(ValueError):
                gate.score(bad, meta, "unit")
