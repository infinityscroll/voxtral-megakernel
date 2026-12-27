"""Offline source-layout and rejection checks. No device, weights or network."""
import json
import os
from pathlib import Path
import subprocess
import sysconfig
import tarfile
import tempfile
import unittest
import venv

from scripts import dist
from vox import doctor
from vox.assets import ROOT, digest, load


class Doctor(unittest.TestCase):
    def test_loaded_policy_and_residency(self):
        # Historical metadata exercises the validator only, not a new GPU result.
        plan = load(ROOT / 'results/retest/environment.json')['capacity']
        doctor.check_plan(plan, role='development')
        with self.assertRaises(ValueError):
            doctor.check_plan(plan)  # never call a PRO observation a desktop run
        for change in (dict(file_policy=-1), dict(phases=1), dict(cooperative=False), dict(sm=100),
                       dict(threads=128), dict(grid=plan['sm_count']), dict(active_per_sm=2),
                       dict(active_per_sm=None), dict(sm_count=0), dict(stripe=0), dict(short_limit=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                doctor.check_plan({**plan, **change}, role='development')

    def test_settings_are_explicit(self):
        env = dict(VOX_FILE_POLICY='3', VOX_FACTOR='3', VOX_PHASES='0')
        doctor.check_settings(env)
        for change in (dict(VOX_FILE_POLICY='-1'), dict(VOX_FACTOR='1'), dict(VOX_PHASES='1'),
                       dict(VOX_TRIAL='alias'), dict(VOX_ROLE='development'), dict(NVIDIA_TF32_OVERRIDE='1')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                doctor.check_settings({**env, **change})
        with self.assertRaises(ValueError):
            doctor.check_settings({})

    def test_single_physical_device_and_exact_role(self):
        desktop, pro = doctor.DEVICES['release'], doctor.DEVICES['development']
        line = f'{desktop}, 595.71.05'
        doctor.check_host('release', desktop, line)
        doctor.check_host('development', pro, f'{pro}, 620.70.10')
        for name, driver in [(pro, line), (desktop + ' Laptop GPU', line), (desktop, line+'\n'+line),
                             (desktop, f'{desktop}, 620.70.10'), (desktop, 'unavailable')]:
            with self.assertRaises(ValueError):
                doctor.check_host('release', name, driver)

    def test_active_extension_path_digest_and_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            build = root / '.build/cubin.test'
            build.mkdir(parents=True)
            link = build.parent / 'current'
            link.symlink_to(build)
            path = build / ('_vox' + sysconfig.get_config_var('EXT_SUFFIX'))
            path.write_bytes(b'not executable; only the path and digest are tested')
            (build / 'digest').write_text(f'{digest(path)}  {path}\n')
            self.assertEqual(doctor.checked_extension(root, link / path.name), (str(path), digest(path)))
            alias = build.parent / 'trial-other'
            alias.symlink_to(build)
            with self.assertRaises(ValueError):
                doctor.checked_extension(root, alias / path.name)
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'receipt'):
                doctor.checked_extension(root, path)
            link.unlink()
            link.symlink_to(alias)
            with self.assertRaisesRegex(ValueError, 'alias'):
                doctor.checked_extension(root, path)

    def test_relocated_client_from_empty_venv(self):
        # Use the same exact allowlist and writer even when testing before commit.
        files = {p: ((ROOT / p).stat().st_mode & 0o777, (ROOT / p).read_bytes()) for p in dist.REQUIRED}
        with tempfile.TemporaryDirectory() as tmp:
            caller = Path(tmp).resolve()
            archive = caller / 'source.tar.gz'
            with self.assertRaises(SystemExit):
                dist.package(archive, 'layout-only', {**files, '.env': (0o644, b'')})
            dist.package(archive, 'layout-only', files)
            repeat = caller / 'repeat.tar.gz'
            dist.package(repeat, 'layout-only', files)
            self.assertEqual(digest(archive), digest(repeat))
            with self.assertRaises(FileExistsError):
                dist.package(archive, 'layout-only', files)
            with tarfile.open(archive) as tar:
                self.assertTrue(all(m.isfile() for m in tar))
                self.assertEqual(set(tar.getnames()), {f'{dist.NAME}/{p}' for p in files.keys() | {'.revision'}})
                tar.extractall(caller, filter='data')
            app = caller / dist.NAME
            venv.EnvBuilder(symlinks=True).create(app / '.venv')
            (caller / 'vox.py').write_text('raise RuntimeError("caller shadowed package")')
            env = dict(PATH=os.environ['PATH'], PYTHONPATH=str(caller), VOX_DATA=str(caller / 'empty'))
            cmd = [app / 'scripts/doctor.sh', '--import-only']
            info = json.loads(subprocess.check_output(cmd, env=env, cwd=caller, text=True))
            self.assertEqual(info['check'], 'import-only')
            self.assertEqual(info['root'], str(app))
            self.assertEqual(info['client'], str(app / 'vox/transcriber.py'))
            self.assertEqual(info['live'], str(app / 'vox/live.py'))
            self.assertEqual(info['revision'], 'layout-only')
            self.assertFalse(Path(info['data']).exists())
            subprocess.check_call([app / 'scripts/dist-python.sh', '-c',
                                   'from vox.application import load_live; assert callable(load_live)'],
                                  env=env, cwd=caller)
            help_text = subprocess.check_output(
                [app / 'scripts/dist-python.sh', app / 'examples/live_pcm.py', '--help'],
                env=env, cwd=caller, text=True,
            )
            self.assertIn('--require-commit', help_text)
            self.assertIn('--frontend', help_text)
            self.assertEqual(subprocess.check_output([app / 'scripts/dist-python.sh', '-c',
                             'import os; print(os.getcwd())'], env=env, cwd=caller, text=True).strip(), str(caller))
            for cache in ('', 'relative'):
                bad = subprocess.run(cmd, env={**env, 'VOX_DATA': cache}, cwd=caller, capture_output=True)
                self.assertNotEqual(bad.returncode, 0)
                self.assertIn(b'VOX_DATA', bad.stderr)
