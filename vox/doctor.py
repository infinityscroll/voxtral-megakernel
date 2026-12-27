"""Inspect the active release or development build; no device imports at discovery."""
import argparse
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
import sysconfig
from time import perf_counter

from .assets import DATA, FILES, ROOT, cases, check_model, digest, load, require_gpu, revision
from .contract import DELAY, MODEL, REV

DEVICES = {'release': 'NVIDIA GeForce RTX 5090', 'development': 'NVIDIA RTX PRO 6000 Blackwell Server Edition'}
RELEASE_DRIVER = '595.71.05'
STUDY = load(ROOT / 'manifests/study.json')
LOCK = ROOT / 'manifests/linux.lock'


def check_plan(plan, *, role='release'):
    """Check the actual loaded file specialization, not a requested policy label."""
    if role not in DEVICES:
        raise ValueError('unknown device role')
    expected = dict(device=DEVICES[role], sm=120, cooperative=True, warp_size=32, threads=256,
                    file_policy=3, phases=0, compiler_min_cta=3, short_limit=128, stripe=1,
                    dynamic_shared=0, values_groups=32, prefetch_lines_per_cta=128,
                    share_queries=4, q_vec=1, prefetch_divisor=2, soft=2, v_pipe=4,
                    matrix_packets=1, prob_tree=4, rms_tree=2, mma_qk=3, dot_tree=9,
                    partial_head=2, warp_round=2, weight_policy=2, shared_residual=2)
    for key, want in expected.items():
        got = plan.get(key)
        if type(got) is not type(want) or got != want:
            raise ValueError(f'wrong vector plan: {key}={got!r}, expected {want!r}')
    if any(type(plan.get(k)) is not int for k in ('sm_count', 'active_per_sm', 'grid')):
        raise ValueError('incomplete occupancy report')
    if plan['sm_count'] < 1 or plan['active_per_sm'] < 3 or plan['grid'] != 3 * plan['sm_count']:
        raise ValueError('expected exactly 3 resident CTAs per SM')


def check_settings(env, *, role='release'):
    if role not in DEVICES or env.get('VOX_ROLE', 'release') != role:
        raise ValueError('VOX_ROLE must match the selected device role')
    for key, value in (('VOX_FILE_POLICY', '3'), ('VOX_FACTOR', '3'), ('VOX_PHASES', '0')):
        if env.get(key) != value:
            raise ValueError(f'export {key}={value} before build and launch')
    for key in ('VOX_TRIAL', 'NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS'):
        if env.get(key):
            raise ValueError(f'unset {key}; use the unmodified vector build')
    if env.get('NVIDIA_TF32_OVERRIDE') == '1' or env.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE') == '1':
        raise ValueError('remove TF32 override')


def checked_extension(root, loaded):
    """Match the module in use to build.sh's current, non-trial output and digest."""
    link = root / '.build/current'
    build = link.resolve(strict=True)
    if (not link.is_symlink() or link.readlink() != build or build.parent != link.parent
            or not build.name.startswith('cubin.')):
        raise ValueError('expected scripts/build.sh output, not a trial alias')
    path = build / ('_vox' + sysconfig.get_config_var('EXT_SUFFIX'))
    if path.is_symlink() or Path(loaded) not in (path, link / path.name):
        raise ValueError(f'loaded {loaded}, expected {path}')
    value = digest(path)
    if (build / 'digest').read_text().strip() != f'{value}  {path}':
        raise ValueError(f'binary or path differs from build receipt: {path}')
    return str(path), value


def client_info():
    path = Path(os.environ.get('VOX_DATA', ''))
    if not path.is_absolute() or path.resolve() != DATA:
        raise ValueError('set an absolute VOX_DATA before import')
    from . import live, transcriber
    if not callable(transcriber.Transcriber.transcribe_file) or not callable(live.Session.accept_audio):
        raise RuntimeError('resident or live client unavailable')
    if (STUDY['model'], STUDY['revision'], STUDY['delay'], STUDY['hash_sha256']) != (
            MODEL, REV, DELAY, FILES['model.safetensors']):
        raise ValueError('model contract differs from manifests/study.json')
    return dict(root=str(ROOT), client=transcriber.__file__, live=live.__file__,
                python=platform.python_version(), revision=revision(), data=str(DATA),
                lock_sha256=digest(LOCK), manifest_sha256=digest(ROOT / 'manifests/study.json'))


def check_host(role, device, driver):
    if role not in DEVICES:
        raise ValueError('unknown device role')
    if device != DEVICES[role] or not re.fullmatch(re.escape(device) + r', \d+\.\d+(?:\.\d+)?', driver):
        raise ValueError(f'expected exactly one {DEVICES[role]}; torch: {device}, nvidia-smi: {driver}')
    if role == 'release' and driver.split(', ')[1] != RELEASE_DRIVER:
        raise ValueError(f'expected release driver {RELEASE_DRIVER}; got {driver}')


def diagnose(*, role='release'):
    """Strict vector preflight for clients and harnesses; loaders verify checkpoint bytes."""
    check_settings(os.environ, role=role)
    if (platform.system(), platform.machine(), sys.version_info[:2]) != ('Linux', 'x86_64', (3, 12)):
        raise RuntimeError(f'requires Linux x86_64, Python 3.12 and one {DEVICES[role]}')
    if Path(sys.prefix).resolve() != (ROOT / '.venv').resolve():
        raise RuntimeError('use scripts/setup.sh and scripts/dist-python.sh')
    info = client_info()
    if not re.fullmatch('[0-9a-f]{40}', info['revision']):
        raise ValueError('missing source commit')
    import torch
    device = require_gpu()
    driver = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'],
                                     text=True, timeout=20).strip()
    check_host(role, device, driver)
    nvcc = subprocess.check_output(['nvcc', '--version'], text=True, timeout=20).strip()
    nsys = subprocess.check_output(['nsys', '--version'], text=True, timeout=20).strip()
    if ('V13.2.86' not in nvcc or STUDY['nsight_systems'] not in nsys
            or str(torch.__version__) != STUDY['torch'] or torch.version.cuda != '13.2'
            or (torch.backends.cudnn.version() or 0) // 10000 != 9):
        raise RuntimeError('expected nvcc 13.2.86, nsys 2025.6.3.541, torch 2.15.0+cu132 and cuDNN 9')
    for line in LOCK.read_text().splitlines():
        name, version = line.split('==')
        if metadata.version(name) != version:
            raise RuntimeError(f'expected {line}; repeat scripts/setup.sh in a fresh extraction')
    from .runtime import configure, hf
    configure()
    import _vox
    extension, value = checked_extension(ROOT, _vox.__file__)
    plan = _vox.Plan(3).info()
    check_plan(plan, role=role)
    if plan['sm_count'] != torch.cuda.get_device_properties(0).multi_processor_count:
        raise RuntimeError('torch and loaded decoder disagree on SM count')
    mm = torch.backends.cuda.matmul
    return dict(**info, role=role, device=device, visible_gpus=torch.cuda.device_count(), driver=driver,
                compute_capability=list(torch.cuda.get_device_capability()),
                torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                nvcc=nvcc, nsys=nsys, plan=plan, factor=plan['grid'] // plan['sm_count'],
                build_flags=dict(VOX_FILE_POLICY=plan['file_policy'], VOX_PHASES=plan['phases']),
                model_source_sha256=digest(hf.__file__),
                math=dict(tf32=mm.allow_tf32, reduced_precision=mm.allow_bf16_reduced_precision_reduction),
                extension=extension, binary_sha256=value, build_script_sha256=digest(ROOT / 'scripts/build.sh'),
                model=MODEL, model_revision=REV, delay_ticks=DELAY)


def first_transcript(start, streaming, role):
    import torch
    from .runtime import pcm
    from .transcriber import Transcriber
    row, path = next(cases('debug'))
    torch.cuda.reset_peak_memory_stats()
    before = perf_counter()
    if streaming:
        from .online import LiveTranscriber
        commits = []

        def receive(update):
            if update.kind == 'commit' and update.text.strip() and not update.draining:
                commits.append((fed, perf_counter()))

        engine = LiveTranscriber(decoder='full', audio='eager', delay_ms=480, factor=3)
        with engine.create_streaming_session(on_text=receive) as session:
            check_plan(session.backend.plan, role=role)
            torch.cuda.synchronize()
            ready = perf_counter()
            samples = pcm(path)
            fed = 0
            for i in range(0, len(samples), 320):
                fed += session.accept_audio(samples[i:i+320], 16000)
                session.decode()
            result = session.finish()
            torch.cuda.synchronize()
            first = perf_counter()
        if (not commits or commits[0][0] >= len(samples) or not result.final or result.unconsumed_samples
                or result.samples != len(samples) or result.stop_reason not in ('eos', 'audio-cap')):
            raise RuntimeError(f'no pre-EOF word or incomplete stream: {result}')
        text = result.text
        checks = dict(mode='unpaced-stream', stop_reason=result.stop_reason, decisions=result.decisions,
                      samples_fed_at_first_commit=commits[0][0], first_commit_ms=1000 * (commits[0][1] - ready))
    else:
        engine = Transcriber()
        torch.cuda.synchronize()
        ready = perf_counter()
        text = engine.transcribe_file(path)
        torch.cuda.synchronize()
        first = perf_counter()
        samples = pcm(path)
        if engine.transcribe(samples) != text:
            raise RuntimeError('file and PCM transcripts differ')
        checks = dict(mode='offline-file', pcm_equal=True)
    if len(samples) != row['samples'] or re.findall(r'\w+', text.upper()) != row['text'].split():
        raise RuntimeError(f'debug reference mismatch: {text!r}')
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return dict(**checks, clip=row['id'], clip_sha256=row['sha256'], text=text,
                load_verify_ms=1000 * (ready - before), first_request_ms=1000 * (first - ready),
                doctor_to_first_text_ms=1000 * (first - start),
                peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(),
                device_used_after_checks_bytes=total - free,
                peak_process_rss_bytes=1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=DEVICES, default='release', help='release: 5090; development: PRO only')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--import-only', action='store_true', help='CPU: client and manifests only')
    group.add_argument('--build-only', action='store_true', help='inspect the Linux GPU build before downloading weights')
    group.add_argument('--transcribe', action='store_true', help='run public debug speech as a file and PCM')
    group.add_argument('--stream', action='store_true', help='feed public debug speech in unpaced 20 ms chunks')
    args = parser.parse_args()
    if args.import_only:
        print(json.dumps(dict(check='import-only', **client_info())))
        return
    info = diagnose(role=args.role)
    if args.build_only:
        print(json.dumps(dict(check='build-only', **info), indent=2, allow_nan=False))
        return
    if args.transcribe or args.stream:
        # The resident loader checks all files during initialization, inside the timer.
        info['transcription'] = first_transcript(start, args.stream, args.role)
    else:
        check_model()
    info['verified_sha256'] = FILES
    print(json.dumps(info, indent=2, allow_nan=False))


if __name__ == '__main__':
    try:
        main()
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f'doctor: {exc}; see docs/install.md')
