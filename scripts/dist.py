#!/usr/bin/env python3
"""Write a deterministic, source-only client tarball from one committed tree."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
NAME = 'voxtral-megakernel'
REQUIRED = set('''
LICENSE THIRD_PARTY.md docs/install.md
scripts/setup.sh scripts/env.sh scripts/build.sh scripts/dist-python.sh scripts/doctor.sh
cuda/bindings.cpp cuda/check.cu cuda/decoder.cu cuda/decoder.h cuda/step.cuh cuda/packet.cuh cuda/attention.cuh
manifests/audio.json manifests/study.json manifests/linux.lock
vox/__init__.py vox/assets.py vox/contract.py vox/doctor.py vox/oracle.py vox/runtime.py vox/transcriber.py
vox/application.py vox/live.py vox/online.py vox/incremental.py vox/live_features.py vox/audio_graph.py vox/fill_graph.py
vox/pcm_source.py vox/live_worker.py examples/live_pcm.py examples/realtimestt_live.py
vox/audio_ops.py vox/fused_graph.py cuda/audio_ops.cu scripts/audio-ops.sh bench/check_audio_ops.py bench/__init__.py
'''.split())


def tracked():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT)

    rev = git('rev-parse', '--verify', 'HEAD').decode().strip()
    files = {}
    for entry in git('ls-tree', '-rz', rev, '--', *sorted(REQUIRED)).split(b'\0')[:-1]:
        meta, path = entry.decode().split('\t', 1)
        mode, kind, oid = meta.split()
        if path not in REQUIRED or kind != 'blob' or mode not in ('100644', '100755'):
            raise SystemExit(f'not an allowed regular source file: {path}')
        files[path] = (int(mode[-3:], 8), git('cat-file', 'blob', oid))
    return rev, files


def package(destination, rev, files):
    if files.keys() != REQUIRED:
        raise SystemExit(f'commit the exact client sources first; mismatches: {sorted(REQUIRED ^ files.keys())}')
    files = {**files, '.revision': (0o644, (rev + '\n').encode())}
    with destination.open('xb') as stream, gzip.GzipFile('', 'wb', fileobj=stream, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode='w') as archive:
        for path, (mode, data) in sorted(files.items()):
            member = tarfile.TarInfo(f'{NAME}/{path}')
            member.mode, member.size = mode, len(data)
            archive.addfile(member, io.BytesIO(data))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='new .tar.gz file (never overwritten)')
    out = parser.parse_args().destination
    package(out, *tracked())
    print(hashlib.sha256(out.read_bytes()).hexdigest(), ' ' + out.name)
