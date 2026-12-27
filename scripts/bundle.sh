#!/usr/bin/env bash
# Produce a private local release archive from tracked code and reviewable results only.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -z $(git status --porcelain) ]] || { echo 'Commit the intended files first' >&2; exit 2; }
rev=$(git rev-parse HEAD)
name=voxtral-megakernel-${rev:0:12}.tar.gz
mkdir -p .artifacts
out=$(mktemp -d "$PWD/.artifacts/bundle.XXXXXXXX")
trap 'rm -f "$out/.revision"' EXIT
printf '%s\n' "$rev" >"$out/.revision"
git archive --format=tar.gz --prefix=voxtral-megakernel/ --add-file="$out/.revision" -o "$out/$name" HEAD
python3 - "$out/$name" "$rev" <<'PY'
from pathlib import Path,PurePosixPath
import hashlib,sys,tarfile
archive=Path(sys.argv[1]);prefix='voxtral-megakernel'
with tarfile.open(archive,mode='r:gz') as t:
    names=set()
    for m in t:
        p=PurePosixPath(m.name)
        if m.name in names or p.is_absolute() or '..' in p.parts or p.parts[0]!=prefix or not(m.isdir() or m.isfile()):
            raise SystemExit('invalid member: '+m.name)
        names.add(m.name)
        if set(p.parts)&{'.build','.data','.venv','.artifacts','.env','.runs','.git'} or p.suffix in {'.so','.wav','.flac','.bin','.o','.safetensors','.pt','.sqlite','.nsys-rep','.ncu-rep','.tgz'}:
            raise SystemExit('excluded member: '+m.name)
    if t.extractfile(prefix+'/.revision').read().decode().strip()!=sys.argv[2]:raise SystemExit('wrong source revision')
    for name in ['README.md','LICENSE','VALIDATION.md','cuda/decoder.cu','cuda/attention.cuh',
                 'docs/report.md','docs/explorer.html','docs/file-retest.md','docs/file-retest.html',
                 'docs/short-attention.svg','results/retest/decoder/comparison.json',
                 'results/pro/decoder/comparison.json','results/retest/files/timings.jsonl',
                 'results/archives.json','results/retest/production-memcheck.log']:
        if prefix+'/'+name not in names:raise SystemExit('missing '+name)
with archive.open('rb') as f:value=hashlib.file_digest(f,'sha256').hexdigest()
archive.with_suffix(archive.suffix+'.sha256').write_text(value+'  '+archive.name+'\n')
print(archive, value, len(names),'members')
PY
