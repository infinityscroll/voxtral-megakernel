"""Only public, revision-pinned inputs. Never evaluate downloaded code or deserialize pickle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request

from .contract import CONFIG_SHA256, MODEL, REV, verify_configs

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('VOX_DATA', ROOT/'.data')).resolve()
RUN = Path(os.environ.get('VOX_RUN', ROOT/'.runs/current')).resolve()
MODEL_DIR = DATA/'model'
FILES = dict(CONFIG_SHA256, **{
    'tekken.json': '8434af1d39eba99f0ef46cf1450bf1a63fa941a26933a1ef5dbbf4adf0d00e44',
    'model.safetensors': 'e745e4902df6a4c48f29f2f8dc1f6d0fb4cc73c7156bc45923451a5bcdfcd1d6',
})


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(p)


def revision():
    if (ROOT/'.revision').exists(): return (ROOT/'.revision').read_text().strip()
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()


def require_gpu():
    import torch
    if platform.system()!='Linux' or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('one Linux NVIDIA GPU required')
    name=torch.cuda.get_device_name()
    if torch.cuda.get_device_capability()!=(12,0) or not (name.startswith('NVIDIA RTX PRO 6000 Blackwell') or name=='NVIDIA GeForce RTX 5090'):
        raise RuntimeError('unapproved GPU: '+name)
    torch.cuda.init()
    return name


def identity():
    import _vox
    return dict(device=require_gpu(),revision=revision(),binary_sha256=digest(_vox.__file__),model_revision=REV)


def fetch(url,dst,expected):
    if dst.exists():
        if digest(dst)!=expected: raise ValueError(f'checksum failure: {dst}; move aside manually')
        return
    dst.parent.mkdir(parents=True,exist_ok=True)
    for i in range(3):
        with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as f:
            tmp=Path(f.name)
        try:
            with urllib.request.urlopen(url,timeout=180) as response, tmp.open('wb') as f:
                shutil.copyfileobj(response,f,4<<20)
            if digest(tmp)!=expected: raise ValueError('bad bytes for '+dst.name)
            os.link(tmp,dst)
            return
        except (OSError,ValueError):
            if i==2: raise
            time.sleep(2**i)
        finally: tmp.unlink(missing_ok=True)


def check_model():
    verify_configs(MODEL_DIR)
    for f,h in FILES.items():
        if digest(MODEL_DIR/f)!=h: raise ValueError('checksum mismatch: '+f)


def models(metadata=False):
    if not metadata: require_gpu()
    for name,h in FILES.items():
        if metadata and name.endswith('.safetensors'): continue
        fetch(f'https://huggingface.co/{MODEL}/resolve/{REV}/{name}', MODEL_DIR/name,h)
        print('verified',name,h,flush=True)
    verify_configs(MODEL_DIR)


def cases(*splits):
    for row in load(ROOT/'manifests/audio.json')['clips']:
        if row['split'] in splits:
            p=DATA/row['file']
            if digest(p)!=row['sha256']: raise ValueError(row['id'])
            yield row,p


def audio():
    config=load(ROOT/'manifests/audio.json')
    archive=config['archives']['dev-clean']
    items={r['id']+'.flac':r for r in config['clips']}
    for file,r in items.items():
        if r['file']!='audio/'+file or not all(x.isdigit() for x in r['id'].split('-')):
            raise ValueError(file)
    if any(not (DATA/r['file']).exists() for r in items.values()):
        cache=DATA/'dev-clean.tar.gz'
        fetch(archive['url'],cache,archive['sha256'])
        (DATA/'audio').mkdir(parents=True,exist_ok=True)
        with tarfile.open(cache,'r|gz') as tar:
            for member in tar:
                name=Path(member.name).name
                if name not in items or not member.isfile(): continue
                row=items[name]; dest=DATA/row['file']
                if dest.exists(): continue
                if member.size>8<<20: raise ValueError(name)
                data=tar.extractfile(member).read()
                if hashlib.sha256(data).hexdigest()!=row['sha256']: raise ValueError(name)
                with dest.open('xb') as fp: fp.write(data)
    print('verified',len(list(cases('calibration','debug','validation'))),'public FLAC files')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('target',choices=['metadata','audio','model'])
    a=ap.parse_args()
    if a.target=='audio': audio()
    else: models(a.target=='metadata')
