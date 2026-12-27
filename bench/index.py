"""Check the real BF16 checkpoint layout without allocating the weights."""
import argparse
import hashlib
import json
import math
import struct
import urllib.request
from pathlib import Path
import torch
from transformers import AutoConfig,VoxtralRealtimeForConditionalGeneration
from vox.assets import MODEL,REV,MODEL_DIR,ROOT,save,load,verify_configs


def header():
    url=f'https://huggingface.co/{MODEL}/resolve/{REV}/model.safetensors'
    def fetch(a,b):
        req=urllib.request.Request(url,headers={'Range':f'bytes={a}-{b}'})
        with urllib.request.urlopen(req,timeout=45) as response:
            if response.status!=206 or not response.headers['Content-Range'].startswith(f'bytes {a}-{b}/'):
                raise ValueError('header range not supported')
            return response.read(b-a+1)
    size=struct.unpack('<Q',fetch(0,7))[0]
    if not 0<size<2**21:raise ValueError('invalid header length')
    return fetch(8,7+size)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--header',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    opts=ap.parse_args()
    raw=opts.header.read_bytes() if opts.header else header()
    stamp=hashlib.sha256(raw).hexdigest()
    if stamp!=load(ROOT/'manifests/study.json')['header_sha256']:raise ValueError('weight index SHA')
    verify_configs(MODEL_DIR)
    original=json.loads(raw)
    tensors={('model.'+k.replace('language_model.model.','language_model.')):v
             for k,v in original.items() if k!='__metadata__'}
    cfg=AutoConfig.from_pretrained(str(MODEL_DIR),local_files_only=True,trust_remote_code=False)
    with torch.device('meta'):model=VoxtralRealtimeForConditionalGeneration(cfg)
    state=model.state_dict()
    if set(state)-set(tensors)!={'lm_head.weight'} or set(tensors)-set(state):raise ValueError('key mismatch')
    if model.lm_head.weight is not model.model.language_model.embed_tokens.weight: raise ValueError('untied head')
    count=0
    for name,v in tensors.items():
        a,b=v['data_offsets']; n=math.prod(v['shape'])
        if v['dtype']!='BF16' or list(state[name].shape)!=v['shape'] or b-a!=2*n: raise ValueError(name)
        count+=n
    out=dict(status='PASS',scope='metadata only; no parameter values loaded',revision=REV,header_sha256=stamp,
             tensor_count=len(tensors),bf16_elements=count,tied_head=True,bytes_in_header=len(raw))
    save(opts.out,out);print(out)


if __name__=='__main__':main()
