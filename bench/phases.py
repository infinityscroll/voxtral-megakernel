"""Diagnostic build only. CTA 0's phase timings include barrier completion.
These extra instructions change register allocation. Never use them for the
latency, correctness, or one-launch claim.
"""
from statistics import median

import torch
from vox.assets import RUN,save,identity
from vox.runtime import Study,Native
from .compare import fixture,STUDY
from .validate import cyclic_source,fill


@torch.inference_mode()
def main():
    study=Study(3)
    e=Native(study.weights,3,tap=True)
    if not e.plan.info().get('phases'):
        raise RuntimeError('use the explicitly instrumented diagnostic build')
    row,clip,ids=fixture(study,'calibration')
    names=['QKV','scores','softmax + V','attention out','gate + up','down']
    result=dict(**identity(),clip=row['id'],attributes=e.plan.info(),phases=names,
                scope='diagnostic globaltimer deltas on CTA 0, including barrier; ns',groups={})
    for bucket,p in STUDY['buckets'].items():
        state=fill(study.model,clip,ids,p,study.t_cond)
        tokens,audio=cyclic_source(clip,ids,p,11)
        e.start(state.cache,int(tokens[0,0]),p)
        stamps=[]
        for i in range(11):
            e.stage(audio[0,i]);e.ctrl[0].copy_(tokens[0,i]);e.step('full',i+p)
            if i>=3:stamps.append(e.tap[:,-28:].view(torch.int64).clone())
        t=torch.stack(stamps).diff(dim=-1).reshape(-1,6).cpu()
        if (t<=0).any():raise ValueError('invalid timing data')
        result['groups'][bucket]=t.tolist()
        print(bucket,dict(zip(names,[round(median(a)/1000,2) for a in t.t().tolist()])),flush=True)
    save(RUN/'diagnostic-phases.json',result)


if __name__=='__main__':main()
