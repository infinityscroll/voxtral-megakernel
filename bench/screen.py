"""Development-only resident grid choice, disabled until the actual smoke and direct trace pass."""
import math
from statistics import median
import torch
from vox.assets import RUN,identity,save,cases,load
from vox.runtime import Study,Native
from .compare import fixture,events,STUDY
from .validate import cyclic_source,fill


@torch.inference_mode()
def main():
    claimed=identity()
    for check in ('smoke','trace-full'):
        meta=load(RUN/(check+'.json'))
        if meta.get('status')!='PASS' or any(meta.get(k)!=v for k,v in claimed.items()):
            raise RuntimeError('qualify and prove full step first')
    study=Study(1)
    cap=study.native.plan.info()['active_per_sm']
    factors=list(range(1,min(3,cap)+1))
    engines={i:Native(study.weights,i) for i in factors}
    row,projected,ids=fixture(study,'calibration')
    records=[]
    for label,start in STUDY['buckets'].items():
        cache=fill(study.model,projected,ids,start,study.t_cond).cache
        source=cyclic_source(projected,ids,start,16)
        expected=None
        for rep in range(-1,4):
            rotation=rep%len(factors)
            for n in factors[rotation:]+factors[:rotation]:
                study.native=engines[n]
                ms,choices=events(study,'full',cache,source,start,16)
                if expected is None:expected=choices
                if choices!=expected:raise AssertionError('grid changed output')
                if rep>=0:records.append(dict(bucket=label,rep=rep,factor=n,ms=ms))
    scores={n:median(math.log(median(r['ms'])) for r in records if r['factor']==n) for n in factors}
    selected=min(scores,key=scores.get)
    result=dict(**claimed,status='PASS',scope='calibration, not held-out performance',clip=row['id'],
                measurements=records,selected=selected,attributes={str(n):e.plan.info() for n,e in engines.items()})
    save(RUN/'screen.json',result)
    print('median ms by grid:',{k:math.exp(v) for k,v in scores.items()},'selected',selected)


if __name__=='__main__':main()
