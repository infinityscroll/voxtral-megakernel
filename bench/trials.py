"""Calibrate native scheduling while retaining both CUDA Graph controls."""
import argparse
import copy
import importlib.util
import math
from pathlib import Path
import random
from statistics import median

import torch
from vox.assets import ROOT,RUN,save,identity,digest
from vox.runtime import Study,Native,set_trial_weights
from .compare import fixture,events,STUDY,telemetry
from .validate import fill,cyclic_source


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',required=True)
    ap.add_argument('--also-graphs',action='store_true')
    ap.add_argument('--layers',action='store_true')
    ap.add_argument('variants',nargs='+',help='trial name followed by colon and factor')
    args=ap.parse_args()
    out=RUN/(args.name+'.json')
    if out.exists():raise FileExistsError(out)
    study=Study(3)
    study.capture()
    row,clip,ids=fixture(study,'calibration')
    specs={};cache={};engines={};layouts={}
    for spec in args.variants:
        name,factor=spec.split(':')
        if name not in cache:
            import _vox
            if name=='base':cache[name]=(_vox,digest(_vox.__file__))
            else:
                so,=(ROOT/'.build'/('trial-'+name)).glob('_vox*.so')
                desc=importlib.util.spec_from_file_location(name+'._vox',so)
                lib=importlib.util.module_from_spec(desc);desc.loader.exec_module(lib)
                cache[name]=(lib,digest(so))
        mod,sha=cache[name]
        obj=copy.copy(study.native)
        obj.plan=mod.Plan(int(factor))
        set_trial_weights(obj,study,layouts)
        obj.graphs={}
        specs[spec]=dict(sha256=sha,capacity=obj.plan.info())
        engines[spec]=(obj,'full')
        if args.also_graphs and name!='base':
            obj.capture('graph')
            engines['graph-'+spec]=(obj,'graph')
        if args.layers:
            obj.capture('graph-layer')
            engines['captured-layers-'+spec]=(obj,'graph-layer')
            engines['direct-layers-'+spec]=(obj,'layerwise')
    if not args.layers:
        engines['graph']=(study.native,'graph')
        engines['graph-layer']=(study.native,'graph-layer')
    rng=random.Random(2602)
    samples=[]
    report=dict(**identity(),variants=specs,measurements=samples,clip_id=row['id'],scope='tuning, not final evaluation',status='INCOMPLETE')
    for bucket,p in STUDY['buckets'].items():
        initial=fill(study.model,clip,ids,p,study.t_cond)
        tape=cyclic_source(clip,ids,p,20)
        expected=None
        for rep in range(-1,5):
            order=list(engines);rng.shuffle(order)
            for label in order:
                study.native,mode=engines[label]
                ms,pred=events(study,mode,initial.cache,tape,p,20)
                if expected is None: expected=pred
                if expected!=pred: raise AssertionError('candidate changed IDs: '+label)
                if rep>=0:samples.append(dict(label=label,bucket=bucket,rep=rep,ms=ms))
        print(bucket,{key:round(median(v for s in samples if s['bucket']==bucket and s['label']==key for v in s['ms']),4) for key in engines},flush=True)
        save(out,report)
    scores={m:median(math.log(median(b['ms'])) for b in samples if b['label']==m) for m in engines}
    report['winner']=min(specs,key=scores.get)
    report['status']='PASS'
    save(out,report)
    print('fastest direct:',report['winner'],flush=True)


if __name__=='__main__':main()
