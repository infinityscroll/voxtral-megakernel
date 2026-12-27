"""Debug-only reduction experiments. The validation speakers are never read."""
import argparse
import importlib.util
import torch
from vox.assets import cases,save,ROOT,RUN,digest,identity
from vox.runtime import Study,Native,encode,prefill,CACHED,time_vector,pack,prompt,set_trial_weights
from .validate import fill,tapped,measure,cyclic_source


def plan(name):
    if name=='base':
        import _vox
        return _vox.Plan(3),digest(_vox.__file__)
    path,=(ROOT/'.build'/('trial-'+name)).glob('_vox*.so')
    spec=importlib.util.spec_from_file_location(name+'._vox',path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj.Plan(3),digest(path)


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('trials',nargs='+')
    a=ap.parse_args()
    s=Study(3)
    row,path=list(cases('debug'))[-1]
    clip=encode(s.model,s.processor,path)
    ids=s.run('stock',projected=clip)['ids']
    results=dict(**identity(),variants={},clip=row['id'])
    arms={};layouts={}
    for trial in a.trials:
        engine=Native(s.weights,3,True);engine.plan,sha=plan(trial)
        set_trial_weights(engine,s,layouts)
        arms[trial]=engine
        results['variants'][trial]=dict(sha256=sha,attributes=engine.plan.info(),steps=[])
    out=RUN/f'{a.name}.json'
    def summarize():
        save(out,results)
        for label,r in results['variants'].items():
            print(label, [(i['kind'],i['p'],i['failed']) for i in r['steps'] if i['failed']][:10],
                [round(max(i[k]['rel_l2'] for i in r['steps']),5) for k in ('hidden','key','value')],flush=True)
    tc=s.t_cond
    state=prefill(s.model,clip,tc)
    for e in arms.values():e.start(state.cache,int(state.logits.argmax()),CACHED)
    def compare(kind,p,token,x,prev):
        for e in arms.values():
            if kind!='chain':
                if p:e.start(prev.cache,token,p)
                else:e.set_cursor(token,0)
            else:e.ctrl[0].fill_(token)
            e.stage(x);e.step('full',p)
        teacher,h,kv=tapped(s.model,x,token,tc,prev.cache if prev is not None else None)
        for label,e in arms.items():
            item=measure(p,teacher,h,kv,e,'full');item['kind']=kind
            results['variants'][label]['steps'].append(item)
        return teacher
    for p in range(39,71):state=compare('chain',p,int(state.logits.argmax()),clip[0,p],state)
    summarize()
    for delay in (6,30):
        tc=time_vector(s.model,delay)
        if delay!=6:
            gain=pack(s.model,delay)[2]
            s.weights[2].copy_(gain)
        begin=0;state=None
        for p in sorted({0,len(prompt(delay))-1,len(prompt(delay)),127,1023,4095,8190,8191,8192,8193,16383,16384,16385}):
            state=fill(s.model,clip,ids,p,tc,delay,begin,state)
            tok,x=cyclic_source(clip,ids,p,1,delay)
            state=compare(str(delay),p,int(tok.item()),x[0,0],state);begin=p+1
        summarize()


if __name__=='__main__':main()
