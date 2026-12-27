"""Decompose a predeclared debug failure without changing the oracle or tolerances."""
import argparse
import torch
from vox.assets import cases,RUN,identity,save
from vox.runtime import Study,Native,encode,reference,CACHED,L,D,K,V
from .validate import cyclic_source,fill,tapped,error


def state_to(study, clip, ids, p):
    seen=(0,38,39,127,1023,4095,8190,8191,8192,8193,16383,16384,16385)
    cur,s=0,None
    for pos in sorted(set(seen)|{p}):
        s=fill(study.model,clip,ids,pos,study.t_cond,begin=cur,state=s)
        tokens,audio=cyclic_source(clip,ids,pos,1)
        if pos==p:return s,int(tokens.item()),audio[0,0]
        s=reference(study.model,tokens,audio,study.t_cond,s.cache if s else None)
        cur=pos+1


def stat(a,b):
    return dict(**error(a,b),count=int((a!=b).sum()),size=a.numel())


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--factor',type=int,default=3)
    ap.add_argument('--position',type=int,default=16383)
    ap.add_argument('--capture',action='store_true')
    ap.add_argument('--out',default='drift.json')
    opt=ap.parse_args()
    s=Study(opt.factor)
    row,path=list(cases('debug'))[-1]
    clip=encode(s.model,s.processor,path)
    ids=s.run('stock',projected=clip)['ids']
    p=opt.position
    state,token,audio=state_to(s,clip,ids,p)
    e=Native(s.weights,opt.factor,True)
    e.start(state.cache,token,p);e.stage(audio)
    e.step('full',p)
    torch.cuda.synchronize()
    if opt.capture:torch.cuda.profiler.start()
    teacher,hidden,kv=tapped(s.model,audio,token,s.t_cond,state.cache)
    torch.cuda.synchronize()
    if opt.capture:torch.cuda.profiler.stop()
    values=[]
    for layer in range(L):
        a=stat(e.tap[layer],hidden[layer]);k=stat(e.kv_row(p%8192)[layer,0],kv[layer,0]);v=stat(e.kv_row(p%8192)[layer,1],kv[layer,1]);
        values.append(dict(layer=layer,k=k,v=v,hidden=a))
        print(layer,f"hidden {a['rel_l2']:.6f} ({a['count']}) K {k['rel_l2']:.6f} ({k['count']}) V {v['rel_l2']:.6f} ({v['count']})")
    save(RUN/opt.out,dict(**identity(),clip=row['id'],position=p,token=token,forced=True,layers=values,logits=stat(e.logits,teacher.logits)))


if __name__=='__main__':main()
