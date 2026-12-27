"""Production-shape memory and graph dynamic-state smoke. No real-model claim."""
from statistics import median
import torch
from vox.runtime import B,D,Q,K,F,L,V,R,MODES,Native,configure
from vox.assets import identity,save,RUN


@torch.inference_mode()
def main():
    configure()
    torch.manual_seed(2602)
    def random(*shape): return torch.empty(shape,device='cuda',dtype=B).normal_(0,.003)
    weights=(random(V,D),random(L,D*(2*Q+2*K+3*F)),torch.ones(3*L+1,D,device='cuda',dtype=B),random(131072,R))
    base=Native(weights)
    info=base.plan.info()
    report=dict(**identity(),scope='synthetic BF16 dynamic-state test; not model latency',hardware=info,runs=[])
    audio=random(4,D)
    truth=None
    for factor in sorted({1,info['active_per_sm']}):
        engine=Native(weights,factor)
        for graph in ('graph','graph-layer'):
            engine.capture(graph)
        for name in ('full','layerwise','graph','graph-layer'):
            engine.kv.fill_(torch.nan)
            engine.set_cursor(1,0)
            raw=[]
            for pos in range(4):
                engine.stage(audio[pos]);engine.step(name,pos)
                if int(engine.ctrl[1])!=pos+1 or int(engine.ctrl[0])!=int(engine.logits.argmax()):
                    raise ValueError('stale graph inputs or wrong greedy result')
                raw.append(engine.logits.clone())
            if not engine.kv[:,:,:4].isfinite().all() or not engine.kv[:,:,4:].isnan().all():
                raise ValueError('invalid KV writes')
            got=torch.stack(raw)
            if not got.isfinite().all() or torch.equal(got[0],got[1]):raise ValueError('degenerate logits')
            if truth is None: truth=(got,engine.kv[:,:,:4].clone())
            if not torch.equal(got,truth[0]) or not torch.equal(engine.kv[:,:,:4],truth[1]):
                raise ValueError('full/partial/graph mismatch')
            # p wraps; only the current physical slot may change. Synthetic prefix.
            engine.kv.zero_();engine.set_cursor(11,8193)
            engine.step(name,8193)
            if (int(engine.ctrl[1])!=8194 or engine.kv[:,:,:1].count_nonzero()
                or engine.kv[:,:,2:].count_nonzero() or not engine.kv[:,:,1].count_nonzero()):
                raise ValueError('ring mismatch')
            print(factor,name,'PASS',flush=True)
            report['runs'].append(dict(factor=factor,mode=name,positions=[0,1,2,3,8193]))
    save(RUN/'device-smoke.json',dict(**report,status='PASS'))


if __name__=='__main__':main()
