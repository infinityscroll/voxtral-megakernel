"""CPU-side file and proof checks. Never turn incomplete benchmark rows into a win."""
import math
import re
from statistics import median
import unicodedata

from vox.assets import load
from vox.stream import word_error_rate,quantiles


def normalize(text):
    # Declared English convention, *not* the Whisper normalizer: preserve numeric
    # spelling and internal apostrophes. Keep per-utterance boundaries for WER.
    text=unicodedata.normalize('NFKC',text).casefold().replace('’',"'")
    return ' '.join(re.findall(r"[^\W_]+(?:'[^\W_]+)*",text))


def validate_gate(folder,meta):
    for label in ['correctness','trace-full','trace-layerwise','trace-graph','trace-graph-layer']:
        r=load(folder/(label+'.json'))
        if any(r.get(k)!=v for k,v in meta.items()): raise ValueError('unbound evidence: '+label)
        if label=='correctness':
            if r['status']!='PASS' or r.get('position_guard')!='PASS' or r['failures'] or len(r['chain'])!=32 or len(r['greedy'])<2:
                raise ValueError('incomplete correctness gate')
            if any(d['failed'] for d in r['chain']+r['records']): raise ValueError('numeric gate')
            for delay in (6,30):
                for mode in ('full','layerwise','graph','graph-layer'):
                    observed={d['p'] for d in r['records'] if d.get('delay')==delay and d['mode']==mode}
                    if not {0,127,1023,4095,8190,8191,8192,8193,16383,16384,16385,131070,131071}<=observed:
                        raise ValueError('missing wraparound coverage')
        elif label=='trace-full':
            if r['status']!='PASS' or r['kernels']!=r['steps'] or not r['direct'] or r['steps']<2:
                raise ValueError('not a direct launch trace')
        elif r['status']!='REJECTED_CONTROL' or r['direct']:
            raise ValueError('negative control accepted')
    for tool in ('memcheck','synccheck','production-memcheck','production-synccheck'):
        if 'ERROR SUMMARY: 0 errors' not in (folder/(tool+'.log')).read_text():
            raise ValueError('missing sanitizer gate: '+tool)


def validate_files(records,study,manifest,meta):
    modes=study['arms']
    clips=[c for c in manifest['clips'] if c['split']=='validation']
    by_id={c['id']:c for c in clips}
    if len(clips)!=32 or len({c['speaker'] for c in clips})!=32:raise ValueError('incomplete validation set')
    rows={}
    for r in records:
        if any(r.get(k)!=v for k,v in meta.items()): raise ValueError('mixed output identity')
        name,cid,rep=r['mode'],r['clip_id'],r['rep']
        k=(name,cid,rep)
        if (name not in modes or cid not in by_id or k in rows or type(rep) is not int or
                not 0<=rep<study['file_passes'] or not 0<r['latency_ms']<math.inf or
                r['sha256']!=by_id[cid]['sha256'] or normalize(by_id[cid]['text'])!=r['reference'] or
                normalize(r['text'])!=r['normalized'] or r['order']!=(modes.index(name)-list(by_id).index(cid)-rep)%len(modes)):
            raise ValueError('invalid timing row')
        if r['positions']!=list(range(39,39+r['cached_steps'])) or len(r['ids'])!=r['cached_steps']+1:
            raise ValueError('inconsistent steps')
        rows[k]=r
    if len(rows)!=len(modes)*32*study['file_passes']:raise ValueError('missing passes')
    issues=[]
    summaries={}
    for name in modes:
        cases=[]; samples=[]
        for cid in by_id:
            original=rows['stock',cid,0]
            current=[rows[name,cid,r] for r in range(study['file_passes'])]
            for r in current:
                if r['ids']!=original['ids'] or r['text']!=original['text']:
                    issues.append([name,cid,r['rep'],'transcript or ID change'])
            cases.append((current[0]['reference'],current[0]['normalized']))
            samples.append(median(r['latency_ms'] for r in current))
        summaries[name]=dict(file_median_ms=median(samples),nearest_rank_ms=quantiles(samples),
                             **word_error_rate(cases))
    return dict(**meta,arms=summaries,status='FAIL' if issues else 'PASS',errors=issues)
