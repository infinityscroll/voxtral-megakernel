"""Bind the CPU-only launch verifier to an actual audio/token log."""
import argparse
import sqlite3
from pathlib import Path
from vox.assets import digest,load,save
from vox.trace import audit


def summarize(stem):
    log,raw,export=[stem.with_suffix(s) for s in ('.json','.nsys-rep','.sqlite')]
    meta=load(log)
    if not raw.stat().st_size or not export.stat().st_size: raise ValueError('empty trace')
    steps=meta['cached_steps']
    if (steps<2 or len(meta['ids'])!=steps+1 or meta['positions']!=list(range(39,39+steps))
            or meta['mode']!=stem.name or 2 in meta['ids'][:-1]): raise ValueError('wrong token log')
    summary={k:meta[k] for k in ('mode','binary_sha256','revision','device','model_revision','factor','clip_sha256')}
    summary.update(raw_sha256=digest(raw),sqlite_sha256=digest(export),token_sha256=digest(log),steps=steps)
    with sqlite3.connect(export.resolve().as_uri()+'?mode=ro',uri=True) as db:
        db.execute('PRAGMA trusted_schema=OFF')
        summary['schema']=dict(db.execute('SELECT name,value FROM META_DATA_EXPORT')).get('EXPORT_SCHEMA_VERSION')
        summary['nsys']=dict(db.execute('SELECT name,value FROM META_DATA_EXPORT')).get('EXPORT_PRODUCT_VERSION')
        try:
            count=audit(db,meta['positions'])
            summary.update(status='PASS',direct=True,kernels=count)
        except ValueError as exc:
            summary.update(status='FAIL',direct=False,reason=str(exc))
        if meta['mode']!='full':
            if summary['direct']: raise ValueError('control incorrectly accepted')
            expected='graph API' if meta['mode'].startswith('graph') else 'exactly one direct'
            if expected not in summary['reason']: raise ValueError(summary['reason'])
            summary['status']='REJECTED_CONTROL'
    return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stem',type=Path)
    args=ap.parse_args()
    result=summarize(args.stem)
    save(args.stem.parent.parent/('trace-'+args.stem.name+'.json'),result)
    print(result)
    if result['status']=='FAIL': raise SystemExit(1)
