"""Offline checks for the production contract and evidence gates, not hardware tests."""
from copy import deepcopy
import unittest
from pathlib import Path
import tempfile
from vox.assets import ROOT, load, save
from vox.contract import REAL, prompt, traffic
from bench.metrics import normalize, validate_files, validate_gate


class StudyTest(unittest.TestCase):
    def test_warp_coverage(self):
        # Rotary mates are computed by the same warp. Row addresses must not overlap V.
        q,k,r=REAL.q,REAL.kv,REAL.head_dim
        rows=[]
        for i in range((q+k)//2):
            j=(i//(r//2))*r+i%(r//2)
            rows.extend([j,j+r//2])
        rows.extend(range(q+k,q+2*k))
        self.assertEqual(sorted(rows),list(range(q+2*k)))
        self.assertTrue(all(n%256==0 for n in [REAL.width,q,REAL.ffn]))
        self.assertGreater(traffic(39)['block_matrices']//2,2**31)

    def test_logical_ring_placement(self):
        w=REAL.window
        for p in [39,8190,8191,8192,8193,16384,16385,131071]:
            n=min(p,w-1)
            start=p-n
            physical=[(start+i)&(w-1) for i in range(n)]
            self.assertEqual(len(set(physical)),n)
            self.assertNotIn(p%w,physical)
            self.assertEqual([*physical,p%w],[(p+1-min(p+1,w)+t)%w for t in range(min(p+1,w))])

    def test_declared_controls(self):
        audio=load(ROOT/'manifests/audio.json')['clips']
        self.assertEqual(len({x['speaker'] for x in audio}),35)
        self.assertEqual(sum(c['split']=='validation' for c in audio),32)
        self.assertEqual(normalize('  CAN’T, Whisper! '),"can't whisper")
        self.assertEqual(len(prompt()),39)
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            save(p/'correctness.json',{'device':'x','status':'FAIL'})
            with self.assertRaises(ValueError): validate_gate(p,{'device':'x'})

    def test_file_gate_rejects_changed_control_id_and_missing_pass(self):
        study=load(ROOT/'manifests/study.json')
        manifest=load(ROOT/'manifests/audio.json')
        rows=[]
        for i,clip in enumerate(c for c in manifest['clips'] if c['split']=='validation'):
            norm=normalize(clip['text'])
            for j,arm in enumerate(study['arms']):
                for rep in range(study['file_passes']):
                    rows.append(dict(mode=arm,clip_id=clip['id'],sha256=clip['sha256'],text=clip['text'],
                                     reference=norm,normalized=norm,order=(j-i-rep)%len(study['arms']),
                                     rep=rep,latency_ms=5.0,ids=[32,2],positions=[39],cached_steps=1))
        self.assertEqual(validate_files(rows,study,manifest,{})['status'],'PASS')
        rows[-1]['ids'][0]=33
        self.assertEqual(validate_files(rows,study,manifest,{})['status'],'FAIL')
        with self.assertRaises(ValueError):validate_files(rows[:-1],study,manifest,{})
        with self.assertRaises(ValueError):validate_files(rows+[rows[0]],study,manifest,{})
