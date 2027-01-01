import sys,os,json,time,itertools
from pathlib import Path
V=Path(__file__).resolve().parent
W=V.parents[1]
O=W.parent/'outputs'/'Day5_Supplementary'/'Windows'
D=W/'day3'
sys.path[:0]=[str(D),str(W/'causal_model')]
import design as b
F=b.FOLDS[1:]
S=[42,43,45]
A=['Silver','MGCC']+[st for st in b.SITES if st not in ('Silver','MGCC')]
M='CNN_GRU'
groups=[(f,s,w) for s in S for f in F for w in [3,5]]
def root(f,s,w):
    return b.run(f,s) if w==1 else V/'runs'/str(w)/f/str(s)
def locked(f,s,w):
    r=root(f,s,w)
    plan=b.rd(r/'plan.json')
    b.guard(plan)
    recs={}
    for st in A:
        check(f,s,w,st,'fit')
        recs[b.key(M,st)]=b.sha(b.rc(r,'fit',M,st))
    b.save_once(r/'checkpoints_locked.json',dict(receipts=recs,plan_hash=b.sha(r/'plan.json'),smoke=False))
def check(f,s,w,st,phase):
    r=root(f,s,w)
    rec=b.verify_receipt(r,phase,M,st,s)
    comp=b.rd(b.rc(root(f,s,1),phase,M,st))
    assert rec['parameters']==comp['parameters']==113478
    assert rec['prefix_hash']==comp['prefix_hash'] and rec['n']==comp['n']
    if w!=1:
        assert rec['width']==w
    return rec
def verify_plan(r):
    p=b.rd(r/'plan.json')
    f,s,w=p['fold'],p['seed'],p['width']
    contract=b.rd(V/'frozen.json')
    assert (f,s,w) in groups and r==root(f,s,w)
    assert b.sha(r/'plan.json')==contract['plans'][f'{f}/{s}/{w}']
    b.guard(p)
    return p
