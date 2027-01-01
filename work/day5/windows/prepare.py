from spec5 import *
from window_data import build
import numpy as np
import benchmark
def create():
    old=b.rd(D/'experiment.json')
    assert b.SEEDS[:3]==S and len(A)==8 and len(F)==4
    assert b.sha(b.FEAT)==b.FH==old['source_sha256']
    source=b.get(W/'causal_model'/'benchmark.py')
    code=source[source.index('    def cnn(self):'):source.index('    def torch_job(self):')]
    oldseq='sequence=d.cnn[s[:,None]+np.arange(-48,0)]'
    assert code.count(oldseq)==code.count('        def inputs(s):')==1
    code=code.replace('        def inputs(s):','        sequence = build(d,self.plan["width"])\n        def inputs(s):').replace(oldseq,'sequence=sequence[s-48]')
    code='''from spec5 import *
import numpy as np
import benchmark
from benchmark import arch
from window_data import build

class WindowJob(benchmark.Job):
'''+code+'''
if __name__=="__main__":
    r,st,phase=Path(sys.argv[1]),sys.argv[2],sys.argv[3]
    p=verify_plan(r)
    assert st in A and phase in ('fit','test')
    assert not b.rc(r,phase,M,st).exists()
    if phase=='test':
        assert b.rd(r/'checkpoints_locked.json')['plan_hash']==b.sha(r/'plan.json')
    j=WindowJob(str(r),M,st,phase)
    j.metadata['width']=p['width']
    j.run()
'''
    # Verify the supplied paired model against the imported CNN fit method.
    assert b.get(V/'job.py').strip()==code.strip(), 'window job and control CNN source diverged'
    plans={};checked=[];baseline={}
    for f in F:
        for s in S:
            r=root(f,s,1)
            p=b.rd(r/'plan.json')
            h=b.sha(r/'plan.json')
            assert old['hashes'][f'{f}/{s}']==h==b.rd(r/'checkpoints_locked.json')['plan_hash']
            b.guard(p)
            assert (p['seed'],p['channels'],p['smoke'],p['equal_loss'],p['station_names'])==(s,'full',False,True,b.SITES)
            for st in A:
                for phase in ('fit','test'):
                    check(f,s,1,st,phase)
                    baseline[f'{f}/{s}/{st}/{phase}']=b.sha(b.rc(r,phase,M,st))
            for w in (3,5):
                q=dict(p,fold=f,width=w,baseline_plan_sha256=h,models=[M])
                q['code_hashes']={**p['code_hashes'],**{str(x):b.sha(x) for x in (V/'window_data.py',V/'spec5.py',V/'job.py',D/'design.py')}}
                file=root(f,s,w)/'plan.json'
                b.save_once(file,q)
                plans[f'{f}/{s}/{w}']=b.sha(file)
        d=benchmark.timeline(p,'MGCC')
        assert d.training_hash==old['design'][f]['prefix_hash']
        idx=np.unique(np.concatenate([[48,len(d.cnn)],d.starts['Silver']['train'][::1031],d.starts['MGCC']['validation'][::1357]]))
        a=d.raw.copy();before=d.cnn.copy()
        t=d.transforms
        for w in (1,3,5):
            seq=build(d,w)
            assert np.array_equal(seq[idx-48,:,1::3],before[idx[:,None]+np.arange(-48,0),1::3])
            assert np.array_equal(seq[idx-48,:,2::3],before[idx[:,None]+np.arange(-48,0),2::3])
            if w==1:
                assert np.array_equal(seq[idx-48],before[idx[:,None]+np.arange(-48,0)])
            else:
                for i in idx:
                    z=a[i-48:i].copy()
                    for j in range(0,24,3):
                        v=z[:,j].copy()
                        v[~np.isfinite(v)]=np.expm1(t.ml_median[j]) if t.logged[j] else t.ml_median[j]
                        z[:,j]=[np.mean(v[max(k-w+1,0):k+1]) for k in range(48)]
                    np.testing.assert_allclose(seq[i-48],t.encode(z)[1],rtol=1e-6,atol=1e-7)
            assert np.array_equal(d.raw,a,equal_nan=True) and np.array_equal(before,d.cnn)
            del seq
            checked.append(dict(fold=f,width=w,checked_sequences=len(idx),status='PASS'))
        print(f,'verified',flush=True)
    b.save_once(V/'frozen.json',dict(plans=plans,original_receipts=baseline))
    protocol=dict(question='Sensitivity to the temporal averaging of historical hourly chloride.',
        model=M,stations=b.SITES,seeds=S,folds={f:old['design'][f] for f in F},feature_sha256=b.FH,
        design='1 h paired reuse, 3 and 5 h refits. 8 sites x 4 years x 3 seeds x 2 new widths = 192. No post-hoc seed or station selection.',
        input='Trailing mean in mg/L on all eight Cl history channels after training-median filling, before training-derived transforms. Within 48 hours only, shorten the first w-1 windows. Ta and Q unaltered. Original last local raw Cl remains the residual anchor. Unsmoothed hourly targets at h=1..12. No future weather.',
        boundaries='Expanding training then 12 months validation then April-March testing in fixed UTC-05. Lock all eight checkpoints per fold/seed/width before test. No fitting on test outcomes.',
        scope='Historical input smoothing conditional on availability of current Cl, not raw sensor sampling, a target resolution change or a four-model ranking.',
        endpoints='Common-origin MAE in mg/L, nMAE and NSE by lead, h1, h6, h12 and h1-to-h12 degradation, paired 3h minus 1h and 5h minus 1h. Average individual-seed metrics and weight years and sites equally. Also report station-specific origins. Retrospective.',
        uncertainty='2000 paired calendar-block resamples, 7 and 14 days, synchronized across sites, widths, seeds and horizons within each year. Conditional on fitted weights.',
        validation=checked,original_checkpoint_pairs=96,plan_digest=b.sha(V/'frozen.json'))
    b.save_once(O/'Protocol.json',protocol)
    print('locked',len(plans),'groups, 192 new fits')
if __name__=='__main__':create()
