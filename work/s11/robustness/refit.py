"""S11.12. Fletchers only. Run with the CNN environment, in the supplied tree.
No station data or checkpoints are bundled. Provide the authorized features
and the staged reference/ folder or an identical graph via --reference.
Example: python work/s11/robustness/refit.py --jobs 2 --out private_run
"""
from pathlib import Path
import os,sys,json,argparse,subprocess,hashlib,time,concurrent.futures as cf
ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'work'
sys.path[:0]=[str(WORK/'causal_model'),str(WORK/'day4')]
SEEDS=[42,43,45,46,47,48,49,50,51]
SITES=['MGCC','Old Derry','Levi','Fletchers','Belfountain','Silver','Cataract','Hwy10']
SITE='Fletchers'
TAG='Fletchers__CNN_GRU'
CELLS=[(y,v,s) for y in [2020,2019,2018] for s in SEEDS for v in ['full','local_Cl_only']]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def freeze(p,d):
    if p.exists():
        if read(p)!=d: raise RuntimeError('Different record at '+str(p))
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        f=p.with_suffix('.tmp');f.write_text(json.dumps(d,indent=1),encoding='utf8');f.replace(p)
def row(r,c):return r/'cells'/('y'+str(c[0]))/c[1]/str(c[2])
def receipt(d,phase):return d/'receipts'/phase/(TAG+'.json')
def worker(d,phase):
    import numpy as np
    from causal_data import Transforms
    p=read(d/'plan.json')
    if p['ablation']=='full':import benchmark as engine
    else:import masked as engine
    original=engine.timeline
    def restricted(plan,station,with_test=False,expected=None):
        t=original(plan,station,with_test,expected)
        assert station==SITE and t.columns[9]=='Fletchers_Cl'
        n=t.bounds['train'][1];nf=t.bounds['validation'][1]
        # Use the raw (unmodified) timeline for eligibility, actuals and scoring.
        # Mask only the flagged channel when estimating train-only transforms.
        x=t.raw[:n].copy()
        bad=t.raw[:nf,9]>6000.
        x[bad[:n],9]=np.nan
        t.transforms=Transforms.from_training(x)
        t.standard,t.cnn=t.transforms.encode(t.raw)
        prefix=np.r_[0,np.cumsum(bad)]
        counts=[int(bad[:n].sum()),int(bad[n:].sum())]
        for name in ['train','validation']:
            s=t.starts[station][name]
            keep=prefix[s+12]==prefix[s-48]
            counts.extend([len(s),int((~keep).sum())])
            t.starts[station][name]=s[keep]
            t.audit[station][name].update(over_threshold_excluded=int((~keep).sum()),kept=int(keep.sum()))
            assert (t.raw[s[keep,None]+np.arange(-48,12),9]>6000).sum()==0
        freeze(d/'audit.json',dict(counts=counts,train_minmax_scale=float(t.transforms.scale[9]),
             mask_hash=hashlib.sha256(bad.tobytes()).hexdigest(),
             retained={k:hashlib.sha256(t.starts[station][k].tobytes()).hexdigest() for k in ['train','validation']}))
        return t
    engine.timeline=restricted
    job=engine.Job(d,'CNN_GRU',SITE,phase)
    job.metadata.update(restriction_hash=sha(d/'audit.json'),variant=p['ablation'],plan_hash=sha(d/'plan.json'))
    job.run()
def check(d,phase):
    p=read(d/'plan.json');a=read(receipt(d,phase))
    assert a['seed']==p['seed'] and a['variant']==p['ablation'] and a['station']==SITE
    assert a['phase']==phase and not a['smoke'] and a['parameters']==113478
    assert a['restriction_hash']==sha(d/'audit.json') and a['plan_hash']==sha(d/'plan.json')
    counts=read(d/'audit.json')['counts']
    assert a['n']>0 and (phase!='fit' or a['n']==counts[4]-counts[5])
    assert all(sha(d/k)==v for k,v in a['weights'].items()) and sha(d/a['predictions'])==a['prediction_hash']
    if phase=='test': assert a['weights']==read(receipt(d,'fit'))['weights']
    return a
def run(r,ref,feat,njobs):
    assert len(CELLS)==54 and njobs>0
    F_HASH=sha(feat)
    GRAPH=sha(ref/'references/Original_CNN_GRU_Graph.py')
    meta=read(WORK/'day3/experiment.json')
    assert F_HASH==meta['source_sha256']
    files=[Path(__file__),WORK/'day4/masked.py',WORK/'day4/spec.py',*[WORK/'causal_model'/k for k in ['model_adapters.py','causal_data.py','benchmark.py']]]
    hashes={f.name:sha(f) for f in files}
    freeze(r/'protocol.json',dict(cells=[list(c) for c in CELLS],threshold_mg_L=6000,site=SITE,train_validation='exclude origins with any Fletchers value >6000 in 48h history or 12h targets. Mask those hours only in Fletchers channel for training transforms. No test removal.',feature_hash=F_HASH,graph_hash=GRAPH,code=hashes))
    for c in CELLS:
        y,v,s=c
        freeze(row(r,c)/'plan.json',dict(year=y,ablation=v,seed=s,smoke=False,channels='full',station_names=SITES,
            rows={2018:35078,2019:43862,2020:52622}[y],prefix_rows={2018:26318,2019:35078,2020:43862}[y],
            validation_start=f'{y-1}-04-01 00:00:00',test_start=f'{y}-04-01 00:00:00',equal_loss=True,device='cpu',
            features=str(feat),reference=str(ref),protocol=sha(r/'protocol.json')))
    def task(c):
        d=row(r,c);s=c[2]
        if not receipt(d,phase).exists():
            env=dict(os.environ,PYTHONHASHSEED=str(s),PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf8',PYTHONPATH='',CAUSAL_DEVICE='cpu',CUDA_VISIBLE_DEVICES='-1',TF_CPP_MIN_LOG_LEVEL='2',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            print(time.ctime(),'START',phase,*c,flush=True)
            with (d/(phase+'.txt')).open('a',encoding='utf8') as log:
                proc=subprocess.run([sys.executable,'-X','utf8','-B','-u',str(Path(__file__).resolve()),'--worker',str(d),'--phase',phase],
                      env=env,stdout=log,stderr=subprocess.STDOUT,cwd=d,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if proc.returncode:raise RuntimeError(str(d)+'\n'+(d/(phase+'.txt')).read_text(encoding='utf8')[-1500:])
        a=check(d,phase)
        print(time.ctime(),'DONE',phase,*c,a.get('selected_epoch'),round(a['seconds'],1),flush=True)
    for phase in ['fit','test']:
        assert all(sha(f)==hashes[f.name] for f in files) and sha(feat)==F_HASH and sha(ref/'references/Original_CNN_GRU_Graph.py')==GRAPH
        with cf.ThreadPoolExecutor(max_workers=njobs) as executor:
            tasks=[executor.submit(task,c) for c in CELLS]
            for t in cf.as_completed(tasks):
                if t.exception():
                    for x in tasks:x.cancel()
                t.result()
        if phase=='fit':
            locks={}
            for c in CELLS:
                d=row(r,c); check(d,'fit')
                freeze(d/'checkpoints_locked.json',dict(receipts={TAG:sha(receipt(d,'fit'))},plan_hash=sha(d/'plan.json'),smoke=False))
                locks[str(c)]=sha(d/'checkpoints_locked.json')
            freeze(r/'locked.json',locks)
    import numpy as np
    records=[]
    for y in [2018,2019,2020]:
        pack={}
        for c in CELLS:
            if c[0]!=y:continue
            d=row(r,c);fit=check(d,'fit');a=check(d,'test')
            with np.load(d/a['predictions'],allow_pickle=False) as z:
                for name in ['starts','actual','last_chloride']:
                    if name in pack:np.testing.assert_array_equal(pack[name],z[name])
                    else:pack[name]=z[name]
                pack[c[1]+'_'+str(c[2])]=z['prediction']
            records.append(dict(year=y,model=c[1],seed=c[2],epoch=fit['selected_epoch'],validation_MAE=fit['mae'],test_n=a['n'],test_MAE_1_to_12=a['mae']))
        assert len(pack)==21
        dest=r/'refits'/('y'+str(y))/'test';dest.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dest/'Fletchers.npz',**pack)
    import pandas as pd
    pd.DataFrame(records).to_csv(r/'Fit_summary.csv',index=False)
    print('VERIFIED',len(records),'matched fits and tests',flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('--worker',type=Path);q.add_argument('--phase',choices=['fit','test'])
    q.add_argument('--reference',type=Path,default=ROOT/'reference')
    q.add_argument('--features',type=Path,default=WORK/'rebuild/features.csv')
    q.add_argument('--out',type=Path,default=Path('private_run'));q.add_argument('--jobs',type=int,default=2)
    opts=q.parse_args()
    if not __debug__:raise ValueError('Do not disable assertions')
    if opts.worker:worker(opts.worker,opts.phase)
    else:run(opts.out.resolve(),opts.reference.resolve(),opts.features.resolve(),opts.jobs)
