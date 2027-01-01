"""Postprocess complete Day 3 cells. No checkpoint, prediction or training data is modified."""
from __future__ import annotations
from pathlib import Path
import os, sys
sys.dont_write_bytecode=True
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import argparse, csv, hashlib, json, gzip, shutil
import numpy as np
import pandas as pd
import scipy

D=Path(__file__).resolve().parent
W=D.parent
SOURCE=W/'rebuild'/'features.csv'
DESIGN=W/'day3'/'experiment.json'
BASE=W/'seed_baselines'
CACHE=D/'cache'
OUT=D/'results'
sys.path.insert(0,str(W))
from event_eval import assess as ev

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def rd(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def save(data,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_name(f'.tmp_{os.getpid()}_'+dst.name)
    if isinstance(data,pd.DataFrame):
        data.to_csv(tmp,index=False,encoding='utf8',compression='gzip' if dst.suffix=='.gz' else None)
    else:
        tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(dst)

CFG=rd(DESIGN)
SITES=CFG['stations']
FOLDS=list(CFG['design'])
SEEDS=CFG['seeds']
BASELINES=CFG['baselines']
MODELS=CFG['models']
HORIZONS=(1,5,12)
TOL=(1,3,6,12)
TABLES=('hourly','warning640','peak_sensitivity')
TAG='baseline'
STATIC={'features':CFG['source_sha256'],'experiment':sha(DESIGN),'events_script':sha(Path(ev.__file__)),
        'evaluator_script':sha(Path(__file__)),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__}
assert sha(SOURCE)==CFG['source_sha256']==rd(BASE/'fit_manifest.json')['feature_sha256']
BASE_HASH={r['path']:r['sha256'] for r in csv.DictReader((BASE/'prediction_sha256.csv').open(encoding='utf-8-sig'))}
FRAME=pd.read_csv(SOURCE,index_col=0,parse_dates=[0],float_precision='round_trip').filter(like='_Cl')
GRID=FRAME.index.to_numpy(dtype='datetime64[ns]')
assert len(GRID)==52790 and np.all(np.diff(GRID)==np.timedelta64(1,'h')) and GRID[0]==np.datetime64('2015-03-31T10')
assert ev.LIMIT==640 and ev.H==12

def folder(f,s):
    if s==TAG:return BASE/f
    return W/'rebuild'/'fit24' if (f,s)==('fixed',42) else W/'day3'/'runs'/f/str(s)

def job_paths(f,s):
    root=folder(f,s)
    for st in SITES:
        for m in BASELINES if s==TAG else MODELS:
            yield st,m,root/'predictions'/'test'/st/(m+'.npz')

def available(f,s):
    root=folder(f,s)
    if s!=TAG and not (root/'checkpoints_locked.json').exists():return False
    for st,m,p in job_paths(f,s):
        if not p.is_file():return False
        if s!=TAG and not (root/'receipts'/'test'/(st+'__'+m+'.json')).is_file():return False
    return True

def paths_and_hashes(f,s):
    root=folder(f,s)
    files={}
    if s!=TAG:
        lock=rd(root/'checkpoints_locked.json')
        assert sha(root/'plan.json')==lock['plan_hash']==CFG['hashes'][f'{f}/{s}']
        assert lock['smoke'] is False and len(lock['receipts'])==33
    for st,m,p in job_paths(f,s):
        if s==TAG:
            digest=BASE_HASH[p.relative_to(BASE).as_posix()]
        else:
            key=st+'__'+m
            fit=root/'receipts'/'fit'/(key+'.json')
            tst=root/'receipts'/'test'/(key+'.json')
            assert sha(fit)==lock['receipts'][key]
            r=rd(tst)
            assert [r[k] for k in ['station','name','phase','seed','smoke']]==[st,m,'test',s,False]
            assert r['prefix_hash']==rd(fit)['prefix_hash']==CFG['design'][f]['prefix_hash']
            assert r['weights']==rd(fit)['weights'] and root/r['predictions']==p
            digest=r['prediction_hash']
        files[p.relative_to(root).as_posix()]=digest
    return files

def load_checked(f,st,p):
    spec=CFG['design'][f]
    lo=spec['train_hours']+spec['validation_hours']
    hi=spec['rows']
    x=FRAME[st+'_Cl'].to_numpy()
    candidates=np.arange(lo,hi-11,dtype='int64')
    samples=x[candidates[:,None]+np.arange(-1,12)]
    u=candidates[np.all(np.isfinite(samples)&(samples>0),axis=1)]
    with np.load(p,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['starts'],u)
        np.testing.assert_array_equal(z['issue_time'],GRID[u])
        np.testing.assert_array_equal(z['target_times'],GRID[u,None]+np.arange(1,13)*np.timedelta64(1,'h'))
        obs=x[u[:,None]+np.arange(12)]
        last=x[u-1]
        np.testing.assert_array_equal(z['actual'],obs)
        np.testing.assert_array_equal(z['last_chloride'],last)
        pred=z['prediction'].astype('float64',copy=False)
        assert pred.shape==obs.shape and np.isfinite(pred).all()
    return u,obs,pred,last,x[:spec['train_hours']]

def one(f,s,st,m,p,tables):
    ids,obs,pred,last,train=load_checked(f,st,p)
    meta=dict(fold=f,seed=s,station=st,model=m)
    q10,q90=np.quantile(train[np.isfinite(train)&(train>0)],[.1,.9])
    prom=max(.1*(q90-q10),1.)
    seen,prev=ev._observations(ids,GRID,obs,last)
    episodes,warning,ledger=[],[],[]
    ev._episodes(ids,GRID,seen,prev,meta,episodes)
    ev._warnings(ids,GRID,obs,pred,prev,episodes,meta,warning,ledger)
    for h in HORIZONS:
        key=dict(**meta,horizon_h=h)
        y=obs[:,h-1]
        z=pred[:,h-1]
        t=GRID[ids+h-1]
        segments=ev._segments(t,np.ones(len(t),dtype=bool))
        lag=ev._lag(segments,y,z,key,[])
        stats=ev._stats640(y>640,z>640)
        assert sum(stats[k] for k in ['tp640','fp640','fn640','tn640'])==len(y)
        support=sum(max(0,len(a)-24) for a in segments)
        summary=dict(**key,N=len(y),n_segments=len(segments),N_peak_support=support,
                     relative_peak_threshold_mgL=q90,prominence_mgL=prom,**lag,**stats)
        tables['hourly'].append(summary)
        det=ev._detect(segments,y,z,q90,prom,12)
        prior=-1
        for tol in TOL:
            pm=ev._score_peaks(det,y,z,t,tol,key)
            assert prior<=pm['matched_peaks']<=min(pm['observed_peaks'],pm['predicted_peaks'])
            prior=pm['matched_peaks']
            tables['peak_sensitivity'].append(dict(**key,quantile=.9,threshold_mgL=q90,prominence_mgL=prom,
                                                  min_distance_h=12,tolerance_h=tol,**pm))
        recs=[r for r in ledger if r['horizon_h']==h]
        tables['onsets640'].extend(recs)
        row=warning[h-1]
        assert row['horizon_h']==h and row['eligible_onsets']==sum(k['status']=='eligible' for k in recs)
        delays=np.array([k['first_crossing_error_h'] for k in recs if k['status']=='eligible'])
        matched=delays[np.isfinite(delays)]
        assert row['predicted_earliest_by_onset']==int((matched<=0).sum())
        assert row['predicted_first_at_onset']==int((matched==0).sum())
        row.update(first_anywhere_in_12h=len(matched),first_early=int((matched<0).sum()),first_late=int((matched>0).sum()),
                   no_crossing_in_12h=len(delays)-len(matched),
                   first_crossing_mae_h=float(np.abs(matched).mean()) if len(matched) else np.nan,
                   first_crossing_bias_h=float(matched.mean()) if len(matched) else np.nan,
                   left_censored_episodes=sum(r['left_censored'] for r in episodes))
        tables['warning640'].append(row)

def cell(f,s,force=False):
    assert available(f,s)
    location=CACHE/f/str(s)
    marker=location/'done.json'
    files=paths_and_hashes(f,s)
    token=dict(**STATIC,fold=f,seed=s,files=files)
    if not force and marker.is_file():
        stamp=rd(marker)
        if stamp['inputs']==token and all((location/k).exists() and sha(location/k)==v for k,v in stamp['outputs'].items()):
            print('cached',f,s,flush=True)
            return location
    tables={k:[] for k in (*TABLES,'onsets640')}
    for st,m,p in job_paths(f,s):
        if sha(p)!=files[p.relative_to(folder(f,s)).as_posix()]:raise ValueError(f'Mismatched prediction digest: {p}')
        one(f,s,st,m,p,tables)
    outputs={}
    for name,rows in tables.items():
        file=location/(name+('.csv.gz' if name=='onsets640' else '.csv'))
        df=pd.DataFrame(rows)
        if name!='onsets640':
            assert len(df)==len(files)*len(HORIZONS)*(len(TOL) if name=='peak_sensitivity' else 1)
        save(df,file)
        outputs[file.name]=sha(file)
    save(dict(inputs=token,outputs=outputs),marker)
    print('calculated',f,s,len(files),'files',flush=True)
    return location

def describe(data,keys):
    numeric=[k for k in data.select_dtypes(include='number') if k not in keys and k!='seed']
    g=data.groupby(keys,sort=False,dropna=False)
    agg=g[numeric].agg(['mean','std','count'])
    agg.columns=['__'.join(k) for k in agg.columns]
    agg.insert(0,'n_runs',g.size())
    return agg.reset_index()

def collect(jobs,output):
    output.mkdir(parents=True,exist_ok=True)
    coverage=[]
    for f in FOLDS:
        seeds=[s for s in SEEDS if (f,s) in jobs]
        coverage.append(dict(fold=f,n_seeds=len(seeds),seeds=' '.join(map(str,seeds)),baseline=int((f,TAG) in jobs),
                             all_seeds=(len(seeds)==len(SEEDS))))
    save(pd.DataFrame(coverage),output/'coverage.csv')
    for tab in TABLES:
        frames=[]
        for f,s in jobs:
            part=pd.read_csv(CACHE/f/str(s)/(tab+'.csv'),float_precision='round_trip',dtype={'seed':str})
            frames.append(part)
        data=pd.concat(frames,ignore_index=True)
        keys=['fold','station','model','horizon_h']+(['tolerance_h'] if tab=='peak_sensitivity' else [])
        assert not data.duplicated(keys+['seed']).any()
        save(data,output/(tab+'_runs.csv'))
        save(describe(data,keys),output/(tab+'_seed_stats.csv'))
    save({'complete':len(jobs)==len(FOLDS)*(1+len(SEEDS)),'cells':jobs,'configuration':STATIC},output/'status.json')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    g=parser.add_mutually_exclusive_group()
    g.add_argument('--single',nargs=2,metavar=('FOLD','SEED'))
    g.add_argument('--all',action='store_true',help='Require all 45 neural/tree cells and 5 baseline cells.')
    g.add_argument('--ready',action='store_true',help='Evaluate available complete cells and all baselines.')
    parser.add_argument('--force',action='store_true',help='Rebuild caches.')
    args=parser.parse_args()
    if args.single:
        f,s=args.single
        if f not in FOLDS or int(s) not in SEEDS:parser.error('Unknown fold or seed')
        jobs=[(f,TAG),(f,int(s))]
        output=D/'single'/f/s
    else:
        jobs=[(f,s) for f in FOLDS for s in [TAG,*SEEDS]]
        output=OUT if args.all else D/'ready'
    missing=[(f,s) for f,s in jobs if not available(f,s)]
    if missing and (args.single or args.all): raise SystemExit(f'Cells incomplete: {missing}')
    jobs=[j for j in jobs if j not in missing]
    if not jobs:raise SystemExit('No complete cell')
    for f,s in jobs:cell(f,s,args.force)
    collect(jobs,output)
    print('complete cells',len(jobs),'pending',len(missing),'outputs',output,flush=True)
if __name__=='__main__':
    main()
