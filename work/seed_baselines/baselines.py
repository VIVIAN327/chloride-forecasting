"""Deterministic, station-specific persistence, direct AR(48) and six-increment Ridge.
All dates are fixed UTC−05:00 left labels. Training sees only the fold's training prefix.
"""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'rebuild'
DEFAULT=OLD/'features.csv'
SITES=['MGCC','Old Derry','Levi','Fletchers','Belfountain','Silver','Cataract','Hwy10']
CLOCK=pd.date_range('2015-03-31 10:00','2021-04-07 23:00',freq='h').to_numpy(dtype='datetime64[ns]')
STEP=np.timedelta64(1,'h')
LEADS=np.arange(12)
FOLDS={'fixed':('2018-11-10 04:00','2019-06-18 03:00','2021-04-08 00:00'),
       **{f'y{y}':(f'{y-1}-04-01 00:00',f'{y}-04-01 00:00',f'{y+1}-04-01 00:00') for y in range(2017,2021)}}
MODELS=('Persistence','AR48','Ridge')
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def boundaries(dates):
    rows=np.searchsorted(CLOCK,np.asarray(dates,dtype='datetime64[ns]'))
    assert all(CLOCK[0]+int(k)*STEP==np.datetime64(d) for k,d in zip(rows,dates))
    return tuple(int(k) for k in rows)

def load_frame(path,limit):
    df=pd.read_csv(path,index_col='hour_start_est',parse_dates=['hour_start_est'],
                   float_precision='round_trip',nrows=limit)
    np.testing.assert_array_equal(df.index.to_numpy(dtype='datetime64[ns]'),CLOCK[:limit])
    assert df.index.is_unique and np.all(np.diff(CLOCK[:limit])==STEP)
    cl=df.loc[:,[s+'_Cl' for s in SITES]].copy()
    cl.columns=SITES
    assert (np.isfinite(cl.to_numpy())|cl.isna().to_numpy()).all()
    assert np.all(cl.to_numpy()[np.isfinite(cl.to_numpy())]>0)
    return cl

def starts(y,left,right):
    # The latest observed concentration and all twelve targets must be valid.
    ids=np.arange(max(left,48),right-11,dtype=np.int64)
    bad=np.r_[0,np.cumsum(~(np.isfinite(y)&(y>0)),dtype=np.int64)]
    keep=(bad[ids+12]==bad[ids-1])
    return ids[keep]

def ar_design(y,ids,med):
    x=y[ids[:,None]+np.arange(-48,0)]
    return np.column_stack([np.ones(len(ids)),np.where(np.isnan(x),med,x)])

def diffs(y,ids):
    # Newest-to-oldest. Any missing increment contributes exactly zero.
    u=ids[:,None]-1-np.arange(6)
    return np.nan_to_num(y[u]-y[u-1],nan=0.)

def fit(prefix):
    train=starts(prefix,0,len(prefix))
    assert train.max()+11<len(prefix)
    actual=prefix[train[:,None]+LEADS]
    med=np.nanmedian(prefix)
    ar=np.linalg.lstsq(ar_design(prefix,train,med),actual,rcond=None)[0]
    rates=diffs(prefix,train)
    gram=rates.T@rates
    penalty=.001*np.trace(gram)/6
    assert penalty>0
    coefficients=np.linalg.solve(gram+penalty*np.eye(6),rates.T@(actual-prefix[train-1,None]))
    return dict(train_starts=train,ar_training_median=med,ar_coefficients=ar,
                ridge_penalty=penalty,ridge_coefficients=coefficients)

def fit_all(features):
    records=[]
    weights=[]
    for fold,dates in FOLDS.items():
        va,te,end=boundaries(dates)
        train=load_frame(features,va)
        folder=ROOT/fold/'models'
        folder.mkdir(parents=True,exist_ok=True)
        for station in SITES:
            fit_result=fit(train[station].to_numpy())
            dst=folder/(station+'.npz')
            np.savez_compressed(dst,**fit_result)
            ids=fit_result['train_starts']
            records.append(dict(fold=fold,station=station,train_stop_exclusive=dates[0],
                validation_stop_exclusive=dates[1],test_stop_exclusive=dates[2],n_train_rows=va,
                n_train=len(ids),last_train_target_end=str(CLOCK[ids[-1]+11]+STEP),
                median_training_cl=fit_result['ar_training_median'],ridge_penalty=fit_result['ridge_penalty']))
            weights.append({'file':dst.relative_to(ROOT).as_posix(),'sha256':digest(dst)})
    pd.DataFrame(records).to_csv(ROOT/'training.csv',index=False)
    receipt={'feature_sha256':digest(features),'script_sha256':digest(Path(__file__)),
             'folds':FOLDS,'models':MODELS,'stations':SITES,'python':sys.version,
             'numpy':np.__version__,'pandas':pd.__version__,'saved_coefficients':weights}
    (ROOT/'fit_manifest.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')

def predict_all(features):
    receipt=json.loads((ROOT/'fit_manifest.json').read_text(encoding='utf8'))
    assert receipt['feature_sha256']==digest(features)
    assert receipt['script_sha256']==digest(Path(__file__))
    for item in receipt['saved_coefficients']:
        assert digest(ROOT/item['file'])==item['sha256']
    results=[]
    hashes=[]
    for fold,dates in FOLDS.items():
        va,te,end=boundaries(dates)
        for part,(lo,hi) in [('validation',(va,te)),('test',(te,end))]:
            frame=load_frame(features,hi)
            cohorts={s:starts(frame[s].to_numpy(),lo,hi) for s in SITES}
            common=np.asarray(sorted(set.intersection(*(set(v) for v in cohorts.values()))),dtype=np.int64)
            for station in SITES:
                y=frame[station].to_numpy()
                ids=cohorts[station]
                target=ids[:,None]+LEADS
                assert ids[0]>=lo and target[-1,-1]<hi
                fields=dict(starts=ids,actual=y[target],issue_time=CLOCK[ids],target_times=CLOCK[target]+STEP,
                            target_start=CLOCK[target],last_chloride=y[ids-1])
                with np.load(ROOT/fold/'models'/(station+'.npz'),allow_pickle=False) as m:
                    pred={'Persistence':np.repeat(y[ids-1,None],12,axis=1),
                          'AR48':ar_design(y,ids,m['ar_training_median'])@m['ar_coefficients'],
                          'Ridge':y[ids-1,None]+diffs(y,ids)@m['ridge_coefficients']}
                d=ROOT/fold/'predictions'/part/station
                d.mkdir(parents=True,exist_ok=True)
                for model,p in pred.items():
                    assert p.shape==(len(ids),12) and np.isfinite(p).all()
                    path=d/(model+'.npz')
                    tmp=path.with_suffix('.partial.npz')
                    np.savez_compressed(tmp,prediction=p,**fields)
                    tmp.replace(path)
                    hashes.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path)))
                results.append(dict(fold=fold,part=part,station=station,eligible=len(ids),common=len(common),
                                    candidates=hi-lo-11,first_issue=str(CLOCK[ids[0]]),last_target_end=str(CLOCK[target[-1,-1]]+STEP)))
            print(fold,part,'common',len(common),'station-specific',min(map(len,cohorts.values())),max(map(len,cohorts.values())),flush=True)
    pd.DataFrame(results).to_csv(ROOT/'cohorts.csv',index=False)
    pd.DataFrame(hashes).to_csv(ROOT/'prediction_sha256.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--features',type=Path,default=DEFAULT)
    parser.add_argument('--phase',choices=['fit','predict','all'],default='all')
    o=parser.parse_args()
    if o.phase!='predict': fit_all(o.features)
    if o.phase!='fit': predict_all(o.features)
