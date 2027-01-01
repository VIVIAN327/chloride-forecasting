"""S11.12. Independent origin check and seed-level diagnostics on authorized inputs.
Run after refit.py and prediction export. All published outputs are aggregates.
"""
from pathlib import Path
import argparse,hashlib,io,json,zipfile
import numpy as np
import pandas as pd
def write(x,f):
    pd.DataFrame(x).to_csv(f,index=False,float_format='%.12g')
def check(features,pred,run,out):
    experiment=json.loads((features.resolve().parents[1]/'day3/experiment.json').read_text(encoding='utf-8-sig'))
    assert hashlib.sha256(features.read_bytes()).hexdigest()==experiment['source_sha256']
    X=pd.read_csv(features,index_col=0,parse_dates=[0],float_precision='round_trip')
    y=X.Fletchers_Cl.to_numpy()
    assert np.isfinite(y).any()
    tr=[];fitstats=[];scores=[]
    with zipfile.ZipFile(pred) as z:
        plan=json.loads(z.read('Protocol.json'))
        assert plan['seeds']==[42,43,45,46,47,48,49,50,51]
        for year in range(2017,2021):
            f=f'y{year}';fn=f'{f}/test/Fletchers.npz'
            x=np.load(io.BytesIO(z.read(fn)),allow_pickle=False)
            a,b,c=[X.index.get_loc(pd.Timestamp(j,4,1)) for j in range(year-1,year+2)]
            fingerprints={}
            for part,lo,end in [('train',0,a),('validation',a,b),('test',b,c)]:
                start=np.arange(max(48,lo),end-11,dtype=np.int64)
                ok=(y[start[:,None]+np.arange(-1,12)]>0).all(1)
                s=start[ok]
                hist=np.any(y[s[:,None]+np.arange(-48,0)]>6000,1)
                target=np.any(y[s[:,None]+np.arange(12)]>6000,1)
                use=np.ones(len(s),bool) if part=='test' else ~(hist|target)
                tr.append(dict(test_start_year=year,partition=part,high_hours=int((y[lo:end]>6000).sum()),
                    eligible=len(s),history=hist.sum(),target=target.sum(),either=(hist|target).sum(),
                    removed=(~use).sum(),retained=use.sum()))
                fingerprints[part]=hashlib.sha256(s[use].tobytes()).hexdigest()
            np.testing.assert_array_equal(s,x['starts'])
            orig=y[s[:,None]+np.arange(12)]
            np.testing.assert_array_equal(orig,x['actual'])
            np.testing.assert_array_equal(y[s-1],x['last_chloride'])
            common=(X.filter(regex='_Cl$').to_numpy()[s[:,None]+np.arange(-1,12)]>0).all((1,2))
            np.testing.assert_array_equal(common,x['common'])
            at_risk=y[s-1]<=640
            alt=np.load(run/'refits'/fn,allow_pickle=False) if year!=2017 and run else x
            for model in ['full','local_Cl_only']:
                for seed in plan['seeds']:
                    k=f'{model}_{seed}'
                    if run and year!=2017:
                        d=run/'cells'/f/model/str(seed)
                        audit=json.loads((d/'audit.json').read_text())
                        assert all(audit['retained'][part]==fingerprints[part] for part in ['train','validation'])
                        v=y[:a];v=v[(v>0)&(v<=6000)]
                        np.testing.assert_allclose(audit['train_minmax_scale'],1/(np.log1p(v.max())-np.log1p(v.min())),rtol=1e-10)
                        recs=[json.loads(l) for l in (d/'logs/Fletchers__CNN_GRU.jsonl').read_text().splitlines()]
                        epochs=[t for t in recs if 'epoch' in t]
                        fit=json.loads((d/'receipts/fit/Fletchers__CNN_GRU.json').read_text())
                        test=json.loads((d/'receipts/test/Fletchers__CNN_GRU.json').read_text())
                        assert fit['weights']==test['weights'] and fit['prefix_hash']==test['prefix_hash']
                        best=float('inf');pi=0
                        for j,q in enumerate(epochs,1):
                            assert q['epoch']==j and j-pi<=8
                            if q['validation_mae']<best-1e-6:
                                pi=j;best=q['validation_mae']
                        assert pi==fit['selected_epoch'] and (j==45 or j-pi==8)
                        np.testing.assert_allclose(best,fit['mae'],atol=1e-7)
                        np.testing.assert_array_equal(np.load(d/test['predictions'],allow_pickle=False)['prediction'],alt[k])
                        work=features.resolve().parents[1]
                        parent=work/'day3/runs'/f/str(seed) if model=='full' else work/'day4/runs'/f/str(seed)/model
                        original=json.loads((parent/'receipts/fit/Fletchers__CNN_GRU.json').read_text(encoding='utf8'))
                        assert original['seed']==seed and original['prefix_hash']==fit['prefix_hash']
                        original_test=json.loads((parent/'receipts/test/Fletchers__CNN_GRU.json').read_text(encoding='utf8'))
                        assert original_test['weights']==original['weights']
                        np.testing.assert_array_equal(np.load(parent/original_test['predictions'],allow_pickle=False)['prediction'],x[k])
                        fitstats.append(dict(test_start_year=year,model=model,seed=seed,trained_epochs=j,selected_epoch=pi,
                                   original_epoch=original['selected_epoch'],epoch_changed=int(pi!=original['selected_epoch']),
                                   valid_origins=fit['n'],test_origins=test['n'],validation_MAE=fit['mae'],test_MAE_1_to_12=test['mae']))
                    for mode,p in [('original',x[k]),('sensitivity',alt[k])]:
                        for cohort,mask in [('common',common),('station',np.ones_like(common)),('start_le_640',at_risk)]:
                            yy=orig[mask];pp=p[mask];delta=pp-yy
                            ev=(yy>640).any(1);warn=(pp>640).any(1)
                            scores.append(dict(test_start_year=year,variant=model,seed=seed,scenario=mode,cohort=cohort,
                                      n=len(yy),n_above_within12=ev.sum(),n_alerts=warn.sum(),n_hits=(warn&ev).sum(),
                                      MAE_1h=abs(delta[:,0]).mean(),MAE_5h=abs(delta[:,4]).mean(),MAE_12h=abs(delta[:,-1]).mean(),
                                      bias_12h=delta[:,-1].mean(),NSE_12h=1-np.mean(delta[:,-1]**2)/np.var(yy[:,-1])))
            if alt is not x:alt.close()
            x.close()
    sr=pd.DataFrame(scores)
    assert len(tr)==12 and len(sr)==432
    out.mkdir(exist_ok=True,parents=True)
    write(tr,out/'Exclusions.csv')
    if run:
        assert len(fitstats)==54
        write(fitstats,out/'Checkpoints.csv')
        write(scores,out/'Fletchers_seed_scores.csv')
    print(sr.groupby(['variant','scenario','cohort'])[['n','MAE_12h','NSE_12h','bias_12h']].mean().to_string())
if __name__=='__main__':
    q=argparse.ArgumentParser()
    for name in ['features','pred','out','run']:q.add_argument('--'+name,type=Path,required=name!='run')
    check(**vars(q.parse_args()))
