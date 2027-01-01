"""Independent check of direct exposure to Fletchers > 6000 mg/L among test windows.

Uses the authorized hourly CSV and archived predictions privately. No data are
written beyond aggregated CSVs. Omit --refits to check original scores only.
"""
from pathlib import Path
import argparse, hashlib, io, json, zipfile
import numpy as np
import pandas as pd

def check(features,pred,out,refits=None):
    experiment=json.loads((features.resolve().parents[1]/'day3/experiment.json').read_text(encoding='utf-8-sig'))
    assert hashlib.sha256(features.read_bytes()).hexdigest()==experiment['source_sha256']
    x=pd.read_csv(features,float_precision='round_trip',index_col=0,parse_dates=[0])
    y=x.Fletchers_Cl.to_numpy()
    high=np.flatnonzero(y>6000)
    history=np.unique(high[:,None]+np.arange(1,49))
    targets=np.unique(high[:,None]+np.arange(-11,1))
    masks=['all_eligible','no_direct_exposure']
    scenarios=['original']+(['refit_Fletchers'] if refits else [])
    totals={(sc,mask,d):np.zeros((2001,6)) for sc in scenarios for mask in masks for d in [7,14]}
    records=[]
    with zipfile.ZipFile(pred) as z:
        p=json.loads(z.read('Protocol.json'))
        assert p['years']==['y2017','y2018','y2019','y2020']
        assert p['seeds']==[42,43,45,46,47,48,49,50,51]
        for j,fold in enumerate(p['years'],start=1):
            start=x.index.get_loc(pd.Timestamp(2016+j,4,1))
            n=x.index.get_loc(pd.Timestamp(2017+j,4,1))-start
            defs={}
            for days in [7,14]:
                k=(n-1)//(24*days)+1
                rng=np.random.default_rng(7737+24*days+701*j)
                defs[days]=np.vstack([np.ones(k),rng.multinomial(k,np.full(k,1./k),size=2000)])
            for site in p['sites']:
                loc=f'{fold}/test/{site}.npz'
                with np.load(io.BytesIO(z.read(loc)),allow_pickle=False) as d:
                    orig={k:d[k] for k in d.files if k in ['actual','starts','last_chloride'] or k.startswith(('full_','local_Cl_only_'))}
                eligible=orig['last_chloride']<=640
                s=orig['starts'][eligible]
                obs=orig['actual'][eligible]
                crossed=(obs>640).any(axis=1)
                exposed=np.isin(s,history)
                if site=='Fletchers':
                    exposed |= np.isin(s,targets)
                records.append(dict(fold=fold,station=site,windows=len(s),crossings=crossed.sum(),exposed=exposed.sum(),exposed_crossings=(crossed&exposed).sum()))
                for sc in scenarios:
                    arr=orig
                    if sc!='original' and fold!='y2017' and site=='Fletchers':
                        with np.load(refits/loc,allow_pickle=False) as d:arr=dict(d)
                        for k in ('starts','actual','last_chloride'):
                            np.testing.assert_array_equal(arr[k],orig[k])
                    values=np.empty((len(s),6))
                    values[:,0]=1;values[:,1]=crossed
                    for m,mode in enumerate(('full','local_Cl_only')):
                        pr=np.stack([arr[f'{mode}_{seed}'][eligible] for seed in p['seeds']])
                        assert np.isfinite(pr).all()
                        values[:,2+m]=np.abs(pr[:,:,-1]-obs[:,-1]).mean(axis=0)
                        values[:,4+m]=(pr>640).any(axis=2).mean(axis=0)*crossed
                    for days,draws in defs.items():
                        group=(s-start)//(24*days)
                        for mask in masks:
                            keep=np.ones(len(s),bool) if mask==masks[0] else ~exposed
                            aggregate=np.zeros((draws.shape[1],values.shape[1]))
                            np.add.at(aggregate,group[keep],values[keep])
                            totals[sc,mask,days]+=draws@aggregate
    output=[]
    for (sc,mask,days),values in totals.items():
        for name,statistics in [('MAE12_mg_L',values[:,2:4]/values[:,:1]),('POD12_percent',100*values[:,4:6]/values[:,1:2])]:
            diff=statistics[:,1]-statistics[:,0]
            lo,hi=np.quantile(diff[1:],[.025,.975])
            output.append(dict(scenario=sc,support=mask,block_days=days,metric=name,n=int(values[0,0]),crossings=int(values[0,1]),full=statistics[0,0],local=statistics[0,1],local_minus_full=diff[0],lo=lo,hi=hi))
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(records).to_csv(out/'direct_exposure.csv',index=False)
    table=pd.DataFrame(output)
    table.to_csv(out/'direct_rescore.csv',index=False)
    print(table.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for flag in ['features','pred','out','refits']:p.add_argument('--'+flag,type=Path,required=flag!='refits')
    check(**vars(p.parse_args()))
