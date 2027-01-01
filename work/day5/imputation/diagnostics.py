"""Ancillary descriptive reconstruction checks, using raw physical units."""
import sys,hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from run import A,W,D,P,E,seeds,sites,years,read,digest
from benchmark import timeline
def diagnose(f):
 assert read(A/'locked_v2.json')['diagnostic_hash']==digest(A/'diagnostic_plan.json')
 plan=read(D/'runs'/f/'42'/'plan.json')
 d=timeline(plan,sites[0],True,expected=E['design'][f]['prefix_hash'])
 n=d.bounds['train'][1];start=d.bounds['test'][0]
 cold=np.isin(pd.DatetimeIndex(d.t-np.timedelta64(1,'h')).month,[11,12,1,2,3,4])
 # Reconstruct complete histories and eligible donors with independent rolling summaries.
 gaps=pd.Series(np.isnan(d.raw).sum(1)).rolling(48).sum().to_numpy()
 ends=np.where((gaps[:n]>0)&np.isfinite(d.raw[:n,::3]).all(1))[0]
 u=d.common_starts('test')
 u=u[gaps[u-1]==0]
 source=d.raw[:n].copy();log=d.transforms.logged
 source[:,log]=np.log1p(source[:,log])
 fill=np.nanmedian(source,axis=0)
 np.testing.assert_allclose(fill,d.transforms.ml_median,rtol=0,atol=1e-11)
 sc=np.stack([np.nanmedian(source[cold[:n]==c],axis=0) for c in [False,True]])
 sc=np.where(np.isfinite(sc),sc,fill)
 fill[log]=np.expm1(fill[log]);sc[:,log]=np.expm1(sc[:,log])
 audit=read(A/(f+'_masks.json'));rows=[]
 for rep in range(1,4):
  rng=np.random.default_rng([20261229,int(f[1:]),rep])
  for flag in [False,True]:
   season='Nov_Apr' if flag else 'May_Oct'
   stats=next(a for a in audit if a['issue_season']==season and a['mask']==rep)
   issue=u[cold[u]==flag];pool=ends[cold[ends+1]==flag]
   assert len(issue)==stats['histories'] and len(pool)==stats['donor_pool']
   donor=rng.choice(pool,size=len(issue),replace=True)
   assert max(donor)<n and min(donor)>=47
   holes=np.isnan(d.raw[donor[:,None]+np.arange(-47,1)])
   assert stats['mask_sha256']==hashlib.sha256(np.packbits(holes).tobytes()).hexdigest()
   assert not holes[:,-1,::3].any() and holes.sum()==stats['masked_cells']
   hist=issue[:,None]+np.arange(-48,0)
   assert np.isfinite(d.raw[hist]).all()
   totals=np.zeros((3,24,3),dtype='float64')
   carry=np.broadcast_to(fill,(len(issue),24)).copy()
   observed=np.zeros((len(issue),24),dtype=bool)
   nf=0
   for i in range(48):
    ix=hist[:,i];miss=holes[:,i]
    true=d.raw[ix]
    nf+=int((miss&~observed).sum())
    for k,v in enumerate([fill,carry,sc[cold[ix].astype('int8')]]):
     delta=np.where(miss,v-true,0.0)
     totals[k,:,0]+=np.abs(delta).sum(0)
     totals[k,:,1]+=delta.sum(0)
     totals[k,:,2]+=(delta**2).sum(0)
    carry[~miss]=true[~miss]
    observed|=~miss
   assert nf==stats['forward_fallback_cells']
   for j in range(24):
    count=int(holes[:,:,j].sum())
    for k,key in enumerate(P['methods'][1:]):
     abs_sum,signed_sum,sq_sum=totals[k,j]
     rows.append(dict(fold=f,issue_season=season,mask=rep,predictor_site=sites[j//3],variable=['Cl','Ta','Q'][j%3],unit=['mg/L','degC','m3/s'][j%3],method=key,hidden_cells=count,total_cells=len(issue)*48,abs_sum=abs_sum,signed_sum=signed_sum,sq_sum=sq_sum))
 return pd.DataFrame(rows),u-start
def pool(inp):
 g=inp.groupby(['predictor_site','variable','unit','method'],sort=False,as_index=False)[['hidden_cells','total_cells','abs_sum','signed_sum','sq_sum']].sum()
 d=g.hidden_cells.replace(0,np.nan)
 g['masked_pct']=100*g.hidden_cells/g.total_cells
 g['MAE']=g.abs_sum/d
 g['bias']=g.signed_sum/d
 g['RMSE']=np.sqrt(g.sq_sum/d)
 return g.drop(columns=['abs_sum','signed_sum','sq_sum'])
