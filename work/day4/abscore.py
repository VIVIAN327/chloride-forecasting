"""Paired within-fold resampling based on differences in per-origin loss, not differences of interval endpoints."""
from spec import *
from evaluate import DATA,C,COMMON,window,origins,H,read_pred,score,save,SEAS
from blocks import weights
import pandas as pd,numpy as np
AB=A/'abscore';AB.mkdir(exist_ok=True)
ALL=['full']+VAR
def inputs(f,i):
 u=origins(f,'test',i);y=C[u[:,None]+H,i]
 st=SITES[i]
 stack=[]
 for s in SEEDS:
  rec=[read_pred(f,'test',i,u,NET,s)]
  for v in VAR:
   r=foldpath(f,s,v);info=verify_receipt(r,'test',NET,st,s)
   with np.load(r/info['predictions']) as z:
    assert np.array_equal(z['starts'],u)
    np.testing.assert_allclose(z['actual'],y,rtol=1.e-12,atol=1.e-9)
    rec.append(z['prediction'])
  stack.append(rec)
 return u,y,np.array(stack)
def withzero(arr):
 return np.concatenate([arr.mean(axis=-1,keepdims=True),arr],axis=-1)
def blocks(f,bh,u,y,p):
 first=window(f,'test')[0]
 ids=(u-first)//bh
 w=weights(f,bh)
 start=np.r_[0,np.flatnonzero(np.diff(ids))+1]
 def tot(x):
  t=np.zeros((w.shape[1],*x.shape[1:]))
  t[ids[start]]=np.add.reduceat(x,start,axis=0)
  return np.tensordot(w,t,axes=(1,0))
 n=tot(np.ones((len(y),1)))
 assert n.min()>0
 obs=tot(y*y)-tot(y)**2/n
 err=p-y
 a=abs(err).mean(0)
 a=(a[1:]-a[:1]).transpose(1,0,2)
 m=(err**2).mean(0)
 m=(m[1:]-m[:1]).transpose(1,0,2)
 out=np.stack([withzero(tot(a)/n[:,None,:]),withzero(-tot(m)/obs[:,None,:])])
 assert np.isfinite(out).all()
 return out
def add_ci(d,f,st,co,bh,out):
 ci=np.quantile(d[:,1:],[.025,.975],axis=1)
 for k,v in enumerate(VAR):
  row=dict(fold=f,station=st,cohort=co,block_h=bh,variant=v,h=np.arange(13))
  for i,name in enumerate(['delta_MAE','delta_NSE']):
   row[name]=d[i,0,k];row[name+'_lo']=ci[0,i,k];row[name+'_hi']=ci[1,i,k]
  out.append(pd.DataFrame(row))
def main():
 assert (A/'checks.csv').exists()
 assert len(pd.read_csv(A/'checks.csv'))==3456
 site=[];allci=[];master={}
 for i,st in enumerate(SITES):
  totals={}
  for f in YEARS:
   u,y,p=inputs(f,i)
   t=C[:E['design'][f]['train_hours'],i];q=np.nanpercentile(t,90)
   mon=SEAS[u[:,None]+H]
   for co,ok in [('common',COMMON[u]),('station',np.ones(len(u),bool))]:
    for bh in (168,336):
     x=blocks(f,bh,u[ok],y[ok],p[:,:,ok,:])
     add_ci(x,f,st,co,bh,allci)
     totals[co,bh]=totals.get((co,bh),0)+x/4
     master[f,co,bh]=master.get((f,co,bh),0)+x/8
    for name,m in [('all',np.ones_like(y,bool)),('Nov_Apr',(mon<=4)|(mon>=11)),('May_Oct',(mon>=5)&(mon<=10)),('high_train_p90',y>q)]:
     keep=m&ok[:,None]
     assert keep.sum(0).min()>0
     # Error statistics by seed and lead, metric first then station/year aggregation.
     n=keep.sum(0)
     z=p-y
     mae=(abs(z)*keep).sum(2)/n
     mse=((z*z)*keep).sum(2)/n
     sst=(((y-(y*keep).sum(0)/n)**2)*keep).sum(0)
     nse=1-mse*n/sst
     rmse=np.sqrt(mse)
     for j,v in enumerate(ALL):
      for k,s in enumerate(SEEDS):
       site.append(pd.DataFrame(dict(station=st,fold=f,cohort=co,subset=name,variant=v,seed=s,h=np.arange(1,13),n=n,MAE=mae[k,j],RMSE=rmse[k,j],NSE=nse[k,j],delta_MAE=mae[k,j]-mae[k,0],delta_NSE=nse[k,j]-nse[k,0])))
   del p
  for (co,bh),arr in totals.items():add_ci(arr,'rolling',st,co,bh,allci)
  print('scored',st,flush=True)
 for (f,co,bh),arr in master.items():add_ci(arr,f,'network',co,bh,allci)
 for co in ['station','common']:
  for bh in (168,336):add_ci(np.mean([master[f,co,bh] for f in YEARS],0),'rolling','network',co,bh,allci)
 t=pd.concat(site,ignore_index=True)
 cols=['MAE','RMSE','NSE','delta_MAE','delta_NSE']
 k=['station','fold','cohort','subset','variant','seed']
 a=t.groupby(k,as_index=False)[cols].mean();a['h']=0
 t=pd.concat([t,a],ignore_index=True)
 save(t,AB/'seed_scores.csv')
 K=['station','cohort','subset','variant','seed','h']
 y=t.groupby(K,as_index=False)[cols].mean();y['fold']='rolling'
 z=pd.concat([t,y],ignore_index=True)
 m=z.groupby(K[1:]+['fold'],as_index=False)[cols].mean();m['station']='network'
 save(m,AB/'macro_per_seed.csv')
 res=pd.concat([z,m],ignore_index=True).groupby(['station','fold','cohort','subset','variant','h'])
 s=res[cols].mean().join(res[cols].std().add_suffix('_seed_sd')).reset_index()
 save(s,AB/'summary.csv');save(s.query("station=='network'"),OUT/'Ablation_scores.csv')
 b=pd.concat(allci,ignore_index=True)
 j=b.merge(s.query("subset=='all'"),on=['station','fold','cohort','variant','h'],suffixes=['','_check'],validate='many_to_one')
 assert len(b)==len(j)==9*5*2*2*6*13
 for metric in ['delta_MAE','delta_NSE']:np.testing.assert_allclose(j[metric],j[metric+'_check'],atol=1.e-7)
 ref=pd.read_csv(O/'Performance.csv').query("model=='CNN_GRU' and fold!='fixed' and part=='test'").replace({'fold':{'rolling_equal_year':'rolling'}})
 w=ref.merge(s.query("variant=='full' and subset=='all' and station=='network'"),on=['fold','cohort','h'],suffixes=('_ref',''),validate='one_to_one')
 assert len(w)==130
 for metric in ['MAE','RMSE','NSE','MAE_seed_sd']:np.testing.assert_allclose(w[metric],w[metric+'_ref'],rtol=1.e-7,atol=1.e-7)
 save(b,AB/'intervals.csv')
 save(b.query("station=='network' or fold=='rolling'"),OUT/'Ablation_paired.csv')
 print('verified all paired contrasts and full comparator with Day 3',flush=True)
if __name__=='__main__':main()
