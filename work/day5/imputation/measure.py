"""Paired forecast summaries and synchronized temporal bootstrap, all leads."""
from run import A,D,P,E,seeds,sites,years,read,digest
import numpy as np
import pandas as pd
M=P['methods']
S=['all','Nov_Apr','May_Oct']
B=[7,14]
Bdraws=2000
contrasts=[(1,0),(2,0),(3,0),(2,1),(3,1),(2,3)]
def labels(f,idx):
 starts=pd.Timestamp(E['design'][f]['test_start'])+pd.to_timedelta(idx,unit='h')
 month=np.array([(starts+pd.Timedelta(hours=i)).month for i in range(12)])
 cold=(month>=11)|(month<=4)
 return np.stack([np.ones_like(cold),cold,~cold])
def compress(x,block,nblocks):
 # Sum on occupied blocks of test-year time, including empty calendar blocks as zeros.
 cuts=np.r_[0,np.where(block[1:]!=block[:-1])[0]+1]
 out=np.zeros(x.shape[:-1]+(nblocks,),dtype=np.float64)
 out[...,block[cuts]]=np.add.reduceat(x,cuts,axis=-1,dtype=np.float64)
 return out
def draws(f,days):
 test_hours=E['design'][f]['test_hours']
 nblocks=(test_hours+days*24-1)//(days*24)
 rng=np.random.default_rng([20261229,7001,days,int(f[1:])])
 picks=rng.integers(nblocks,size=(Bdraws,nblocks))
 counts=np.zeros((Bdraws,nblocks),dtype=np.float64)
 np.add.at(counts,(np.arange(Bdraws)[:,None],picks),1.)
 assert (counts.sum(1)==nblocks).all()
 return counts
def residuals(f,station,idx):
 fit=[]
 for seed in seeds:
  parent=A/'cells'/f/str(seed)
  rc=read(parent/(station+'_masked.json'))
  row=read(parent/(station+'_replay.json'))
  assert all(rc[k]==row[k] for k in ('station','seed','fold','n','weight_sha256','forecast_sha256','training_hash'))
  assert rc['seed']==seed and rc['station']==station and rc['fold']==f and rc['n']==len(idx)
  file=parent/(station+'.npz')
  assert digest(file)==rc['residual_sha256']
  with np.load(file) as v:
   assert np.array_equal(v['index'],idx)
   errors=v['errors']
  assert errors.shape==(10,len(idx),12) and np.isfinite(errors).all()
  # Verify original errors independently on every retained issue.
  root=D/'runs'/f/str(seed)
  pred=root/'predictions/test'/station/'CNN_GRU.npz'
  assert digest(pred)==rc['forecast_sha256']
  with np.load(pred) as v:
   start=idx+E['design'][f]['rows']-E['design'][f]['test_hours']
   row=np.searchsorted(v['starts'],start)
   assert np.array_equal(v['starts'][row],start)
   assert np.array_equal(v['prediction'][row]-v['actual'][row],errors[0])
  fit.append(errors)
 a=np.stack(fit)
 # [seed, replicate, method, lead, origin]
 out=np.empty((3,3,4,12,len(idx)))
 out[:,:,0]=a[:,None,0].swapaxes(-1,-2)
 out[:,:,1:]=a[:,1:].reshape(3,3,3,len(idx),12).swapaxes(-1,-2)
 return out
def arrays():
 # per-fold/station/season/lead/model seed/mask/strategy, then MAE, signed error, displacement
 shape=(8,3,12,3,3,4)
 point=np.empty((4,)+shape+(3,))
 nobs=np.empty((4,3,12),dtype=int)
 # rolling site/season/lead/method/metric, then resample
 boot={day:np.zeros((8,3,12,4,2,Bdraws)) for day in B}
 return point,nobs,boot
def measure(f,idx,point,nobs,boot):
 k=years.index(f)
 take=labels(f,idx)
 nobs[k]=take.sum(-1)
 assert (nobs[k]>0).all() and (nobs[k,0]==nobs[k,1]+nobs[k,2]).all()
 # Compute two synchronized block schedules once per fold.
 weights={days:draws(f,days) for days in B}
 den={days:compress(take,idx//(24*days),w.shape[1])@w.T for days,w in weights.items()}
 for site,st in enumerate(sites):
  err=residuals(f,st,idx)
  for metric in range(3):
   if metric==0:values=np.abs(err)
   if metric==1:values=err
   if metric==2:values=np.abs(err-err[:,:,:1])
   # Average each cell across eligible hours first.
   total=np.einsum('srmln,qln->qlsrm',values,take.astype('float64'),optimize=False)
   point[k,site,...,metric]=total/nobs[k,:,:,None,None,None]
   if metric<2:
    mean=values.mean((0,1)).transpose(1,0,2)
    num=mean[None,:,:,:]*take[:,:,None,:]
    compare=num.sum(-1)/nobs[k,:,:,None]
    assert np.allclose(compare,point[k,site,...,metric].mean((2,3)),rtol=2e-11,atol=1e-9)
    for days,w in weights.items():
     blocks=compress(num,idx//(24*days),w.shape[1])
     assert np.allclose(blocks.sum(-1),num.sum(-1),rtol=1e-12,atol=1e-8)
     d=den[days][:,:,None,:]
     with np.errstate(invalid='ignore',divide='ignore'):
      boot[days][site,:,:,:,metric,:]+=(blocks@w.T)/d/4.0
  del err,values
 assert np.all(point[k,:,:,:,:,:,0,2]==0)
 assert np.allclose(point[k,:,:,:,:,:,0,:].std(axis=4),0,atol=1e-10)
def intervals(v):
 vals=v[np.isfinite(v)]
 assert len(vals)>0.9*Bdraws
 return (*np.percentile(vals,[2.5,97.5]),len(vals))
def results(point,nobs,boot):
 annual=[];scores=[];paired=[];variability=[]
 for st in ['network']+sites:
  p=point.mean(1) if st=='network' else point[:,sites.index(st)]
  v={days:(arr.mean(0) if st=='network' else arr[sites.index(st)]) for days,arr in boot.items()}
  for q,season in enumerate(S):
   for lead in range(12):
    h=lead+1
    cell=p[:,q,lead]
    # [fold, seed, mask, strategy, measure]
    mu=cell.mean((0,1,2))
    base=dict(station=st,target_season=season,lead_h=h,origins=int(nobs[:,q,lead].sum()))
    for method,name in enumerate(M):
     x=dict(**base,method=name,MAE=mu[method,0],bias=mu[method,1],mean_abs_displacement=mu[method,2])
     for days,dist in v.items():
      for i,label in enumerate(['MAE','bias']):
       lo,hi,nn=intervals(dist[q,lead,method,i])
       x[f'{label}_lo_{days}d']=lo
       x[f'{label}_hi_{days}d']=hi
       x[f'draws_{days}d']=nn
     scores.append(x)
     for year,f in enumerate(years):
      a=cell[year,:,:,method].mean((0,1))
      annual.append(dict(fold=f,station=st,target_season=season,lead_h=h,origins=int(nobs[year,q,lead]),method=name,MAE=a[0],bias=a[1],mean_abs_displacement=a[2]))
     if st=='network' or h==12:
      z=cell[:,:,:,method].mean(0)
      for si,seed in enumerate(seeds):
       for r in range(3):
        variability.append(dict(**base,method=name,seed=seed,mask=r+1,MAE=z[si,r,0],bias=z[si,r,1],mean_abs_displacement=z[si,r,2]))
    for a,b in contrasts:
     x=dict(**base,method=M[a],reference=M[b])
     for mi,key in enumerate(['dMAE','dBias']):
      diff=cell[:,:,:,a,mi]-cell[:,:,:,b,mi]
      x[key]=diff.mean()
      x[key+'_seed_sd']=diff.mean((0,2)).std(ddof=1)
      x[key+'_mask_sd']=diff.mean((0,1)).std(ddof=1)
      assert abs(diff.mean()-(mu[a,mi]-mu[b,mi]))<1e-9
      for days,dist in v.items():
       effect=dist[q,lead,a,mi]-dist[q,lead,b,mi]
       lo,hi,nn=intervals(effect)
       x[f'{key}_lo_{days}d']=lo
       x[f'{key}_hi_{days}d']=hi
       x[f'draws_{days}d']=nn
     paired.append(x)
 return [pd.DataFrame(t) for t in (scores,paired,annual,variability)]
