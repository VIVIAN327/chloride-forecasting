"""Exploratory weather stratification of retraining contrasts, on identical target-hour support."""
from abscore import *
import time
def analyze():
 root=W/'event_mechanisms/rainfall'
 dw=pd.read_csv(root/'weather_by_station.csv.gz',parse_dates=['time_est'])
 ref=pd.read_csv(root/'network.csv').query("scenario=='L20' and model=='CNN_GRU'").set_index(['cohort','category'])
 cat=['low','liquid_only','melt_only','mixed'];hs=[1,5,12]
 frames=[];detail=[];data={}
 for f in YEARS:
  first,end=window(f,'test')
  size=end-first
  for i,st in enumerate(SITES):
   u,y,p=inputs(f,i)
   a=dw[(dw.fold==f)&(dw.station==st)].sort_values('time_est').reset_index(drop=True)
   assert np.array_equal(a.time_est.to_numpy(),DATA.index[first:end].to_numpy())
   for co in ['common','station']:
    origins0=u[COMMON[u]] if co=='common' else u
    targets=np.intersect1d(np.intersect1d(origins0,origins0+4),origins0+11)
    assert np.array_equal(targets-first,np.flatnonzero(a[co+'_same_target']))
    ix=np.searchsorted(u,targets[:,None]-np.array(hs)[None,:]+1)
    err=np.stack([np.abs(p[:,:,ix[:,k],h-1]-y[ix[:,k],h-1]) for k,h in enumerate(hs)],axis=-1)
    avg=err.mean(0).transpose(1,0,2)
    for name in cat:
     mask=a.category.values[targets-first]==name
     j=targets[mask]-first
     if len(j):
      for m,variant in enumerate(ALL):
       z=avg[mask,m].mean(0)
       detail.append(dict(fold=f,station=st,cohort=co,category=name,variant=variant,n=len(j),MAE1=z[0],MAE5=z[1],MAE12=z[2]))
     for bh in [168,336]:
      key0=(co,name,bh)
      if key0 not in data:data[key0]=np.zeros((2001,1+len(ALL)*3))
      w=weights(f,bh)
      if len(j):
       blocks=j//bh
       firsts=np.r_[0,np.flatnonzero(np.diff(blocks))+1]
       arr=np.column_stack((np.ones(len(j)),avg[mask].reshape(len(j),-1)))
       data[key0]+=w[:,blocks[firsts]]@np.add.reduceat(arr,firsts,axis=0)
   del p,err
  print('checked',f,flush=True)
 for (co,name,bh),q in data.items():
  n=q[:,0];values=q[n>0,1:].reshape(-1,len(ALL),3)/n[n>0,None,None]
  assert n[0]==ref.loc[(co,name),'n']
  np.testing.assert_allclose(values[0,0],ref.loc[(co,name),['MAE1','MAE5','MAE12']].to_numpy(float),rtol=1e-7,atol=1e-7)
  diff=values-values[:,0:1,:]
  lim=np.percentile(diff[1:],[2.5,97.5],axis=0)
  for m,variant in enumerate(ALL):
   for k,h in enumerate(hs):
    frames.append(dict(cohort=co,category=name,block_h=bh,n=int(n[0]),n_bootstrap=len(diff)-1,model=variant,h=h,MAE=values[0,m,k],delta_MAE=diff[0,m,k],lo=lim[0,m,k],hi=lim[1,m,k]))
 save(pd.DataFrame(frames),OUT/'Ablation_weather.csv')
 save(pd.DataFrame(detail),AB/'weather_by_station.csv')
 print('Weather contrasts verified',flush=True)

if __name__=='__main__':analyze()
