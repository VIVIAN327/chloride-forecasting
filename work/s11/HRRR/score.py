"""Paired scores, reusing the same resampled dates across every station, seed, lead and method."""
from sample import *
from functools import lru_cache
z=np.load('locked.npz')
s=z['test8'];t=pd.DatetimeIndex(z['time'][s]);cl=z['raw']
y=cl[s[:,None]+np.arange(12)]
assert y.shape==(len(t),12,8)
ok=z['ok6'][s];ok12=z['ok12'][s]
sub={'all':np.ones(len(t),bool),'original_time':ok,'both_ages_timed':ok&ok12,'Nov-Apr':np.isin(t.month,[11,12,1,2,3,4]),'May-Oct':np.isin(t.month,[5,6,7,8,9,10])}
sub['cycle_changes']=((t.hour.to_numpy()+5-6)%12)<6
@lru_cache(None)
def sampler(group,b):
 sel=sub[group]; label=(((t[sel]-pd.Timestamp('2020-04-01'))/pd.Timedelta(days=1)).astype(int)//b).to_numpy()
 n=(365+b-1)//b
 rng=np.random.default_rng(202012+b)
 draws=rng.integers(0,n,size=(2000,n));mat=np.zeros((2000,n),dtype=np.int32)
 np.add.at(mat,(np.arange(2000)[:,None],draws),1)
 denom=mat@np.bincount(label,minlength=n)
 assert (denom>0).all()
 return (mat/denom[:,None]),label,len(np.unique(label))
def ci(d,group,b):
 m,lab,n=sampler(group,b)
 selected=d[sub[group]]
 sums=np.zeros((m.shape[1],selected.shape[1]))
 np.add.at(sums,lab,selected)
 return np.quantile(m@sums,[.025,.975],axis=0),n
def saved():
 for model in ['Ridge','Cal','Trees']:
  if not (Path('pred')/f'{model}_7.npz').exists():continue
  files=[np.load(Path('pred')/f'{model}_{j}.npz') for j in range(8)]
  assert all(np.array_equal(f['s'],s) for f in files)
  arr=np.stack([f['pred'] for f in files],axis=3)
  assert arr.shape[0:2]==(3,len(s)) and arr.shape[3]==8
  H=[12] if model=='Trees' else list(range(1,13))
  assert arr.shape[2]==len(H) and np.isfinite(arr).all()
  yield model,H,arr
def run():
 rows=[];sta=[];est=[];daily=[];selrec=[]
 for name,H,P in saved():
  for j,station in enumerate(sites):
   z0=np.load(Path('pred')/f'{name}_{j}.npz')
   u=z0['selection'].reshape(3,len(H),-1,2)
   for vi in range(3):
    for i,h in enumerate(H):
     for ii,(param,mae) in enumerate(u[vi,i]):
      selrec.append([name,station,[0,6,12][vi],h,seeds[ii] if name=='Cal' else (42 if name=='Trees' else ''),'rounds' if name=='Trees' else 'alpha',param,mae])
  truth=y[:,np.array(H)-1];err=P-truth[None,:,:,:,None]
  mae=np.abs(err).mean(-1);mse=(err**2).mean(-1);bias=err.mean(-1)
  for a in [1,2]:
   loss=mae[a]-mae[0]
   for group,mask in sub.items():
    if mask.sum()<100:continue
    if (a==2 and group=='original_time') or (a==1 and group=='both_ages_timed'): continue
    av=mae[:,mask].mean((1,3));rr=np.sqrt((err[:,mask]**2).mean(axis=1)).mean(axis=(2,3));bi=bias[:,mask].mean((1,3))
    daily_d=loss.mean(2)
    blocks={}
    for w in [7,14]:
     ci0,n=ci(daily_d,group,w);blocks[w]=[ci0,n]
    for q,h in enumerate(H):
     row=dict(model=name,age=6*a,group=group,h=h,n=int(mask.sum()),mae0=av[0,q],mae1=av[a,q],change=av[a,q]-av[0,q],rmse0=rr[0,q],rmse1=rr[a,q],bias0=bi[0,q],bias1=bi[a,q])
     for w in blocks:
      lim,n=blocks[w]
      row.update({f'lo{w}':lim[0,q],f'hi{w}':lim[1,q],f'blocks{w}':n})
     rows.append(row)
    if group=='all':
     band,_=ci(loss[:,-1,:],group,7)
     for j,st in enumerate(sites):
      for q,h in enumerate(H):
       sta.append(dict(model=name,age=6*a,station=st,h=h,n=len(t),mae0=mae[0,:,q,j].mean(),mae1=mae[a,:,q,j].mean(),change=loss[:,q,j].mean(),lo7=band[0,j] if h==12 else '',hi7=band[1,j] if h==12 else ''))
     for month in np.unique(t.strftime('%Y-%m')):
      m=t.strftime('%Y-%m')==month
      daily.append([name,6*a,month,m.sum(),ok[m].sum(),mae[0,m,-1].mean(),mae[a,m,-1].mean(),loss[m,-1].mean()])
     for k in range(P.shape[-1]):
      v=np.abs(err[:,:,-1,:,k]).mean((1,2))
      est.append([name,6*a,seeds[k] if name=='Cal' else (42 if name=='Trees' else ''),v[0],v[a],v[a]-v[0]])
 assert rows, 'Run at least one complete model family first'
 R=pd.DataFrame(rows);R.to_csv('paired_results.csv',index=False)
 pd.DataFrame(sta).to_csv('station_results.csv',index=False)
 pd.DataFrame(est,columns='model age seed mae0 mae1 delta12'.split()).to_csv('by_seed.csv',index=False)
 pd.DataFrame(daily,columns='model age month n timed6 mae0 mae1 delta12'.split()).to_csv('by_month.csv',index=False)
 pd.DataFrame(selrec,columns='model station age h seed parameter choice validation_mae'.split()).to_csv('selection.csv',index=False)
 out=R.query("h==12 and (age==6 or group=='all')")[['model','age','group','n','mae0','mae1','change','lo7','hi7','lo14','hi14']]
 print(out.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
if __name__=='__main__':run()
