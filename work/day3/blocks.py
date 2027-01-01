"""Fixed-model conditional uncertainty on shared calendar blocks and identical issue cohorts."""
from evaluate import *
from itertools import combinations
import functools
L=B+MODELS
R=2000
CI=D/'intervals';CI.mkdir(exist_ok=True)
@functools.lru_cache(None)
def weights(fold,bh):
 a,b=window(fold,'test');k=(b-a+bh-1)//bh
 seed=7737+bh+FOLDS.index(fold)*701
 rng=np.random.default_rng(seed)
 return np.vstack([np.ones(k),rng.multinomial(k,np.ones(k)/k,size=R)]).astype(float)
def compute(fold,site,cohort,preds,truth,orig,bh):
 w=weights(fold,bh);block=(orig-window(fold,'test')[0])//bh
 k=w.shape[1];h=np.r_[True,block[1:]!=block[:-1]]
 def total(z):
  z=z.reshape(len(block),-1)
  v=np.zeros((k,z.shape[1]))
  v[block[h]]=np.add.reduceat(z,np.flatnonzero(h),axis=0)
  return w@v
 n=total(np.ones((len(block),1)))
 ty=total(truth);ssto=total(truth*truth)-safe(ty*ty,n)
 buf=np.empty((len(L),3,R+1,12))
 for j,name in enumerate(L):
  p=preds[name];r=p.shape[2];e=p-truth[:,:,None]
  # MAE and NSE are affine in the per-seed absolute and squared errors.
  # Pearson r^2 is nonlinear and must be computed individually, then averaged.
  buf[j,0]=safe(total(abs(e).mean(2)),n)
  buf[j,1]=1-safe(total((e*e).mean(2)),ssto)
  tp=total(p).reshape(R+1,12,r)
  sstp=total(p*p).reshape(R+1,12,r)-safe(tp*tp,n[:,:,None])
  cov=total(p*truth[:,:,None]).reshape(R+1,12,r)-safe(ty[:,:,None]*tp,n[:,:,None])
  r2=safe(cov**2,ssto[:,:,None]*sstp)
  buf[j,2]=np.mean(r2,axis=2)
 return buf
def bounds(a,name):
 lim=np.nanpercentile(a[1:],[2.5,97.5],axis=0)
 return {name:a[0],name+'_lo':lim[0],name+'_hi':lim[1]}
def collect(arr,fold,site,cohort,bh,metrics,declines,pairs):
 meta=dict(fold=fold,station=site,cohort=cohort,block_h=bh)
 for j,name in enumerate(L):
  d=arr[j];r=dict(**meta,model=name)
  metrics.append(pd.DataFrame(dict(**r,h=H+1,**bounds(d[0],'MAE'),**bounds(d[1],'NSE'),**bounds(d[2],'pearson_r2'),n_finite=np.isfinite(d[1,1:]).sum(axis=0))))
  for key,k in [('NSE',1),('pearson_r2',2)]:
   a=d[k,:,0]-d[k,:,4];b=d[k,:,4]-d[k,:,11]
   declines.append(dict(**r,stat=key,**bounds(a,'drop_1_5'),**bounds(b,'drop_5_12'),**bounds(a+b,'drop_1_12'),**bounds(a/4,'rate_early'),**bounds(b/7,'rate_late'),**bounds(a/4-b/7,'early_minus_late')))
 for j,k in combinations(range(len(L)),2):
  v=arr[j]-arr[k]
  # h=0 is the mean of the twelve lead-specific metrics.
  avg=np.concatenate([v.mean(axis=2,keepdims=True),v],axis=2)
  pairs.append(pd.DataFrame(dict(**meta,A=L[j],B=L[k],h=np.arange(13),**bounds(avg[0],'dMAE'),**bounds(avg[1],'dNSE'))))
def get_site(fold,i,seeds):
 u=origins(fold,'test',i);y=C[u[:,None]+H,i]
 pred={name:np.stack([read_pred(fold,'test',i,u,name,s) for s in (seeds if name in MODELS else [0])],axis=2) for name in L}
 return u,y,pred
def run_fold(fold,seeds=SEEDS):
 metrics=[];declines=[];pairs=[]
 macro={(co,bh):np.zeros((len(L),3,R+1,12)) for co in ('common','station') for bh in (168,336)}
 for i,site in enumerate(SITES):
  orig,y,p=get_site(fold,i,seeds)
  for co,keep in [('station',np.ones(len(orig),bool)),('common',COMMON[orig])]:
   cur={k:v[keep] for k,v in p.items()}
   for bh in (168,336):
    a=compute(fold,i,co,cur,y[keep],orig[keep],bh)
    macro[co,bh]+=a/8
    collect(a,fold,site,co,bh,metrics,declines,pairs)
  print('checked blocks',fold,site,flush=True)
  del p,cur
 for (co,bh),arr in macro.items():collect(arr,fold,'network',co,bh,metrics,declines,pairs)
 frame=pd.concat(metrics,ignore_index=True)
 ref=pd.read_csv(SC/(fold+'_station_summary.csv')).query("part=='test' and subset=='all'").rename(columns={'r2':'pearson_r2'})
 z=frame.query("station!='network' and block_h==168").merge(ref,on=['cohort','station','model','h'],suffixes=('_new','_ref'),validate='one_to_one')
 assert len(z)==8*7*12*2
 for j in ['MAE','NSE','pearson_r2']:np.testing.assert_allclose(z[j+'_new'],z[j+'_ref'],rtol=1e-8,atol=1e-8)
 save(frame,CI/(fold+'_metrics.csv'));save(pd.DataFrame(declines),CI/(fold+'_decline.csv'));save(pd.concat(pairs),CI/(fold+'_paired.csv'))
 for (co,bh),a in macro.items():np.save(CI/f'{fold}_{co}_{bh}.npy',a)
 put(CI/(fold+'_ok.json'),dict(fold=fold,metrics=len(frame),seeds=seeds))
def annual():
 metrics=[];declines=[];pairs=[]
 for co in ('common','station'):
  for bh in (168,336):
   a=np.mean([np.load(CI/f'{fold}_{co}_{bh}.npy') for fold in FOLDS[1:]],axis=0)
   collect(a,'rolling_equal_year','network',co,bh,metrics,declines,pairs)
 for name,v in [('metrics',pd.concat(metrics)),('decline',pd.DataFrame(declines)),('paired',pd.concat(pairs))]:
  allrows=pd.concat([pd.read_csv(CI/f'{fold}_{name}.csv') for fold in FOLDS]+[v],ignore_index=True)
  save(allrows,CI/f'{name}.csv');save(allrows.query("station=='network'"),O/f'Network_{name}.csv')
if __name__=='__main__':
 if sys.argv[1]=='annual':annual()
 else:run_fold(sys.argv[1])
