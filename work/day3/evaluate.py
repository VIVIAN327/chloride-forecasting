"""Verification and scoring for the pre-defined splits. No model fitting."""
from design import *
import numpy as np,pandas as pd
EXP=rd(D/'experiment.json')
if not FEAT.is_file() or sha(FEAT)!=EXP['source_sha256']:
 raise RuntimeError('Missing or changed features.csv')
DATA=pd.read_csv(FEAT,index_col=0,parse_dates=[0],float_precision='round_trip')
G=DATA.index.to_numpy(dtype='datetime64[ns]')
C=DATA[[s+'_Cl' for s in SITES]].to_numpy()
H=np.arange(12);VALID=np.zeros_like(C,dtype=bool)
VALID[48:-11]=np.lib.stride_tricks.sliding_window_view(np.isfinite(C)&(C>0),13,axis=0)[47:].all(axis=2)
COMMON=VALID.all(axis=1)
B=EXP['baselines']
SEAS=np.array(DATA.index.month)
STATS=['MAE','RMSE','NSE','KGE','PBIAS','mean_bias','nMAE','nRMSE','MAE_skill','MSE_skill','r','r2','POD','FAR','CSI','n_negative']
SC=D/'scores';SC.mkdir(exist_ok=True)
def window(f,part):
 a=EXP['design'][f];v=a['train_hours'];t=v+a['validation_hours'];u=a['rows']
 return (v,t) if part=='validation' else (t,u)
def origins(f,part,i):
 a,b=window(f,part);return np.flatnonzero(VALID[a:b-11,i])+a
def path(f,m,s,st,part):
 root=run(f,s) if m in MODELS else W/'seed_baselines'/f
 return root/'predictions'/part/st/(m+'.npz')
def read_pred(f,part,i,u,m,s):
 with np.load(path(f,m,s,SITES[i],part),allow_pickle=False) as z:
  idx=u[:,None]+H
  assert np.array_equal(z['starts'],u) and np.array_equal(z['issue_time'],G[u])
  assert np.array_equal(z['target_start'],G[idx]) and np.array_equal(z['target_times'],G[idx]+np.timedelta64(1,'h'))
  np.testing.assert_allclose(z['last_chloride'],C[u-1,i],rtol=1e-12,atol=1e-9)
  np.testing.assert_allclose(z['actual'],C[idx,i],rtol=1e-12,atol=1e-9)
  p=z['prediction']
  assert p.shape==idx.shape and np.isfinite(p).all()
  return p
def safe(a,b):
 with np.errstate(invalid='ignore',divide='ignore'):return np.where(b!=0,a/b,np.nan)
def score(y,p,b,mask):
 def S(x):return np.where(mask,x,0.).sum(0)
 n=mask.sum(0);my=safe(S(y),n);mp=safe(S(p),n)
 sy=np.sqrt(safe(S((y-my)**2),n));sp=np.sqrt(safe(S((p-mp)**2),n))
 r=safe(S((y-my)*(p-mp)),n*sy*sp)
 kge=1-np.sqrt((r-1)**2+(safe(sp,sy)-1)**2+(safe(mp,my)-1)**2)
 e=p-y;eb=b-y;mae=safe(S(abs(e)),n);rmse=np.sqrt(safe(S(e**2),n))
 hit=S((p>640)&(y>640));fp=S((p>640)&(y<=640));fn=S((p<=640)&(y>640))
 return dict(h=H+1,n=n,obs_mean=my,obs_sd=sy,MAE=mae,RMSE=rmse,NSE=1-safe(S(e**2),S((y-my)**2)),
  KGE=kge,PBIAS=100*safe(S(e),S(y)),mean_bias=mp-my,nMAE=safe(mae,sy),nRMSE=safe(rmse,sy),
  MAE_skill=1-safe(S(abs(e)),S(abs(eb))),MSE_skill=1-safe(S(e**2),S(eb**2)),
  r=r,r2=r**2,POD=safe(hit,hit+fn),FAR=safe(fp,hit+fp),CSI=safe(hit,hit+fp+fn),n_negative=S(p<0))
def save(t,p):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
 tmp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
 t.to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.12g');tmp.replace(p)
def evaluate(f,s):
 out=[];checks=[];models=MODELS if s else B
 for i,st in enumerate(SITES):
  q90=np.quantile(C[:EXP['design'][f]['train_hours'],i][np.isfinite(C[:EXP['design'][f]['train_hours'],i])],.9)
  for part in ['validation','test']:
   u=origins(f,part,i);common=COMMON[u];idx=u[:,None]+H;months=SEAS[idx]
   y=C[idx,i];ref=C[u-1,i,None]
   assert common.sum()==EXP['design'][f][part+'_common']
   masks={'all':np.ones_like(y,bool)}
   if part=='test':masks.update(Nov_Apr=(months<=4)|(months>=11),May_Oct=(months>=5)&(months<=10),Nov_Mar=(months<=3)|(months>=11),high_train_p90=y>q90)
   for m in models:
    p=read_pred(f,part,i,u,m,s)
    row=dict(fold=f,station=st,part=part,model=m,seed=s)
    hsh=hashlib.sha256(np.ascontiguousarray(p,dtype='<f8').tobytes()).hexdigest()
    checks.append(dict(**row,n=len(u),common=int(common.sum()),prediction_sha256=hsh,n_negative=int((p<0).sum()),train_q90=q90))
    if s:
     rec=rd(rc(run(f,s),'fit' if part=='validation' else 'test',m,st))
     assert abs(rec['mae']-np.mean(abs(p-y)))<1e-8 and rec['n']==len(u)
    for label,mask in masks.items():
     for co,mm in [('station',mask),('common',mask&common[:,None])]:
      out.append(pd.DataFrame(dict(**row,cohort=co,subset=label,**score(y,p,ref,mm))))
 result=pd.concat(out,ignore_index=True)
 save(pd.DataFrame(checks),SC/f'{f}_{s}_integrity.csv')
 save(result,SC/f'{f}_{s}.csv')
 return result
def cell(f,s):
 p=SC/f'{f}_{s}.csv'
 if not p.is_file() or not (SC/f'{f}_{s}_integrity.csv').is_file():return evaluate(f,s)
 return pd.read_csv(p)
def macros(t):
 a=t[t.subset=='all']
 k=['fold','part','cohort','model','seed']
 t1=a.groupby(k+['h'],as_index=False)[STATS].mean()
 t0=t1.groupby(k,as_index=False)[STATS].mean();t0['h']=0
 return pd.concat([t1,t0],ignore_index=True)
def aggregate(rows):
 k=['fold','part','cohort','model','h']
 g=rows.groupby(k)
 a=g[STATS].mean().join(g[STATS].std().add_suffix('_seed_sd'));a['n_runs']=g.size()
 return a.reset_index()
def baselines():
 df=pd.concat([evaluate(f,0) for f in FOLDS]);m=macros(df)
 save(m,O/'Baseline_scores.csv');save(df,SC/'baselines.csv')
 print(m.query("part=='test' and cohort=='common' and h==12").pivot(index='fold',columns='model',values='MAE').round(3).to_string(),flush=True)
def finalize_fold(f):
 # Always recompute scores from verified predictions during a full evaluation.
 t=pd.concat([evaluate(f,s) for s in [0]+SEEDS],ignore_index=True)
 g=['fold','part','cohort','subset','station','model','h']
 gr=t.groupby(g);z=gr[['n','obs_mean','obs_sd']+STATS].mean().join(gr[STATS].std().add_suffix('_seed_sd'))
 z['n_runs']=gr.size();z=z.reset_index()
 assert gr.n.nunique().max()==1
 per=macros(t);sm=aggregate(per)
 chk=pd.concat([pd.read_csv(SC/f'{f}_{s}_integrity.csv') for s in [0]+SEEDS])
 c=chk.groupby(['fold','station','part','model']).prediction_sha256.agg(['size','nunique']).reset_index().rename(columns={'size':'n_runs','nunique':'distinct_output_matrices'})
 save(c,SC/f'{f}_duplicates.csv')
 save(z,SC/f'{f}_station_summary.csv');save(per,SC/f'{f}_macro_per_seed.csv');save(sm,SC/f'{f}_summary.csv')
 lead=sm.query("part=='validation' and cohort=='common' and h==0 and model in @MODELS").sort_values('MAE').iloc[0]
 print('validation choice',f,lead.model,lead.MAE,flush=True)
 if f=='fixed':save(sm,O/'Fixed_summary.csv')
 ss=[SC/f'{fi}_summary.csv' for fi in FOLDS[1:]]
 if all(p.exists() for p in ss):save(pd.concat([pd.read_csv(p) for p in ss]),O/'Annual_summary.csv')
if __name__=='__main__':
 if len(sys.argv)==1:baselines()
 elif sys.argv[1]=='fold':finalize_fold(sys.argv[2])
 else:cell(sys.argv[1],int(sys.argv[2]))
