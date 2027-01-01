"""Re-sum all 24 player orders and compute origin/seed/year standardized group shares."""
from spec import *
from evaluate import DATA,COMMON,C,H,G,window,origins,save
import pandas as pd,numpy as np,itertools
ZONE=A/'shap';STORE=A/'interpret';STORE.mkdir(exist_ok=True)
def permuted(v):
 z=np.zeros((len(v),12,4))
 for order in itertools.permutations(range(4)):
  k=0
  for j in order:
   nxt=k+(1<<j)
   z[:,:,j]+=v[:,nxt]-v[:,k];k=nxt
 return z/24
def component(f,s,st):
 meta=rd(ZONE/f/str(s)/(st+'.json'));file=ZONE/f/str(s)/(st+'.npz')
 assert sha(file)==meta['output_hash'] and sha(A/'explain.py')==meta['script_hash']
 assert meta['station']==st and meta['seed']==s and meta['fold']==f
 i=SITES.index(st)
 with np.load(file) as z:
  u=z['origins'];bg=z['background'];A1=z['coalition_halves'];m=A1.mean(0)
  phi=permuted(m);dyn=permuted(z['flat'])
  assert len(u)==192 and len(bg)==32
  assert COMMON[u].all() and COMMON[bg].all() and min(u)>=window(f,'test')[0]
  assert max(bg)+11<E['design'][f]['train_hours'] and max(u)+11<E['design'][f]['rows']
  assert np.array_equal(G[u],z['issue_time']) and np.array_equal(G[bg],z['background_time'])
  np.testing.assert_allclose(z['actual'],C[u[:,None]+H,i],atol=1.e-8)
  np.testing.assert_allclose(m[:,15],z['prediction'],atol=1.e-8)
  np.testing.assert_allclose(phi,z['concentration'],atol=1.e-8)
  np.testing.assert_allclose(dyn,z['dynamics'],atol=1.e-8)
  delta=phi.copy();delta[:,:,0]-=C[u-1,i,None]-C[bg-1,i].mean()
  np.testing.assert_allclose(delta,z['change'],atol=1.e-8)
  np.testing.assert_allclose(delta.sum(2),z['prediction']-C[u-1,i,None]-(z['baselines'].mean(0)-C[bg-1,i].mean()),atol=1.e-8)
  alts={'concentration':phi,'change':delta,'dynamics':dyn,'background_A':permuted(A1[0]),'background_B':permuted(A1[1])}
  # Explicitly restrict the alternate dynamic analysis to groups with observed endpoints.
  records=[]
  for what,arr in alts.items():
   for gr in ['all','all_endpoints_observed','first_half','second_half','cold','warm']:
    if gr in ('first_half','second_half'):ix=np.arange(len(u))%2==int(gr=='second_half')
    elif gr in ('cold','warm'):
     mm=DATA.index[u].month
     ix=((mm<=4)|(mm>=11)) if gr=='cold' else ((mm>=5)&(mm<=10))
    elif gr=='all_endpoints_observed':ix=(z['latest_observed']==1).all(axis=1)
    else:ix=np.ones(len(u),bool)
    if gr!='all' and what not in ('concentration','change','dynamics'):continue
    if ix.sum()==0:continue
    mat=arr[ix];abs_mean=abs(mat).mean(0);signed=mat.mean(0)
    frac=100*abs_mean/abs_mean.sum(1,keepdims=True)
    assert np.max(abs(frac.sum(1)-100))<1e-7
    item=dict(fold=f,seed=s,station=st,quantity=what,sample=gr,n=ix.sum(),h=np.repeat(np.arange(1,13),4),group=np.tile(z['groups'],12),mean_abs=abs_mean.ravel(),mean_signed=signed.ravel(),share_pct=frac.ravel())
    if what=='concentration' and gr=='all':
     item['replacement_dMAE']=z['replacement_dMAE'].mean(0).ravel()
     item['observed_input_fraction']=np.tile(z['group_observed'].mean(0),12)
    records.append(pd.DataFrame(item))
  return pd.concat(records,ignore_index=True),meta,u,bg
def main():
 frames=[];audit=[];samples=[]
 for f in FOLDS:
  ref=None
  for s in SEEDS:
   for st in SITES:
    z,meta,u,bg=component(f,s,st)
    if ref is None:
     for part,r in [('training_background',bg),('test',u)]:
      samples.append(pd.DataFrame(dict(fold=f,part=part,origin_index=r,issue_time=G[r],arm=np.where(np.arange(len(r))%2==0,'A','B'))))
     ref=(u,bg)
    assert np.array_equal(u,ref[0]) and np.array_equal(bg,ref[1])
    frames.append(z);audit.append(meta)
  print('checked',f,flush=True)
 assert len(audit)==360
 x=pd.concat(frames,ignore_index=True)
 save(pd.concat(samples),OUT/'SHAP_origins.csv');save(pd.DataFrame(audit),STORE/'verification.csv')
 save(x,STORE/'per_model.csv')
 cols=['mean_abs','mean_signed','share_pct','replacement_dMAE','observed_input_fraction']
 key=['quantity','sample','station','seed','h','group']
 zr=x[x.fold!='fixed'].groupby(key,as_index=False)[cols+['n']].mean();zr['fold']='rolling'
 full=pd.concat([x,zr],ignore_index=True)
 network=full.groupby(['fold','quantity','sample','seed','h','group'],as_index=False)[cols+['n']].mean();network['station']='network'
 part=pd.concat([full,network],ignore_index=True)
 h=part.groupby(['fold','quantity','sample','station','h','group'])
 res=h[cols+['n']].mean().join(h[cols].std().add_suffix('_seed_sd')).reset_index()
 save(res,STORE/'aggregated.csv')
 save(res.query("sample=='all' and quantity in ['concentration','change','dynamics'] and fold in ['fixed','rolling']"),OUT/'SHAP.csv')
 save(res.query("station=='network'"),OUT/'SHAP_sensitivity.csv')
 print('verified all',len(audit),flush=True)
if __name__=='__main__':main()
