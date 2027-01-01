"""Post hoc robustness. Repeat 12 h XGBoost with fixed complexity and score on wider station-specific time-checked support."""
from fit_weather import *
from xgboost import XGBRegressor
from score import ci
rows=[];totals=[];rates=[]
start=time.time()
for j,site in enumerate(sites):
 base=np.load(f'pred/Trees_{j}.npz')
 common=Z['test8'];idx=Z['test'+str(j)];J=idx[Z['ok6'][idx]]
 I=indices(j)[:2]+[J];order=pd.Index(J).get_indexer(common);assert (order>=0).all()
 xx=hist(I);mu=Z['mu'][j*3];sd=Z['sd'][j*3]
 labels=((target(I[0],j)[:,-1]-mu)/sd).astype('float32')
 pred=[];n0,n1=base['selection'][:2,0].astype(int)
 for v,n in [(0,n0),(1,max(n0,n1))]:
  x=xx if not v else [np.column_stack((x,m.astype('float32'))) for x,m in zip(xx,wet(j,12,I,v))]
  model=XGBRegressor(objective="reg:squarederror",eval_metric="mae",n_estimators=int(n),max_depth=6,learning_rate=.05,subsample=1.,colsample_bytree=1.,reg_lambda=1.,tree_method="hist",device=os.getenv("XGB_DEVICE","cuda"),n_jobs=3,random_state=42)
  model.fit(x[0],labels,verbose=False)
  for l in ([n0] if not v else [n1,n0]):
   yp=model.predict(x[2],iteration_range=(0,int(l))).astype(float)*sd+mu
   pred.append(yp)
  del model
 pt=np.stack(pred)
 assert np.allclose(pt[:2,order],base['pred'][:2,:,0,0],atol=1.e-6,rtol=0)
 obs=target(J,j)[:,-1];loss=np.abs(pt-obs);allobs=target(idx,j)
 def stat(s):
  yt=target(s,j)
  return [len(s),int((yt[:,-1]>640).sum()),int(((yt.max(1)>640)&(Y[s-1,j]<=640)).sum())]
 for nam,ix in [('all_eligible',idx),('time_checked',J),('common',common)]:
  rates.append([site,nam,*stat(ix)])
 for name,ix in [('common',order),('time_checked',np.arange(len(J)))]:
  ll=loss[:,ix].mean(1)
  rows.append([site,name,len(ix),n0,n1,*ll,ll[1]-ll[0],ll[2]-ll[0]])
 totals.append((J,loss))
 print(site,n0,n1,'verified',len(J),time.time()-start,flush=True)
pd.DataFrame(rows,columns='site support n rounds0 rounds1 baseline weather weather_same_rounds change change_same_rounds'.split()).to_csv('XGB_control.csv',index=False)
pd.DataFrame(rates,columns='site support n over640_at_12h new_crossing'.split()).to_csv('coverage_counts.csv',index=False)
out=[];test_start=pd.Timestamp('2020-04-01')
for group in ['common','time_checked']:
 for duration in [7,14]:
  nblocks=(365+duration-1)//duration
  draws=np.random.default_rng(202012+duration).integers(0,nblocks,size=(2000,nblocks))
  mat=np.zeros((2000,nblocks));np.add.at(mat,(np.arange(2000)[:,None],draws),1)
  boot=[];means=[]
  for J,loss in totals:
   if group=='common':loss=loss[:,pd.Index(J).get_indexer(common)];J=common
   blocks=np.array(((T[J]-test_start)/pd.Timedelta(days=1)).astype(int)//duration)
   aggregate=np.zeros((nblocks,3));np.add.at(aggregate,blocks,loss.T)
   den=mat@np.bincount(blocks,minlength=nblocks)
   assert den.min()>0
   boot.append(mat@aggregate/den[:,None]);means.append(loss.mean(1))
  for drop in ['none']+sites:
   take=[j for j,x in enumerate(sites) if x!=drop];E=np.array(means)[take].mean(0);S=np.array(boot)[take].mean(0)
   for c,variant in enumerate(['separate','same_rounds'],1):
    lo,hi=np.quantile(S[:,c]-S[:,0],[.025,.975]);out.append([group,drop,duration,variant,E[0],E[c],E[c]-E[0],lo,hi])
stats=pd.DataFrame(out,columns='support drop block selection without with_w change lo hi'.split())
stats.to_csv('XGB_sensitivity.csv',index=False)
print(stats[stats['drop']=='none'].round(3).to_string(index=False))
