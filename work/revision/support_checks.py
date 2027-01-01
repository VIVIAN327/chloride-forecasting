"""Post hoc rolling support checks. Usage: python support_checks.py features.csv Predictions.zip destination
Predictions.zip is the local study archive produced by day3/export_pred.py.
Outputs are aggregated, with no hourly observations or predictions.
"""
from pathlib import Path
import numpy as np, pandas as pd
from zipfile import ZipFile
import json,hashlib,io,sys
f,p,dest=map(Path,sys.argv[1:4])
info=json.loads((Path(__file__).resolve().parents[1]/'day3/experiment.json').read_text(encoding='utf8'))
assert hashlib.sha256(f.read_bytes()).hexdigest()==info['source_sha256']
dest.mkdir(exist_ok=True,parents=True)
df=pd.read_csv(f,index_col=0,parse_dates=[0],float_precision='round_trip')
assert df.shape==(52790,24) and np.all(np.diff(df.index.values)==np.timedelta64(1,'h'))
sites=list(df.filter(regex='_Cl$').columns.str[:-3])
seeds=[42,43,45,46,47,48,49,50,51]
complete=np.zeros(len(df),bool)
complete[48:]=np.isfinite(df.to_numpy()[:-1]).all(axis=1).astype(int).cumsum()[47:]-np.r_[0,np.isfinite(df.to_numpy()[:-1]).all(axis=1).astype(int).cumsum()[:-48]]==48
res=[]; counts=[]; coverage=[]
with ZipFile(p) as z:
 for year in range(2017,2021):
  fold='y'+str(year)
  left,right=[df.index.get_loc(f'{y}-04-01 00:00:00') for y in (year,year+1)]
  shared=None
  for site in sites:
   a=np.load(io.BytesIO(z.read(f'{fold}/test/{site}.npz')),allow_pickle=False)
   start=a['starts']
   assert min(start)>=left and max(start)+11<right and np.all(np.diff(start)>0)
   common=a['common']
   co=start[common]
   if shared is None: shared=co
   else:assert np.array_equal(shared,co)
   targets=co[np.lib.stride_tricks.sliding_window_view(np.r_[False,np.diff(co)==1],11).all(axis=1).nonzero()[0]+10]
   # An hour appears at every lead iff the 12 preceding/including start labels are consecutive common origins.
   check=co
   for shift in range(1,12):check=np.intersect1d(check,co+shift)
   assert np.array_equal(check,targets)
   truth=a['actual'].astype(float)
   lc=df[site+'_Cl'].to_numpy()
   np.testing.assert_allclose(truth,lc[start[:,None]+np.arange(12)],rtol=1e-6)
   loc=np.isfinite(lc[start[:,None]+np.arange(-48,0)]).all(1)
   assert np.all(loc[complete[start]])
   masks={'station':np.ones(len(start),bool),'common':common,'station_only':~common,'complete24':common&complete[start],'partial24':common&~complete[start],'complete_local':common&loc}
   coverage.append([fold,site,len(start),len(co),len(targets),complete[co].sum(),(lc[left:right]>640).sum(),(truth[:,11]>640).sum(),(truth[common,11]>640).sum(),(lc[targets]>640).sum(),np.nanmax(lc[left:right])])
   for model,rs in [('CNN_GRU',seeds),('AR48',[0]),('Persistence',[0]),('iDiffTransformer',seeds)]:
    fc=np.stack([a[f'{model}_{s}'] for s in rs],axis=0).astype(float)
    assert np.isfinite(fc).all()
    ae=np.abs(fc-truth[None,:,:]).mean(0)
    se=np.square(fc-truth[None,:,:]).mean(0)
    for h in range(12):
     m=np.searchsorted(start,targets-h)
     assert np.array_equal(start[m]+h,targets)
     np.testing.assert_allclose(truth[m,h],lc[targets],rtol=1e-6)
     for group,ix in {**masks,'same_target':m}.items():
      y=truth[ix,h]
      if len(y)==0:continue
      var=y.var()
      MAE=ae[ix,h].mean()
      res.append([fold,site,model,group,h+1,len(y),int((y>640).sum()),MAE,1-se[ix,h].mean()/var if var>0 else np.nan,MAE/np.sqrt(var) if var>0 else np.nan])
    obs=truth[:,-1]>640
    pred=fc[:,:,-1]>640
    for group,msk in [('above',lc[start-1]>640),('at_or_below',lc[start-1]<=640)]:
     counts.append([fold,site,model,group,msk.sum(),obs[msk].sum(),(pred[:,msk]&obs[msk]).sum(1).mean(),(pred[:,msk]&~obs[msk]).sum(1).mean()])
   a.close()
  print(fold,len(co),len(targets),complete[co].sum(),flush=True)
r=pd.DataFrame(res,columns=['fold','station','model','support','lead_h','n','obs640','MAE_mg_L','NSE','nMAE'])
c=pd.DataFrame(coverage,columns=['fold','station','eligible','common','same_target','complete24','record640','eligible640_h12','common640_h12','same_target640','max_mg_L'])
q=pd.DataFrame(counts,columns=['fold','station','model','initial','n','obs640','TP_mean','FP_mean'])
assert c.common.sum()==len(sites)*sum(info['design'][f'y{i}']['test_common'] for i in range(2017,2021)) and (c.common<=c.eligible).all()
for frame,name in [(r,'Support_scores'),(q,'Initial_state'),(c,'Support_counts')]:
 frame.to_csv(dest/(name+'.csv'),index=False,lineterminator='\n',float_format='%.12g')
print(c.sum(numeric_only=True))
print(q.groupby(['model','initial'])[['n','obs640','TP_mean','FP_mean']].sum())
print(r[r.lead_h==12].groupby(['model','support']).MAE_mg_L.agg(['mean','count']).unstack(0).round(3))
l=r.query('model=="CNN_GRU" and station in ["MGCC","Silver"]').groupby(['station','support','lead_h']).NSE.mean().unstack()
print(l[[1,5,12]].assign(early=(l[1]-l[5])/4,late=(l[5]-l[12])/7).round(5))
