"""Reproduce Appendix A from the 24-channel hourly input matrix. Requires NumPy and pandas."""
from pathlib import Path
import numpy as np, pandas as pd, sys
import json,hashlib
p=Path(sys.argv[1])
info=json.loads((Path(__file__).resolve().parents[1]/'day3/experiment.json').read_text(encoding='utf8'))
assert hashlib.sha256(p.read_bytes()).hexdigest()==info['source_sha256']
df=pd.read_csv(p,index_col=0,parse_dates=[0],float_precision='round_trip').filter(regex='_Cl$')
assert df.shape==(52790,8) and np.all(np.diff(df.index.values)==np.timedelta64(1,'h'))
c=df.to_numpy(float)
valid=np.zeros_like(c,bool)
valid[48:-11]=np.lib.stride_tricks.sliding_window_view(np.isfinite(c)&(c>0),13,axis=0)[47:].all(axis=2)
common=valid.all(axis=1)
res=[]
for year in range(2017,2021):
 n,v,e=[df.index.get_loc(str(y)+'-04-01 00:00:00') for y in [year-1,year,year+1]]
 for i,name in enumerate(df.columns):
  u=np.where(valid[:n-11,i])[0]
  t=np.where(valid[v:e-11,i])[0]+v
  y=c[:,i]
  assert u.max()+11<n and t.min()>=v and t.max()+11<e
  med=np.nanmedian(y[:n])
  def build(a,k):
   d=y[a[:,None]+np.arange(-48,0)]
   d=np.where(np.isfinite(d),d,med)
   x=np.lib.stride_tricks.sliding_window_view(d,k,axis=1)[:,-44:,:].mean(2)
   return np.column_stack([np.ones(len(x)),x])
  truth=y[t[:,None]+np.arange(12)]
  for k in [1,3,5]:
   coef=np.linalg.lstsq(build(u,k),y[u[:,None]+np.arange(12)],rcond=None)[0]
   pred=build(t,k)@coef
   for co,m in [('common',common[t]),('station',np.ones(len(t),bool))]:
    err=pred[m]-truth[m];sd=truth[m].std(axis=0)
    for h,(mae,nse,d) in enumerate(zip(np.abs(err).mean(0),1-(err**2).mean(0)/sd**2,sd),1):
     res.append([year,name[:-3],co,k,h,len(u),m.sum(),mae,nse,mae/d])
a=pd.DataFrame(res,columns=['year','station','origins','width','lead','ntrain','ntest','MAE','NSE','nMAE'])
assert len(a)==2304 and a.groupby(['year','station','origins']).ntest.nunique().eq(1).all()
assert a.query("origins=='common' and width==1 and lead==1").ntest.sum()==8*sum(info['design'][f'y{i}']['test_common'] for i in range(2017,2021))
a.to_csv('History_width.csv',index=False)
w=a[a.origins=='common'].groupby(['station','width','lead']).mean(numeric_only=True).reset_index()
for name in ['Silver','MGCC','network']:
 x=w if name=='network' else w[w.station==name]
 z=x.groupby(['width','lead']).mean(numeric_only=True).reset_index()
 m=z.pivot(index='width',columns='lead',values='NSE')
 print(name,pd.DataFrame({'N1':m[1],'N5':m[5],'N12':m[12],'early':(m[1]-m[5])/4,'late':(m[5]-m[12])/7,'MAE12':z[z.lead==12].set_index('width').MAE}).round(5))
