"""Portable Python test of the validation/test archive, requiring NumPy and pandas."""
from pathlib import Path
import io,zipfile,sys,json,numpy as np,pandas as pd
z=zipfile.ZipFile(sys.argv[1]) if len(sys.argv)>1 else None
def stream(p):
 return io.BytesIO(z.read(p)) if z else open(Path(__file__).resolve().parent/p,'rb')
meta=json.load(stream('Protocol.json'))
summary=pd.read_csv(stream('Ablation_scores.csv'))
models=['full']+meta['variants']
cases=0;records=[]
for f in meta['years']:
 for part in ['validation','test']:
  common=None
  for st in meta['sites']:
   with np.load(stream(f'{f}/{part}/{st}.npz'),allow_pickle=False) as d:
    y=d['actual'];starts=d['starts'];q=d['common']
    assert y.shape==(len(starts),12) and np.issubdtype(q.dtype,np.bool_) and np.isfinite(y).all() and (y>0).all()
    if common is None:common=starts[q]
    np.testing.assert_array_equal(common,starts[q])
    assert np.all(np.diff(starts)>0)
    assert (d['issue_time']==np.datetime64('2015-03-31T10:00')+starts.astype('timedelta64[h]')).all()
    for s in meta['seeds']:
     for m in models:
      p=d[m+'_'+str(s)]
      assert p.shape==y.shape and np.isfinite(p).all()
      cases+=1
      if part=='test':
       for co,sel in [('common',q),('station',slice(None))]:
        yy=y[sel];diff=p[sel]-yy
        mae=np.abs(diff).mean(0);nse=1-(diff**2).sum(0)/((yy-yy.mean(0))**2).sum(0)
        for h in range(12):records.append([f,st,s,m,co,h+1,mae[h],nse[h]])
  print('checked',f,part,len(common))
assert cases==4032
raw=pd.DataFrame(records,columns=['fold','station','seed','variant','cohort','h','MAE','NSE'])
key=['fold','cohort','variant','h']
t=raw.groupby(key)[['MAE','NSE']].mean().sort_index()
ref=summary.query("subset=='all' and fold!='rolling' and h>0").set_index(key).sort_index()
assert t.index.equals(ref.index) and len(t)==672
np.testing.assert_allclose(t.values,ref[['MAE','NSE']].values,rtol=1e-8,atol=1e-8)
print('PASS',cases,'prediction matrices,',len(raw),'test rows,',len(t),'matched network MAE and NSE pairs')
