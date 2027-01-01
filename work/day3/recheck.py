"""Run after extraction, or supply Predictions.zip as first argument. Python 3, NumPy, pandas."""
from pathlib import Path
import numpy as np,pandas as pd,json,zipfile,io,sys
folder=Path(__file__).resolve().parent
archive=zipfile.ZipFile(sys.argv[1]) if len(sys.argv)>1 else None
def raw(file):return io.BytesIO(archive.read(file)) if archive else (folder/file)
config=json.loads(raw('Experiment.json').getvalue()) if archive else json.loads(raw('Experiment.json').read_text(encoding='utf8'))
keys=['cohort','model','seed','h']
total=0;matrices=0
for f in config['design']:
 ref=pd.read_csv(raw(f'{f}_macro_per_seed.csv'))
 for part in ['validation','test']:
  rows=[];common=None
  for station in config['stations']:
   with np.load(raw(f'{f}/{part}/{station}.npz'),allow_pickle=False) as data:
    y=data['actual']
    mask=data['common']
    starts=data['starts'];times=data['issue_time']
    assert y.shape==(len(times),12) and np.isfinite(y).all() and (y>0).all()
    assert np.all(np.diff(starts)>0) and (times==np.datetime64('2015-03-31T10:00')+starts.astype('timedelta64[h]')).all()
    assert mask.sum()==config['design'][f][part+'_common']
    if common is None:common=starts[mask]
    assert np.array_equal(starts[mask],common)
    for m in config['models']+config['baselines']:
     for s in (config['seeds'] if m in config['models'] else [0]):
      p=data[m+'_'+str(s)];matrices+=1
      assert p.shape==y.shape and np.isfinite(p).all()
      for co,ix in [('common',mask),('station',slice(None))]:
       v=y[ix];diff=p[ix]-v
       mae=np.abs(diff).mean(0);nse=1-(diff**2).sum(0)/((v-v.mean(0))**2).sum(0)
       for i in range(12):rows.append((co,m,s,i+1,mae[i],nse[i]))
  scored=pd.DataFrame(rows,columns=keys+['MAE','NSE']).groupby(keys).mean().sort_index()
  check=ref[(ref.part==part)&(ref.h>0)].set_index(keys).sort_index()
  assert scored.index.equals(check.index)
  np.testing.assert_allclose(scored.values,check[['MAE','NSE']].values,rtol=1e-8,atol=1e-8)
  total+=len(scored)
  print('PASS',f,part,len(common),'common starts')
assert matrices==3120 and total==9360
print('PASS',matrices,'station prediction matrices,',total,'paired MAE/NSE rows')
