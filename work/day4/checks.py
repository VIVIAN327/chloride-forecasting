from spec import *
from evaluate import DATA,VALID,COMMON,window,G,H,origins,C,score

import numpy as np,pandas as pd,time
def check(f,s,v):
 r=foldpath(f,s,v);meta=rd(A/'protocol.json')
 assert sha(r/'plan.json')==meta['hashes'][f'{f}/{s}/{v}']
 guard(rd(r/'plan.json'));lockdata=rd(r/'checkpoints_locked.json')
 assert len(lockdata['receipts'])==8 and sha(r/'plan.json')==lockdata['plan_hash']
 assert not lockdata['smoke']
 assert max(rc(r,'fit',NET,st).stat().st_mtime_ns for st in SITES)<= (r/'checkpoints_locked.json').stat().st_mtime_ns
 assert min(rc(r,'test',NET,st).stat().st_mtime_ns for st in SITES)>= (r/'checkpoints_locked.json').stat().st_mtime_ns
 res=[]
 for i,st in enumerate(SITES):
  assert lockdata['receipts'][key(NET,st)]==sha(rc(r,'fit',NET,st))
  for part,phase in [('validation','fit'),('test','test')]:
   a=verify_receipt(r,phase,NET,st,s);b=rd(rc(run(f,s),phase,NET,st))
   assert a['prefix_hash']==b['prefix_hash']==E['design'][f]['prefix_hash']
   assert a['parameters']==b['parameters']==113478 and a['ablation']==v and a['seed']==s
   assert a['n']==b['n'] and a['prediction_hash']!=b['prediction_hash']
   assert sha(run(f,s)/b['predictions'])==b['prediction_hash']
   aa,bb=window(f,part)
   row=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(np.isfinite(C[aa-1:bb,i])&(C[aa-1:bb,i]>0),13).all(1))+aa
   assert np.array_equal(row,origins(f,part,i))
   with np.load(r/a['predictions']) as za,np.load(run(f,s)/b['predictions']) as zb:
    for col in ['actual','starts','issue_time','target_times','target_start','last_chloride']:assert np.array_equal(za[col],zb[col])
    assert np.array_equal(za['starts'],row) and np.array_equal(za['issue_time'],G[row])
    assert np.array_equal(za['target_start'],G[row[:,None]+H])
    assert np.array_equal(za['target_times'],G[row[:,None]+H]+np.timedelta64(1,'h'))
    y=C[row[:,None]+H,i];np.testing.assert_allclose(y,za['actual'],atol=1e-9,rtol=1.e-12)
    assert np.isfinite(za['prediction']).all() and za['prediction'].shape==y.shape
    da=np.mean(abs(za['prediction']-y));db=np.mean(abs(zb['prediction']-y))
    assert max(abs(da-a['mae']),abs(db-b['mae']))<1e-7
    assert int(COMMON[row].sum())==E['design'][f][part+'_common']
    res.append(dict(fold=f,seed=s,variant=v,station=st,phase=phase,n=len(row),common=int(COMMON[row].sum()),mae=da,full_mae=db,
        prediction_sha256=a['prediction_hash'],seconds=a['seconds'],parameters=a['parameters'],epoch=a.get('selected_epoch',None)))
 dst=A/'checked'/f'{f}_{s}_{v}.json'
 put(dst,res)
 print(dt.datetime.now(),f,s,v,'verified',flush=True)
def main():
 done=[]
 for f,s,v in combos():
  check(f,s,v)
  done+=rd(A/'checked'/f'{f}_{s}_{v}.json')
 assert len(done)==3456
 a=pd.DataFrame(done)
 print('minimum distinct model outputs',a.groupby(['fold','variant','station','phase']).prediction_sha256.nunique().min())
 a.to_csv(A/'checks.csv',index=False)
 print('All 1728 independently checked')
if __name__=='__main__':main()
