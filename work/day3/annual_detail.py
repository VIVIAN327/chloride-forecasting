"""Add equal-year summaries at each station and a descriptive validation-selected comparison."""
from blocks import *
YR='rolling_equal_year'
def entire():
 for f,s in jobs():
  r=run(f,s);lock(r,s)
  for m,st in joblist():verify_receipt(r,'test',m,st,s)
 raw=pd.concat([pd.read_csv(SC/f'{f}_macro_per_seed.csv') for f in FOLDS],ignore_index=True)
 sm=aggregate(raw)
 v=sm.query("part=='validation' and cohort=='common' and h==0 and model in @MODELS").sort_values(['fold','MAE']).copy()
 v['validation_rank']=v.groupby('fold').cumcount()+1
 select=v.query('validation_rank==1').set_index('fold').model.to_dict()
 for h in (0,12):
  a=sm.query("part=='test' and cohort=='common' and h==@h")[['model','fold','MAE']].rename(columns={'MAE':f'test_MAE_h{h}'})
  v=v.merge(a,on=['model','fold'],validate='one_to_one')
 save(v[['fold','model','validation_rank','MAE','test_MAE_h0','test_MAE_h12']].rename(columns={'MAE':'validation_MAE_h0'}),O/'Selection.csv')
 chosen=raw[raw.model==raw.fold.map(select)].copy();chosen['model']='Validation_choice'
 x=pd.concat([raw,chosen],ignore_index=True)
 rep=x.query("part=='test' and fold!='fixed'").groupby(['part','cohort','model','seed','h'],as_index=False)[STATS].mean()
 rep['fold']=YR
 save(aggregate(pd.concat([x,rep],ignore_index=True)),O/'Performance.csv')
 save(rep,SC/'rolling_macro_per_seed.csv')
 z=pd.concat([pd.read_csv(SC/f'{f}_station_summary.csv') for f in FOLDS[1:]]).query("part=='test'")
 seas=z.groupby(['subset','cohort','model','h'],as_index=False)[['MAE','RMSE','NSE','PBIAS','nMAE']].mean()
 save(seas,O/'Seasonal.csv')
 print('selection',select,flush=True)
 metrics=[];declines=[];pairs=[];network={}
 for i,st in enumerate(SITES):
  target={}
  for f in FOLDS[1:]:
   u,y,p=get_site(f,i,SEEDS)
   for co,keep in [('station',np.ones(len(u),bool)),('common',COMMON[u])]:
    cur={k:v[keep] for k,v in p.items()}
    for bh in (168,336):
     a=compute(f,i,co,cur,y[keep],u[keep],bh)
     a=np.concatenate((a,a[[L.index(select[f])]]),axis=0)
     target[co,bh]=target.get((co,bh),0)+a/4
     network[co,bh]=network.get((co,bh),0)+a/32
   del y,p,cur
  L.append('Validation_choice')
  for (co,bh),a in target.items():collect(a,YR,st,co,bh,metrics,declines,pairs)
  L.pop()
  print('annual CI',st,flush=True)
 L.append('Validation_choice')
 for (co,bh),a in network.items():
  ref=np.mean([np.load(CI/f'{f}_{co}_{bh}.npy') for f in FOLDS[1:]],0)
  np.testing.assert_allclose(ref,a[:-1],rtol=1e-8,atol=1e-8)
  collect(a,YR,'network',co,bh,metrics,declines,pairs)
 L.pop()
 for name,v in [('metrics',pd.concat(metrics)),('decline',pd.DataFrame(declines)),('paired',pd.concat(pairs))]:
  save(v,CI/f'rolling_{name}.csv')
  save(v.query("station=='network'"),O/f'Rolling_{name}.csv')
 mm=pd.concat(metrics).query("station=='network' and block_h==168")
 zz=mm.merge(aggregate(rep),on=['fold','cohort','model','h'],validate='one_to_one',suffixes=('_a','_b'))
 assert len(zz)==2*8*12
 for j in ['MAE','NSE']:np.testing.assert_allclose(zz[j+'_a'],zz[j+'_b'],atol=1e-8,rtol=1e-8)
 print('validated equal-year summaries')
if __name__=='__main__':entire()
