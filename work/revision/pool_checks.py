"""Pool locally recomputed per-seed confusion counts. No table archive is required."""
from pathlib import Path
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[2]
dest=root/'outputs/Secondary'
dyn=root/'work/seed_dynamics/results'
def val(name):
 mapping={'Fixed_lead.csv':dyn/'hourly_runs.csv','Warning_windows.csv':dyn/'warning640_runs.csv',
          'Threshold_check.csv':root/'outputs/Day4_Interpretation/Threshold_check.csv',
          'Initial_state.csv':dest/'Initial_state.csv'}
 return pd.read_csv(mapping[Path(name).name])
def csv(x,fn):
 x.to_csv(dest/fn,index=False)
def fprtab():
 stats=[]
 for label,filename in [('hour_12','Fixed_lead'),('new_within_12','Warning_windows')]:
  u=val(f'{filename}.csv').query("fold!='fixed' and horizon_h==12")
  assert set(u.fold)=={f'y{a}' for a in range(2017,2021)}
  t=u.groupby(['model','fold','station'])[['tp640','fp640','fn640','tn640']].mean().groupby('model').sum()
  t.columns=['tp','fp','fn','tn']
  t['test']=label
  if label=='new_within_12':
   b=val('Threshold_check.csv').set_index('model')
   for c in t.columns[:4]:
    np.testing.assert_allclose(b.loc[t.index,c+'640'],t[c],rtol=1e-8)
   t.loc['local_Cl_only']=[*b.loc['local_Cl_only',['tp640','fp640','fn640','tn640']],label]
  stats.append(t)
 q=val('Initial_state.csv')
 for group in ['above','at_or_below']:
  mm=q[q.initial==group].groupby(['model']).sum(numeric_only=True)
  s=pd.DataFrame({'tp':mm.TP_mean,'fp':mm.FP_mean,'fn':mm.obs640-mm.TP_mean,'tn':mm.n-mm.obs640-mm.FP_mean,'test':'hour_12_from_'+group})
  stats.append(s)
 tt=pd.concat(stats).reset_index()
 tt['n']=(tt.tp+tt.fp+tt.fn+tt.tn).round().astype(int)
 tt['obs640']=(tt.tp+tt.fn).round().astype(int)
 tt['POD_pct']=100*tt.tp/(tt.tp+tt.fn)
 tt['FAR_pct']=100*tt.fp/(tt.tp+tt.fp)
 tt['FPR_pct']=100*tt.fp/(tt.fp+tt.tn)
 tt['CSI']=tt.tp/(tt.tp+tt.fp+tt.fn)
 assert len(tt)==23
 np.testing.assert_allclose(stats[2].drop(columns='test')+stats[3].drop(columns='test'),stats[0].loc[stats[2].index].drop(columns='test'),rtol=1e-8)
 csv(tt,'Pooled_counts.csv')
 return tt
fprtab()
