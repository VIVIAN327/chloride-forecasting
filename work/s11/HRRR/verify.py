"""Offline reproduction of the reported common-origin MAE and paired confidence intervals."""
import numpy as np,pandas as pd
from pathlib import Path
import sys
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
A=pd.read_csv(p/'block_MAE.csv'); R=pd.read_csv(p/'paired_results.csv')
assert set(A.model)=={'Ridge','Cal','Trees'}
count=int(A.groupby(['model','days']).n.sum().iloc[0]);assert count>0
for (model,b),group in A.groupby(['model','days']):
 g=group.sort_values('block');n=len(g);assert n==(365+b-1)//b and g.n.sum()==count
 ids=np.random.default_rng(202012+b).integers(0,n,size=(2000,n))
 denom=g.n.to_numpy()[ids].sum(axis=1)
 for age in (6,12):
  y=g[f'sum{age}'].to_numpy();x=g.baseline.to_numpy()
  v=(y-x)[ids].sum(axis=1)/denom
  low,high=np.quantile(v,[.025,.975])
  r=R[(R.model==model)&(R.group=='all')&(R.age==age)&(R.h==12)].iloc[0]
  assert np.allclose([x.sum()/count,y.sum()/count,low,high],[r.mae0,r.mae1,r[f'lo{b}'],r[f'hi{b}']],atol=1e-8,rtol=0)
C=pd.read_csv(p/'clock_summary.csv');assert (C.pass_with_15m==count).all() and (C.min_slack_minutes>0).all()
assert (pd.read_csv(p/'cycle_qa.csv').reason=='valid').sum()==len(np.load(p/'weather.npz')['cycles'])
F=pd.read_csv(p/'XGB_control.csv')
S=pd.read_csv(p/'XGB_sensitivity.csv')
for (support,method),g in S[S['drop']=='none'].groupby(['support','selection']):
 d=F[F.support==support]
 z='change' if method=='separate' else 'change_same_rounds'
 assert np.allclose(g.change,d[z].mean(),atol=1e-9)
print('PASS. Three model comparisons, two cycle-age rules, two block lengths and XGBoost checks.')
