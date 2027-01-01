from evaluate import *
dyn=W/'seed_dynamics/results'
assert rd(dyn/'status.json')['complete']
base=dyn.parent
def data(k,h):
 t=pd.read_csv(dyn/(k+'_runs.csv'))
 if k=='peak_sensitivity':t=t[t.tolerance_h==h]
 t=t[(t.horizon_h==12)&(t.fold!='fixed')]
 assert len(t)==4*8*(4*9+3)
 return t
keys=['fold','station','model']
v=data('warning640',0)
assert v.groupby(['fold','station']).eligible_onsets.nunique().max()==1
sel=['eligible_onsets','predicted_earliest_by_onset','predicted_above_at_onset','predicted_first_at_onset','tp640','fp640','fn640','tn640']
g=v.groupby(keys)[sel].mean().groupby('model').sum()
for key in sel[1:4]:g[key+'_fraction']=g[key]/g.eligible_onsets
g['window_POD']=g.tp640/(g.tp640+g.fn640);g['window_FAR']=g.fp640/(g.tp640+g.fp640)
hour=data('hourly',0).groupby(keys)[['series_lag_h','tp640','fp640','fn640']].mean()
g['mean_series_lag_h']=hour.groupby('model').series_lag_h.mean()
u=hour.groupby('model').sum()
g['hourly_POD']=u.tp640/(u.tp640+u.fn640);g['hourly_FAR']=u.fp640/(u.tp640+u.fp640)
for h in (1,3,6,12):
 v=data('peak_sensitivity',h).groupby(keys)[['observed_peaks','predicted_peaks','matched_peaks']].mean().groupby('model').sum()
 g[f'recall_{h}']=v.matched_peaks/v.observed_peaks
 g[f'precision_{h}']=v.matched_peaks/v.predicted_peaks
save(g.reset_index(),O/'Timing_12h.csv')
print(g[['eligible_onsets','predicted_earliest_by_onset_fraction','predicted_first_at_onset_fraction','mean_series_lag_h','window_POD','window_FAR','recall_1','recall_6','recall_12']].round(3).to_string())
items=[]
for f,s in jobs():
 r=run(f,s)
 for phase in ['fit','test']:
  for m,st in joblist(phase=='fit'):
   meta=rd(rc(r,phase,m,st))
   items.append(dict(fold=f,seed=s,stage=phase,model=m,station=st if m!='Pretrain' else 'ALL',reused_in_original=(f,s)==("fixed",42),
    **{k:meta.get(k) for k in ['seconds','selected_epoch','parameters','n','mae','prediction_hash']},weight_files=len(meta['weights'])))
runs=pd.DataFrame(items)
assert len(runs)==45*65
save(runs,D/'run_receipts.csv')
x=runs.loc[~runs['reused_in_original']].groupby(['model','stage']).agg(n=('model','size'),sec_median=('seconds','median'),sec_p25=('seconds',lambda t:t.quantile(.25)),sec_p75=('seconds',lambda t:t.quantile(.75)),sum_hours=('seconds',lambda t:t.sum()/3600),params_min=('parameters','min'),params_max=('parameters','max'),median_epoch=('selected_epoch','median'))
save(x.reset_index(),O/'Runtime.csv')
print(x.round(2).to_string())
c=pd.concat([pd.read_csv(SC/f'{f}_station_summary.csv') for f in FOLDS[1:]]).query("part=='test'")
res=c.groupby(['station','cohort','model','subset','h'],as_index=False)[['n','obs_mean','obs_sd']+STATS].mean()
save(res,O/'Station_rolling.csv')
dup=pd.concat([pd.read_csv(SC/f'{f}_duplicates.csv') for f in FOLDS])


save(dup,D/'duplicates.csv')
print('Verified 45 fits x 32 station-models, 45 pretrains and 1440 tests')
print('number of negative predictions in test across all rolling runs')
print(pd.concat([pd.read_csv(SC/f'{f}_{s}_integrity.csv') for f in FOLDS[1:] for s in [0]+SEEDS]).query("part=='test'").groupby('model').n_negative.sum())
