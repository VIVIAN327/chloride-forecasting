from spec import *
import pandas as pd,numpy as np
from evaluate import save
t=pd.read_csv(AB/'local_timing.csv') if (AB:=A/'abscore').exists() else None
g=t.groupby(['fold','station'])[['eligible_onsets','predicted_earliest_by_onset','predicted_first_at_onset','tp640','fp640','fn640','tn640','series_lag_h']].mean()
z=g.sum()
assert len(g)==32 and z.eligible_onsets>0
prev=pd.read_csv(O/'Timing_12h.csv')
timing=prev[['model','eligible_onsets','predicted_earliest_by_onset_fraction','predicted_first_at_onset_fraction','window_POD','window_FAR','mean_series_lag_h','tp640','fp640','fn640','tn640']].copy()
timing.loc[len(timing)]=['local_Cl_only',z.eligible_onsets,z.predicted_earliest_by_onset/z.eligible_onsets,z.predicted_first_at_onset/z.eligible_onsets,z.tp640/(z.tp640+z.fn640),z.fp640/(z.tp640+z.fp640),g.series_lag_h.mean(),z.tp640,z.fp640,z.fn640,z.tn640]
assert (timing.tp640+timing.fn640).round(7).nunique()==1
assert (timing.tp640+timing.fn640+timing.fp640+timing.tn640).round(7).nunique()==1
timing['window_CSI']=timing.tp640/(timing.tp640+timing.fp640+timing.fn640)
np.testing.assert_allclose(timing.window_POD,timing.tp640/(timing.tp640+timing.fn640))
np.testing.assert_allclose(timing.window_FAR,timing.fp640/(timing.tp640+timing.fp640),equal_nan=True)
save(timing,OUT/'Threshold_check.csv')
