"""Calculate the four Georgetown checks from hourly increments and the original ECCC reply."""
import json
import numpy as np
import pandas as pd
from pathlib import Path

def generate(folder):
    w=Path(__file__).resolve().parents[2]
    archive=json.loads((w/'metcheck/gt_6152695.json').read_bytes())
    raw=pd.DataFrame(row['properties'] for row in archive['features'])
    assert raw.CLIMATE_IDENTIFIER.astype(str).eq('6152695').all()
    raw.index=pd.to_datetime(raw.LOCAL_DATE)
    dates=pd.date_range('2017-04-01','2021-03-31')
    raw=raw.reindex(dates)
    cell=pd.read_csv(w/'reextract/data/station_grid.csv',index_col='station').loc['Silver','grid_id']
    hourly=pd.read_csv(w/'event_mechanisms/rainfall/water_hourly_UTC.csv.gz',
                       index_col='time_end_utc',parse_dates=['time_end_utc'],float_precision='round_trip')
    assert hourly.index.is_unique and hourly.index.is_monotonic_increasing
    assert (hourly.index[1:]-hourly.index[:-1]==pd.Timedelta('1h')).all()
    checks=[]
    for hr in (5,12):
        end=dates.tz_localize('UTC')+pd.Timedelta(hours=24+hr)
        idx=hourly.index.get_indexer(end)
        assert idx.min()>=23
        for field,src,grid in [('tp_mm','TOTAL_PRECIPITATION','tp'),('rain_mm','TOTAL_RAIN','liquid')]:
            assert raw[src+'_FLAG'].isna().all(), 'Original Georgetown comparison assumed blank flags'
            obs=raw[src].astype(float)
            used=obs.notna()
            obs=obs[used]
            arr=hourly[cell+'_'+grid].to_numpy()
            sim=arr[idx[:,None]-np.arange(24)].sum(axis=1)[used.to_numpy()]
            diff=sim-obs.to_numpy()
            checks.append(dict(grid_id=cell,field=field,end_utc_next_day=hr,n=len(obs),
                               weekend_n=(obs.index.dayofweek>=5).sum(),r=np.corrcoef(sim,obs)[0,1],
                               MAE_mm=np.mean(abs(diff)),RMSE_mm=np.sqrt(np.mean(diff**2)),bias_mm=diff.mean()))
    pd.DataFrame(checks).to_csv(folder/'Earlier_Georgetown.csv',index=False)
