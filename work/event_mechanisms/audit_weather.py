"""Independent replay of ERA5-Land point forcing and one local ECCC daily comparison."""
import os, sys
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
import hashlib, json, struct, re
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent
W=D.parent
R=W/'reextract'
A=R/'data'
def met_table():
    raw=pd.read_csv(A/'grid_hourly_signed.csv',parse_dates=['time_end_utc'],index_col=0,float_precision='round_trip')
    assert str(raw.index.tz)=='UTC'
    assert raw.index.is_unique and (np.diff(raw.index.asi8)==np.diff(raw.index.asi8)[0]).all()
    assert raw.index[1]-raw.index[0]==pd.Timedelta(hours=1)
    return raw

def read_tp(src):
    data=(R/'ncar_tp'/src.block).read_bytes()
    assert hashlib.sha256(data).hexdigest()==src.sha256
    head,payload=data.split(b'\nData:\n',1)
    assert b'Float32 tp' in head
    def take(n,t):
        nonlocal payload
        assert struct.unpack_from('>II',payload)==(n,n)
        y=np.frombuffer(payload,t,count=n,offset=8)
        payload=payload[8+y.nbytes:]
        return y.astype(float)
    total=take(56*src.hours,'>f4').reshape(-1,7,8)
    uts=pd.to_datetime(take(src.hours,'>f8'),unit='s',utc=True)
    lat,lon=take(7,'>f8'),take(8,'>f8')-360
    assert len(payload)==0 and uts.hour[0]==1 and uts.hour[-1]==0
    assert np.isfinite(total).all() and (uts[1:]-uts[:-1]==pd.Timedelta(hours=1)).all()
    np.testing.assert_allclose(lat,np.arange(439,432,-1)/10,atol=1e-5)
    np.testing.assert_allclose(lon,np.arange(-801,-793)/10,atol=1e-5)
    hourly=total.copy()
    taking=uts.hour!=1
    hourly[taking]-=total[np.flatnonzero(taking)-1]
    np.testing.assert_allclose(hourly.reshape(-1,24,7,8).sum(1),total[23::24],rtol=0,atol=1e-12)
    return uts,hourly*1000

def audit():
    text=(R/'tp_228.das').read_text()
    assert 'long_name "Total precipitation"' in text and 'GRIB_stepType "accum"' in text and 'GRIB_units "m"' in text
    raw=met_table()
    weather=pd.read_csv(A/'ERA5Land_8stations_hourly_UTC.csv',index_col=0,parse_dates=True)
    assert weather.index.equals(raw.index)
    station=pd.read_csv(A/'station_grid.csv').set_index('station')
    sites=pd.read_csv(R/'confirmed_coordinates.csv').set_index('station')
    assert len(station)==8 and station.index.is_unique
    pidx=[]
    ppx=[]
    for row in pd.read_csv(R/'precip_sources.csv').itertuples():
        clock,mats=read_tp(row);pidx.append(clock);ppx.append(mats)
    pt=pidx[0].append(pidx[1:])
    assert pt.is_unique and np.all(pt.get_indexer(raw.index)>=0)
    p=np.concatenate(ppx)[pt.get_indexer(raw.index)]
    sidx=[];ss=[]
    for row in pd.read_csv(R/'snow_sources.csv').itertuples():
        path=R/'months'/('smlt_'+row.month_utc+'.npz')
        meta=json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
        assert meta['attrs']['units']=='m' and meta['attrs']['profile']=='standard'
        assert meta['attrs']['cf_cell_methods']=='time: sum (interval: 1 hour)'
        assert 'hourly increment' in meta['attrs']['long_name'] and meta['bound']['eb']==.00002
        with np.load(path) as f:
            sm=f['smlt_m']
            assert hashlib.sha256(sm.tobytes()).hexdigest()==row.subset_float32_sha256
            assert np.all(sm>=0) and sm.shape==(row.hours,7,8)
            np.testing.assert_allclose(f['lat'],np.arange(439,432,-1)/10)
            np.testing.assert_allclose(f['lon'],np.arange(-801,-793)/10)
            ss.append(sm.astype(float)*1000)
            sidx.append(pd.to_datetime(f['time'],utc=True))
    st=sidx[0].append(sidx[1:])
    assert st.is_unique and np.all(st.get_indexer(raw.index)>=0)
    sm=np.concatenate(ss)[st.get_indexer(raw.index)]
    records=[]
    for s,r in station.iterrows():
        y,x=sites.loc[s,['latitude','longitude']]
        i,j=439-round(y*10),round(x*10)+801
        assert abs(y-r.grid_lat)<.05 and abs(x-r.grid_lon)<.05
        assert r.grid_id==f'{(439-i)/10:.1f}N_{(801-j)/10:.1f}W'
        v=p[:,i,j];w=sm[:,i,j]
        dv=abs(raw[r.grid_id+'_precip_signed_mm'].to_numpy()-v)
        dw=abs(raw[r.grid_id+'_snowmelt_mmwe'].to_numpy()-w)
        assert max(dv.max(),dw.max())<1e-8
        np.testing.assert_allclose(weather[s+'_precip_mm'],np.maximum(v,0),rtol=0,atol=1e-8)
        np.testing.assert_allclose(weather[s+'_snowmelt_mmwe'],w,rtol=0,atol=1e-8)
        records.append(dict(station=s,cell=r.grid_id,water_lat=y,water_lon=x,lake_fraction=getattr(r,"lake_fraction",np.nan),
            n_utc=len(v),n_negative_tp=(v<0).sum(),min_tp_mm=v.min(),
            max_discrepancy_tp_mm=dv.max(),max_discrepancy_snow_mm=dw.max()))
    pd.DataFrame(records).to_csv(D/'weather_qc.csv',index=False)
    print('weather verified',len(pt),len(st),len(raw),len(records))
    # In-situ comparison for daily total precipitation. Do not use it to validate hourly melt.
    js=json.loads((W/'metcheck/gt_6152695.json').read_bytes())
    obs=pd.DataFrame([v['properties'] for v in js['features']])
    assert obs.CLIMATE_IDENTIFIER.astype(str).eq('6152695').all()
    assert obs.TOTAL_PRECIPITATION_FLAG.isna().all()
    obs.index=pd.to_datetime(obs.LOCAL_DATE)
    g=obs.TOTAL_PRECIPITATION.sort_index()
    assert g.index.is_unique and g.dropna().min()>=0
    lon,lat=js['features'][0]['geometry']['coordinates']
    assert round(lat,1)==station.loc['Silver','grid_lat'] and round(lon,1)==station.loc['Silver','grid_lon']
    wy=weather.Silver_precip_mm
    out=[]
    daily=pd.DataFrame({'ECCC_total_mm':g})
    for offset in [5,12]:
        stops=g.index.tz_localize('UTC')+pd.Timedelta(hours=24+offset)
        positions=wy.index.get_indexer(stops)
        assert positions.min()>23
        cell=wy.to_numpy()[positions[:,None]-np.arange(24)].sum(axis=1)
        daily[f'cell_mm_day_ending_next_{offset:02d}Z']=cell
        for name,m in [('full',g.notna()),('rolling',g.notna()&(g.index>=pd.Timestamp('2017-04-01')))]:
            z=g[m].to_numpy();y=cell[m]
            out.append(dict(period=name,end_hour_UTC_next_day=offset,n_used=len(z),
                n_total=len(g) if name=='full' else len(g.loc['2017-04-01':]),
                valid_weekend=int((g[m].index.weekday>=5).sum()),r=np.corrcoef(z,y)[1,0],
                obs_mean_mm=z.mean(),grid_mean_mm=y.mean(),MAE_mm=np.mean(abs(z-y)),
                bias_mm=np.mean(y-z),RMSE_mm=np.sqrt(np.mean((y-z)**2))))
    pd.DataFrame(out).to_csv(D/'gauge_summary.csv',index=False)
    daily.to_csv(D/'gauge_daily.csv',index_label='ECCC_LOCAL_DATE')
    print(pd.DataFrame(out).round(4).to_string(index=False))
if __name__=='__main__':audit()
