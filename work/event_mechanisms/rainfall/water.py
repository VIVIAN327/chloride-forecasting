"""Reconstruct the water-equivalent phases of the ERA5-Land hourly forcing."""
import os,sys
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','RAYON_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
import hashlib,json,numpy as np,pandas as pd
D=Path(__file__).resolve().parent
W=D.parent.parent
R=W/'reextract'/'data'
STATIONS=pd.read_csv(R/'station_grid.csv',index_col='station')
ALT=f"{STATIONS.loc['MGCC','grid_lat']+.1:.1f}N_{-STATIONS.loc['MGCC','grid_lon']:.1f}W"
CELLS=list(dict.fromkeys([*STATIONS.grid_id,ALT]))
T0=pd.Timestamp('2017-04-01 00:00')
TEND=pd.Timestamp('2021-04-01 00:00')
LABELS=['low','liquid_only','melt_only','mixed']
def raw_grid():
    tp=pd.read_csv(R/'grid_hourly_signed.csv',index_col=0,parse_dates=True,float_precision='round_trip')
    assert str(tp.index.tz)=='UTC' and tp.index.is_unique
    series=[];manifest=[]
    for name in sorted((D/'months').glob('sf_*.npz')):
        meta=json.loads(name.with_suffix('.json').read_bytes())
        with np.load(name) as z:
            assert meta['decoded_sha256']==hashlib.sha256(z['sf_m'].tobytes()).hexdigest()
            assert meta['attrs']['units']=='m' and meta['attrs']['var']=='sf'
            assert 'hourly increment' in meta['attrs']['long_name'] and meta['attrs']['profile']=='standard'
            assert meta['attrs']['source_provider']=='ecmwf-arco' and abs(meta['bound']['eb']-.0001)<1e-10
            hr=pd.to_datetime(z['time'],utc=True)
            sf=z['sf_m'].astype(float)*1000
            records={}
            for cell in CELLS:
                a,b=cell.split('N_')
                i=int(np.flatnonzero(z['lat']==float(a)).item());j=int(np.flatnonzero(z['lon']==-float(b[:-1])).item())
                records[cell]=sf[:,i,j]
            series.append(pd.DataFrame(records,index=hr))
            manifest.append({k:meta[k] for k in ['month','url','total_source_bytes','downloaded_bytes','file_sha256_catalog','decoded_sha256']})
    pd.DataFrame(manifest).to_csv(D/'sources.csv',index=False)
    snow=pd.concat(series,axis=0)
    assert snow.index.is_unique
    snow=snow.reindex(tp.index)
    assert not snow.isna().any().any() and np.isfinite(snow.to_numpy()).all() and snow.min().min()>=0
    records=[]
    wide=pd.DataFrame(index=tp.index)
    est=tp.index.tz_convert('Etc/GMT+5').tz_localize(None)-pd.Timedelta(hours=1)
    wide['hour_start_est']=est
    for key in CELLS:
        p=tp[key+'_precip_signed_mm'].clip(lower=0)
        s=snow[key]
        raw=p-s
        liquid=raw.clip(lower=0)
        sm=tp[key+'_snowmelt_mmwe']
        assert np.isfinite(p).all() and np.isfinite(sm).all()
        for tag,keep in [('full',np.ones(len(p),bool)),('rolling',(est>=T0)&(est<TEND))]:
            delta=raw[keep]
            records.append(dict(scope=tag,cell=key,n=len(delta),missing=delta.isna().sum(),
                 negative=int((delta<0).sum()),below_minus001=int((delta<-.01).sum()),
                 below_minus010=int((delta<-.1).sum()),below_minus011=int((delta<-.11).sum()),
                 min_residual_mm=delta.min(),sum_negative_mm=-delta[delta<0].sum(),
                 total_mm=p[keep].sum(),snow_est_mm=s[keep].sum(),liquid_mm=liquid[keep].sum(),
                 clipped_pct_of_tp=-100*delta[delta<0].sum()/p[keep].sum(),max_sf_mm=s[keep].max(),
                 sf_when_tp_lt001=int(((s[keep]>.10)&(p[keep]<.01)).sum())))
        for v,series1 in [('tp',p),('sf',s),('residual',raw),('liquid',liquid),('melt',sm)]:
            wide[key+'_'+v]=series1
        np.testing.assert_allclose(liquid+np.minimum(s,p),p,atol=1e-12)
    wide.to_csv(D/'water_hourly_UTC.csv.gz',index_label='time_end_utc',float_format='%.11g',compression={'method':'gzip','compresslevel':1})
    pd.DataFrame(records).to_csv(D/'residual_checks.csv',index=False)
    print(pd.DataFrame(records).query("scope=='rolling'").round(4).to_string(index=False))
    return wide

def gauge(w):
    block=json.loads((W/'metcheck'/'gt_6152695.json').read_bytes())
    x=pd.DataFrame([v['properties'] for v in block['features']])
    assert x.CLIMATE_IDENTIFIER.astype(str).eq('6152695').all() and x.TOTAL_RAIN_FLAG.isna().all()
    x.index=pd.to_datetime(x.LOCAL_DATE)
    x=x.sort_index()
    assert x.index.is_unique and len(x)==2192
    records=[]
    dl=pd.DataFrame({'gauge_rain_mm':x.TOTAL_RAIN,'gauge_total_mm':x.TOTAL_PRECIPITATION})
    for end in (5,12):
        dates=x.index.tz_localize('UTC')+pd.Timedelta(hours=24+end)
        idx=w.index.get_indexer(dates)
        assert idx.min()>=23
        q=w[STATIONS.loc['Silver','grid_id']+'_liquid'].to_numpy()[idx[:,None]-np.arange(24)].sum(1)
        dl[f'grid_liquid_end_{end:02d}Z']=q
        for label,t0 in [('full',x.index.min()),('rolling',T0)]:
            keep=(x.index>=t0)&(x.index<TEND)&x.TOTAL_RAIN.notna()
            p=q[keep];r=x.TOTAL_RAIN[keep].to_numpy()
            assert np.all(r>=0)
            records.append(dict(scope=label,end_hour_utc_next_day=end,n=len(r),valid_weekend=int(sum(x[keep].index.weekday>=5)),
               r=np.corrcoef(p,r)[0,1],MAE=np.abs(p-r).mean(),RMSE=np.sqrt(((p-r)**2).mean()),
               bias=(p-r).mean(),grid_mean=p.mean(),gauge_mean=r.mean(),n_gauge_rain_ge1=sum(r>=1),
               n_grid_liquid_ge1=sum(p>=1),n_joint_ge1=sum((p>=1)&(r>=1))))
    pd.DataFrame(records).to_csv(D/'gauge_rain_summary.csv',index=False)
    dl.to_csv(D/'gauge_rain_daily.csv',index_label='local_date')

def air(w):
    temp=pd.read_csv(W/'rebuild'/'features.csv',index_col=0,parse_dates=True).filter(like='_Ta').loc[T0:TEND-pd.Timedelta(hours=1)]
    x=w.copy().set_index('hour_start_est').reindex(temp.index)
    assert len(x)==35064 and np.isfinite(x.to_numpy()).all()
    rows=[]
    for station,key in STATIONS.grid_id.items():
        L=x[key+'_liquid'];S=x[key+'_sf'];M=x[key+'_melt']
        T=temp[station+'_Ta']
        for name,k in [('L_ge020',L>=.2),('L_ge020_S_lt010',(L>=.2)&(S<.1)),
                       ('S_ge020_L_lt010',(S>=.2)&(L<.1)),('M_ge010',M>=.1),
                       ('L_ge020_M_lt010',(L>=.2)&(M<.1)),('L_ge020_M_ge010',(L>=.2)&(M>=.1))]:
            v=T[k].dropna()
            rows.append(dict(station=station,cell=key,condition=name,n_hours=k.sum(),n_valid=len(v),
               n_missing=k.sum()-len(v),median_C=v.median(),mean_C=v.mean(),p10_C=v.quantile(.1),p90_C=v.quantile(.9),
               n_le0=int(sum(v<=0)),n_lt_minus2=int(sum(v< -2)),n_gt2=int(sum(v>2)),n_gt4=int(sum(v>4)),
               pct_le0=100*(v<=0).mean(),pct_gt2=100*(v>2).mean(),pct_gt4=100*(v>4).mean()))
    pd.DataFrame(rows).to_csv(D/'temperature_consistency.csv',index=False)
if __name__=='__main__':
    w=raw_grid()
    gauge(w)
    air(w)
