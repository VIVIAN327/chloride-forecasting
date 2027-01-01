"""Offline independent checks of the exported files and downloaded arrays.
Run after assemble.py. Reconstruct in two different ways per hour.
"""
from assemble import *
def test():
    def rd(name):return pd.read_csv(RESULT/(name+'.csv'))
    full=rd('ERA5Land_8stations_hourly_UTC')
    signed=rd('grid_hourly_signed')
    check=rd('station_summary').set_index('station')
    bymonth=rd('station_monthly')
    assert len(full)==52790 and full.shape[1]==17
    assert len(bymonth)==74*8
    clocks=pd.DatetimeIndex(pd.to_datetime(full.time_end_utc,utc=True))
    assert clocks.is_unique and np.array_equal((clocks[1:]-clocks[:-1]).total_seconds(),np.repeat(3600,len(clocks)-1))
    assert clocks[0]==pd.Timestamp('2015-03-31 10:00Z') and clocks[-1]==pd.Timestamp('2021-04-07 23:00Z')
    assert np.array_equal(clocks,UTC)
    assert full.notna().all().all() and (full.iloc[:,1:]>=0).all().all()
    assert (full.time_end_utc==signed.time_end_utc).all()
    # Routes to each archived file are immutable, time and spatial axes are checked in read().
    files=pd.read_csv(ROOT/'precip_sources.csv').set_index('block')
    assert files.index.is_unique and len(files)==435
    parts=[]
    for u,f,t,n in blocks():
        b=f.read_bytes();assert files.loc[f.name,'sha256']==hashlib.sha256(b).hexdigest()
        assert files.loc[f.name,'url']==u and files.loc[f.name,'hours']==n
        time0,z=read(b,n,t)
        parts.append(pd.DataFrame({site:series(z,c)*1000 for site,c in sites.items()},index=pd.to_datetime(time0,unit='s',utc=True)))
    cum=pd.concat(parts)
    # Use valid-time labels instead of reshape to de-accumulate independently.
    k=(cum.index.hour==1)
    delta=cum.diff()
    delta.loc[k]=cum.loc[k]
    chart_day=(cum.index-pd.Timedelta(hours=1)).floor('D')
    check_end=cum.loc[cum.index.hour==0].values
    assert np.max(np.abs(delta.groupby(chart_day).sum().values-check_end)) <1e-8
    assert (delta.groupby(chart_day).size()==24).all()
    delta=delta.reindex(UTC)
    all_snow=[]
    for f in sorted((ROOT/'months').glob('smlt_*.npz')):
        with np.load(f) as pack:
            z=pack['smlt_m'].astype('float64')*1000
            decoded={}
            for r in STATIONS.itertuples():
                dlat,dlon=round(r.latitude,1),round(r.longitude,1)
                out=z[:,pack['lat']==dlat,:][:,:,pack['lon']==dlon]
                assert out.shape[1:]==(1,1)
                decoded[r.station]=out[:,0,0]
            all_snow.append(pd.DataFrame(decoded,index=pd.to_datetime(pack['time'],utc=True)))
    sw=pd.concat(all_snow).reindex(UTC)
    for site,c in sites.items():
        a=full[site+'_snowmelt_mmwe'].values
        p=full[site+'_precip_mm'].values
        q=signed[label(c)+'_precip_signed_mm'].values
        assert np.allclose(delta[site],q,rtol=1e-9,atol=1e-11)
        assert np.array_equal(p,q.clip(min=0))
        assert np.allclose(sw[site],a,rtol=1e-9,atol=1e-11)
        assert np.isclose(check.loc[site,'precip_sum_mm'],p.sum(),rtol=1e-9)
        assert np.isclose(check.loc[site,'snowmelt_sum_mmwe'],a.sum(),rtol=1e-9)
        assert (a>.02).sum()==check.loc[site,'snowmelt_gt0p02_h']
        assert (a>0).sum()==check.loc[site,'snowmelt_gt0_h']
        assert (a>.1).sum()==check.loc[site,'snowmelt_gt0p1_h']
        assert int(bymonth.loc[bymonth.station==site,'snowmelt_gt0p02_h'].sum())==(a>.02).sum()
    assert full.filter(like='_precip_mm').T.drop_duplicates().shape[0]==5
    assert full.filter(like='_snowmelt_mmwe').T.drop_duplicates().shape[0]==5
    print('Validated',len(files),'precipitation blocks and',len(all_snow),'snowmelt months.')
    print('Independent hourly precipitation / 24 h balance checks passed for',len(check_end),'UTC cycles.')
    print('Verified 8 sites, 5 distinct grid cells,',len(full),'UTC hours.')
if __name__=='__main__':test()
