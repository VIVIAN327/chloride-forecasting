"""Rebuild 8 point series from public server subsets in this directory.
Python 3.12, numpy, pandas. No credentials and no training data required.
"""
from pathlib import Path
import hashlib, csv, re, json
import numpy as np
import pandas as pd
from fetch_tp import blocks,read
ROOT=Path(__file__).resolve().parent
RESULT=ROOT/'data'
RESULT.mkdir(exist_ok=True)
STATIONS=pd.read_csv(ROOT/'confirmed_coordinates.csv')
assert STATIONS.station.is_unique and len(STATIONS)==8
UTC=pd.date_range('2015-03-31 10:00','2021-04-07 23:00',freq='h',tz='UTC')
assert len(UTC)==52790
LATS=np.arange(439,432,-1)/10
LONS=np.arange(-801,-793)/10
def ij(lat,lon):
    i=int(np.argmin(abs(LATS-lat)));j=int(np.argmin(abs(LONS-lon)))
    assert abs(LATS[i]-lat)<.05 and abs(LONS[j]-lon)<.05
    return i,j
def coord(k):return float(LATS[k[0]]),float(LONS[k[1]])
def label(k):
    lat,lon=coord(k);return f'{lat:.1f}N_{-lon:.1f}W'
def series(A,k):return A[:,k[0],k[1]]
def dt(ts):return ts.strftime('%Y-%m-%dT%H:%M:%SZ')
def dump(df,name):
    df.to_csv(RESULT/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.11g',lineterminator='\n')
def mask(name):
    text=(ROOT/name).read_text()
    rows=np.array([token.split(', ')[1:] for token in text.splitlines() if token.startswith('[0][')],dtype=float)
    assert rows.shape==(7,8) and np.isfinite(rows).all()
    for id,grid in [('latitude',LATS),('longitude',360+LONS)]:
        assert np.allclose(np.fromstring(re.search(r'\.'+id+r'\[\d+\]\n([^\n]+)',text)[1],sep=','),grid)
    return rows
CL=mask('cl_000026.ascii')
LSM=mask('lsm_000172.ascii')
sites={r.station:ij(r.latitude,r.longitude) for r in STATIONS.itertuples()}
assert len(set(sites.values()))==5
i_mgcc,j_mgcc=sites['MGCC']
assert i_mgcc>0
REF=(i_mgcc-1,j_mgcc)
def snow():
    arrays=[];dates=[];history=[]
    for k in pd.period_range('2015-03','2021-04',freq='M'):
        f=ROOT/'months'/f'smlt_{k}.npz'
        info=json.loads(f.with_suffix('.json').read_text(encoding='utf-8'))
        with np.load(f,allow_pickle=False) as a:
            assert np.array_equal(a['lat'],LATS) and np.array_equal(a['lon'],LONS)
            d=a['time'];arr=a['smlt_m']
        assert info['month']==str(k) and info['attrs']['var']=='smlt' and info['attrs']['source_provider']=='cds-grib'
        assert info['attrs']['units']=='m' and info['attrs']['profile']=='standard' and abs(info['bound']['eb']-2e-5)<1e-12
        assert hashlib.sha256(arr.tobytes()).hexdigest()==info['decoded_SHA256']
        assert len(d)==k.days_in_month*24 and arr.shape==(len(d),7,8)
        assert np.all(np.isfinite(arr)) and np.all(arr>=0)
        arrays.append(arr);dates.append(d)
        history.append([str(k),len(d),info['source_URL'],info['decoded_SHA256'],info['source_file_full_SHA256_from_catalog']])
    idx=pd.to_datetime(np.concatenate(dates),utc=True)
    assert idx.equals(pd.date_range('2015-03-01','2021-04-30 23:00',freq='h',tz='UTC').as_unit(idx.unit))
    take=idx.get_indexer(UTC);assert (take>=0).all()
    # Standard packs store hourly increments, NOT accumulations. No second differencing.
    return np.concatenate(arrays)[take].astype('float64')*1000,history
def precip(preview=False):
    frames=[];dates=[]
    for url,path,start,n in blocks():
        if not path.exists() and preview:continue
        tt,arr=read(path.read_bytes(),n,start)
        assert (tt[0]%86400)==3600 and (tt[-1]%86400)==0 and n%24==0
        assert np.isfinite(arr).all()
        # Each UTC cycle has steps 01...23 and 00 of the next day.
        acc=arr.reshape(-1,24,7,8)
        hourly=np.diff(acc,axis=1,prepend=np.zeros_like(acc[:,:1]))
        assert np.max(abs(hourly.sum(axis=1)-acc[:,-1]))<1.e-10
        frames.append(hourly.reshape(-1,7,8));dates.append(tt)
    idx=pd.to_datetime(np.concatenate(dates),unit='s',utc=True)
    assert idx.is_unique and idx.is_monotonic_increasing
    take=idx.get_indexer(UTC)
    if not preview:
        assert (take>=0).all() and np.all(np.diff(np.concatenate(dates))==3600)
    p=np.full((len(UTC),7,8),np.nan)
    p[take>=0]=np.concatenate(frames)[take[take>=0]]*1000.
    return p
def stats(sm,p,flag):
    a=sm[flag];b=p[flag]
    return dict(n_hours=len(a),precip_valid_h=np.isfinite(b).sum(),precip_neg_h=(b<0).sum(),precip_min_raw_mm=np.min(b),
        precip_sum_mm=np.maximum(b,0).sum(),precip_max_mm=np.max(b),snowmelt_valid_h=np.isfinite(a).sum(),
        snowmelt_missing_h=np.isnan(a).sum(),snowmelt_zero_h=(a==0).sum(),snowmelt_gt0_h=(a>0).sum(),
        snowmelt_gt0p02_h=(a>.02).sum(),snowmelt_gt0p1_h=(a>.1).sum(),snowmelt_sum_mmwe=a.sum(),snowmelt_max_mmwe=a.max(),
        peak_snowmelt_utc=dt(UTC[flag][np.argmax(a)]) if a.max()>0 else '')
def build():
    sm,hist=snow()
    p=precip()
    assert np.isfinite(p).all() and np.isfinite(sm).all()
    assert p.min()>-0.001 and p.max()<200 and sm.max()<100
    pd.DataFrame(hist,columns=['month_utc','hours','pack_url','subset_float32_sha256','catalog_full_pack_sha256']).to_csv(ROOT/'snow_sources.csv',index=False)
    base={'time_end_utc':dt(UTC)}
    wide=dict(base);signed=dict(base);summary=[];mstats=[];mapping=[]
    all_hours=np.ones(len(UTC),dtype=bool)
    month_id=UTC.strftime('%Y-%m')
    groups=[(m,(month_id==m)) for m in month_id.unique()]
    for site,cell in sites.items():
        row=STATIONS[STATIONS.station==site].iloc[0]
        lat,lon=coord(cell)
        m=series(sm,cell);b=series(p,cell)
        wide[f'{site}_precip_mm']=np.maximum(b,0.)
        wide[f'{site}_snowmelt_mmwe']=m
        mapping.append(dict(station=site,lat=row.latitude,lon=row.longitude,grid_id=label(cell),grid_lat=lat,grid_lon=lon,
                lake_fraction=CL[cell],land_sea_mask=LSM[cell]))
        summary.append(dict(station=site,grid_id=label(cell),lake_fraction=CL[cell],
                    **stats(m,b,all_hours)))
        for month,mask in groups:
            mstats.append(dict(station=site,month_utc=month,**stats(m,b,mask)))
    checks=[]
    for c in sorted(set(sites.values())|{REF}):
        m=series(sm,c);b=series(p,c);lat,lon=coord(c)
        signed[label(c)+'_precip_signed_mm']=b;signed[label(c)+'_snowmelt_mmwe']=m
        checks.append(dict(grid_id=label(c),lat=lat,lon=lon,lake_fraction=CL[c],land_sea_mask=LSM[c],
            selected_for=' | '.join(s for s,k in sites.items() if k==c),control_only=(c==REF),
            **stats(m,b,all_hours)))
    full=pd.DataFrame(wide)
    dump(full,'ERA5Land_8stations_hourly_UTC')
    dump(pd.DataFrame(signed),'grid_hourly_signed')
    dump(pd.DataFrame(mapping),'station_grid')
    dump(pd.DataFrame(summary),'station_summary')
    dump(pd.DataFrame(checks),'grid_checks')
    dump(pd.DataFrame(mstats),'station_monthly')
    print(pd.DataFrame(summary)[['station','precip_neg_h','precip_min_raw_mm','precip_sum_mm','snowmelt_gt0_h','snowmelt_gt0p02_h','snowmelt_sum_mmwe','snowmelt_max_mmwe']].to_string(index=False))
if __name__=='__main__':build()
