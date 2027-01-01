"""Construct paired daily ECCC and ERA5-Land tables from checksum-verified local input archives."""
from fetch import W,OUT,D,R,write,dist
import numpy as np,pandas as pd
import hashlib,json,sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(W/'reextract'))
from fetch_tp import blocks,read
P=OUT/'reproduce'
P.mkdir(exist_ok=True)
cl = pd.date_range('2017-04-01','2021-03-31')
tim = pd.date_range(cl[0]-pd.Timedelta(hours=19),cl[-1]+pd.Timedelta(hours=60),freq='h',tz='UTC')
a=pd.read_csv(OUT/'Gauge_screen.csv',dtype={'code':str})
a=a.loc[a.selection!='excluded'].copy()
def xy(k):
    y,x=k.split('N_')
    return -float(x[:-1]),float(y)
def ind(k):
    x,y=xy(k)
    return 439-round(y*10),801+round(x*10)
def mkpair():
    out=[]
    for row in a.to_dict('records'):
        out.append(row.copy())
        extra=[]
        if row['sites']=='MGCC':
            extra.extend([('own_cell',row['gauge_grid']),('MGCC_north',f"{xy(row['grid_id'])[1]+.1:.1f}N_{-xy(row['grid_id'])[0]:.1f}W")])
        for name,grid in extra:
            r=row.copy()
            r.update(grid_id=grid,selection=name,distance_km=dist(r['lon'],r['lat'],*xy(grid)),same_grid=grid==r['gauge_grid'],rank_km=None,primary=False)
            if name=='own_cell':
                r.update(sites='',closest_water_site='',closest_water_km=None)
            out.append(r)
    b=pd.DataFrame(out)
    b['pair']=['P'+str(i+1).zfill(2) for i in range(len(b))]
    assert not b.duplicated(['grid_id','code']).any() and b.grid_id.nunique()==8
    assert set(b[b.selection=='own_cell'].code)=={'6158731','6155750'}
    b['within_20km']=b.selection.isin(['nearby','same_cell'])
    b['nearest_in_range']=b.primary&b.within_20km
    write(b[['pair','code','gauge','grid_id','sites','selection','same_grid','within_20km','nearest_in_range','rank_km','distance_km','gauge_grid','closest_water_site','closest_water_km']],OUT/'Pairs.csv')
    return sorted(b.grid_id.unique())
def hashes(x):
    return hashlib.sha256(x).hexdigest()
def station():
    table=[]
    for src in pd.read_csv(OUT/'Sources_ECCC.csv',dtype=str).itertuples():
        if src.code=='inventory': continue
        path=(W/'metcheck' if src.origin=='prior_ECCC_cache' else R)/src.file
        data=path.read_bytes()
        assert hashes(data)==src.sha256
        f=json.loads(data)['features']
        c=a[a.code==src.code].iloc[0]
        assert all(np.allclose([c.lon,c.lat],v['geometry']['coordinates'][:2],atol=1e-6,rtol=0) for v in f)
        raw=pd.DataFrame(v['properties'] for v in f)
        assert raw.CLIMATE_IDENTIFIER.eq(src.code).all() and raw.STN_ID.eq(c.id).all()
        raw.index=pd.to_datetime(raw.LOCAL_DATE)
        assert raw.index.is_unique and cl.isin(raw.index).all()
        raw=raw.reindex(cl)
        t=pd.DataFrame(dict(code=src.code,date=cl),index=cl)
        for v,obs in [('tp_mm','TOTAL_PRECIPITATION'),('rain_mm','TOTAL_RAIN'),('snow_cm','TOTAL_SNOW'),('depth_cm','SNOW_ON_GROUND')]:
            t[v]=raw[obs].astype(float)
            flags=raw[obs+'_FLAG'].fillna('')
            t[v+'_flag']=flags
            assert flags.isin(['','E','M','T']).all() and raw[obs].dropna().ge(0).all()
            assert raw.loc[flags=='T',obs].eq(0).all() and raw.loc[flags=='M',obs].isna().all()
        table.append(t)
    write(pd.concat(table),P/'ECCC_daily.csv')
def hourly(gids):
    sources=[]
    base=W/'reextract'
    manifest=pd.read_csv(base/'precip_sources.csv').set_index('block')
    idx=np.array([ind(g) for g in gids],int).T
    assert (idx>=0).all() and (idx[0]<7).all() and (idx[1]<8).all()
    blocks_tp=[]
    for url,path,start,n in blocks():
        if start+n*3600<tim[0].timestamp() or start>tim[-1].timestamp():continue
        b=path.read_bytes()
        m=manifest.loc[path.name]
        assert hashes(b)==m.sha256 and m.url==url and int(m.hours)==n
        ts,arr=read(b,n,start)
        assert (ts[0]%86400)==3600 and (ts[-1]%86400)==0 and n%24==0
        acc=arr[:,idx[0],idx[1]].reshape(-1,24,len(gids))
        x=np.diff(acc,axis=1,prepend=np.zeros_like(acc[:,:1]))
        assert np.max(abs(x.sum(axis=1)-acc[:,-1]))<1.e-10
        blocks_tp.append(pd.DataFrame(x.reshape(n,-1)*1000,columns=gids,index=pd.to_datetime(ts,unit='s',utc=True)))
        sources.append(dict(variable='tp',file=path.name,url=url,cache_sha256=m.sha256))
    tp=pd.concat(blocks_tp).reindex(tim)
    assert np.isfinite(tp).all().all()
    qa=dict(min_signed_tp_mm_h=float(tp.min().min()),negative_tp_hours_across_cells=int((tp<0).sum().sum()),sum_clipped_tp_mm_across_cells=float(-tp.clip(upper=0).sum().sum()))
    tp=tp.clip(lower=0)
    def hourlypack(k):
        mats=[]
        for month in pd.period_range('2017-03','2021-04',freq='M'):
            path=(base if k=='smlt' else W/'event_mechanisms/rainfall')/'months'/f'{k}_{month}.npz'
            m=json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
            with np.load(path,allow_pickle=False) as z:
                assert np.array_equal(z['lat'],np.arange(439,432,-1)/10)
                assert np.array_equal(z['lon'],np.arange(-801,-793)/10)
                a=z[k+'_m']
                hr=pd.to_datetime(z['time'],utc=True)
            assert m['month']==str(month)
            assert m['attrs']['source_provider']==('cds-grib' if k=='smlt' else 'ecmwf-arco')
            assert abs(m['bound']['eb']-({'smlt':2e-5,'sf':1e-4}[k]))<1e-12
            assert hashes(a.tobytes())==m.get('decoded_SHA256',m.get('decoded_sha256'))
            assert len(hr)==month.days_in_month*24 and a.shape==(len(hr),7,8) and np.isfinite(a).all() and a.min()>=0
            mats.append(pd.DataFrame(a[:,idx[0],idx[1]].astype(float)*1000,columns=gids,index=hr))
            sources.append(dict(variable=k,file=path.name,url=m.get('source_URL',m.get('url')),cache_sha256=hashes(path.read_bytes()),decoded_sha256=hashes(a.tobytes())))
        z=pd.concat(mats).reindex(tim)
        assert np.isfinite(z).all().all()
        return z
    sf=hourlypack('sf')
    sm=hourlypack('smlt')
    liq=(tp-sf).clip(lower=0)
    write(pd.DataFrame(sources),OUT/'Sources_ERA5.csv')
    old=pd.read_csv(W/'event_mechanisms/rainfall/water_hourly_UTC.csv.gz')
    old.index=pd.to_datetime(old.time_end_utc,utc=True)
    old=old.reindex(tim)
    cols=[]
    var={'tp':tp,'sf':sf,'liquid':liq,'melt':sm}
    for k,df in var.items():
        for g in gids:
            if g+'_'+k in old:
                err=abs(df[g]-old[g+'_'+k])
                assert err.count()==len(tim)
                cols.append(err.max())
    qa.update(hours_per_grid=len(tim),verified_grid_fields=len(cols),max_abs_error_vs_prior_mm_h=float(max(cols)),sum_negative_tp_minus_sf_trimmed_mm=float(-(tp-sf).clip(upper=0).sum().sum()))
    print(qa,flush=True)
    assert len(cols)==24 and max(cols)<1e-6
    tables=[]
    for g in gids:
        buf=pd.DataFrame({k+'_mm':df[g] for k,df in var.items()})
        daily=buf.rolling(24,min_periods=24).sum().clip(lower=0)
        for h in (5,6,12):
            labels=pd.date_range(cl[0]-pd.Timedelta(days=1),cl[-1]+pd.Timedelta(days=1))
            utc=labels.tz_localize('UTC')+pd.Timedelta(hours=24+h)
            v=daily.loc[utc].copy()
            v['grid_id']=g
            v['date']=labels
            v['end_utc_next_day']=h
            assert v.notna().all().all()
            tables.append(v)
    d=pd.concat(tables)
    d.to_csv(P/'ERA5_daily.csv.gz',index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})
    (OUT/'Hourly_QA.json').write_text(json.dumps(qa,indent=2),encoding='utf8')
if __name__=='__main__':
    station()
    hourly(mkpair())

