"""Build hourly WSC discharge for 02HB001 and 02HB008 from the cached public files."""
from pathlib import Path
import csv, hashlib, json, lzma, math
import numpy as np
import pandas as pd
from fetch_wsc import BASE, SRC, STATIONS

START='2015-03-31 00:00:00'
STOP='2021-04-08 00:00:00'
CLOCK=pd.date_range(START, STOP, freq='h', inclusive='left', name='hour_start_est')
TLOCAL='Timestamp (UTC-05:00)'
GRADE={-2:'UNUSABLE',-1:'UNSPECIFIED',0:'UNDEFINED',10:'ICE',20:'ESTIMATED',
       30:'PARTIAL DAY',40:'DRY',50:'REVISED'}
def distance(a,b):
    a1,a2=map(math.radians,a)
    b1,b2=map(math.radians,b)
    h=math.sin((b1-a1)/2)**2+math.cos(a1)*math.cos(b1)*math.sin((b2-a2)/2)**2
    return 12742017.6*math.asin(math.sqrt(h))

def station_metadata(st):
    rec=json.loads((SRC/f'{st}_station.json').read_text(encoding='utf8'))['features'][0]
    name=rec['properties']['STATION_NAME']
    assert rec['properties']['STATION_NUMBER']==st
    pos=rec['geometry']['coordinates'][::-1]
    key={'02HB001':'Cataract','02HB008':'Silver'}[st]
    coords=pd.read_csv(BASE.parent/'reextract/confirmed_coordinates.csv',index_col='station')
    row=coords.loc[key]
    wq=(row.latitude,row.longitude)
    flow=(row.streamflow_latitude,row.streamflow_longitude)
    return dict(id=st,project_name=STATIONS[st],official_station=name,
                WSC_lat=pos[0],WSC_lon=pos[1],location_flow_lat=flow[0],location_flow_lon=flow[1],
                WSC_to_location_flow_m=round(distance(flow,pos),2),
                location_water_lat=wq[0],location_water_lon=wq[1],
                WSC_to_location_water_m=round(distance(wq,pos),2))

def parse(st,product,name):
    src=SRC/f'Discharge.Working@{st}.20110101_{product}.csv.xz'
    with lzma.open(src,'rt',encoding='utf8') as f:
        header=''.join(next(f) for i in range(14))
    assert ('# Location: '+name) in header and 'UTC-05:00' in header
    assert 'Instantaneous Values' in header and 'Value units: m^3/s' in header
    t=pd.read_csv(src,comment='#',low_memory=False,float_precision='round_trip')
    all_start,all_end=t.iloc[0,0], t.iloc[-1,0]
    t=t.loc[t[TLOCAL].ge(START)&t[TLOCAL].lt(STOP)].copy()
    utc=pd.to_datetime(t['ISO 8601 UTC'],utc=True,format='ISO8601')
    local=utc.dt.tz_localize(None)-pd.Timedelta(hours=5)
    assert (local.dt.floor("s")==pd.to_datetime(t[TLOCAL])).all()
    assert local.is_monotonic_increasing and not local.duplicated().any()
    assert set(t.Grade)<=GRADE.keys()
    assert t['Approval Level'].eq('Approved').all()
    assert np.isfinite(t.Value).all() and t.Value.ge(0).all()
    t.index=pd.DatetimeIndex(local, name='timestamp_est')
    t['valid']=t.Grade.ne(-2)&t['Approval Level'].eq('Approved')&t.Value.ge(0)
    t['clean']=t.Grade.eq(-1)&t.valid
    t['q']=t.Value.where(t.valid)
    t['ice']=t.Grade.eq(10)
    t['estimated']=t.Grade.eq(20)
    t['unusable']=t.Grade.eq(-2)
    t['has_qualifier']=t['Qualifiers'].notna()
    origin=t.index.floor('h')
    t['sec']=(t.index-origin).total_seconds()
    t['step']=t.index.to_series().diff().dt.total_seconds()
    t['inside_step']=t['step'].where(origin==origin.to_series(index=t.index).shift(),0)
    h=t.groupby(origin,sort=True).agg(
        Q=('q','mean'),Q_all=('Value','mean'),n=('Value','size'),n_used=('valid','sum'),
        n_ice=('ice','sum'),n_estimated=('estimated','sum'),n_unusable=('unusable','sum'),
        n_qualifiers=('has_qualifier','sum'),all_unspecified=('clean','all'),first=('sec','min'),
        last=('sec','max'),max_step=('inside_step','max')).reindex(CLOCK)
    for c in [k for k in h if k.startswith('n')]:
        h[c]=h[c].fillna(0).astype(int)
    h['max_gap_min']=h[['first','max_step']].assign(close=3600-h['last']).max(axis=1)/60
    h['Q_strict']=h.Q.where(h.all_unspecified.eq(True)&h.n.gt(0))
    h['Q_covered']=h.Q_strict.where((h.n>=4)&(h['max_gap_min']<=15))
    assert h.n.sum()==len(t)
    info={'id':st,'series':product,'source_created':header.splitlines()[0],
          'full_first_utc':all_start,'full_last_utc':all_end,'study_records':len(t),
          'first_study_utc':t['ISO 8601 UTC'].iloc[0],'last_study_utc':t['ISO 8601 UTC'].iloc[-1],
          'duplicate_timestamps':int(t.index.duplicated().sum()),
          'approved_records':int(t['Approval Level'].eq('Approved').sum()),
          'grade_counts':{str(g)+' '+GRADE[g]:int(n) for g,n in t.Grade.value_counts().items()},
          'qualifier_counts':t.Qualifiers.value_counts().to_dict(),
          'five_min_steps':int(t['step'].eq(300).sum()), 'fifteen_min_steps':int(t['step'].eq(900).sum()),
          'max_interval_min':float(t['step'].max()/60),
          'hours':len(h),'n_valid_hours':int(h.Q.count()), 'n_strict_hours':int(h.Q_strict.count()),
          'n_covered_strict_hours':int(h.Q_covered.count()),
          'n_hours_any_ice':int((h.n_ice>0).sum()), 'n_hours_any_estimated':int((h.n_estimated>0).sum()),
          'n_hours_any_unusable':int((h.n_unusable>0).sum()),
          'n_hours_no_record':int((h.n==0).sum()),'n_hours_1_to_3':int(h.n.between(1,3).sum()),
          'n_hours_gap_over15_min':int(h.max_gap_min.gt(15).sum())}
    return h,info

def daily(st,df):
    js=json.loads((SRC/f'{st}_Hydat_daily.json').read_text(encoding='utf8'))
    x=pd.DataFrame([z['properties'] for z in js['features']])
    x.index=pd.to_datetime(x.DATE)
    assert x.index.is_unique
    d=df[['Q_m3s','Q_raw_m3s']].resample('D').mean()
    d.index.name='day_est'
    d['hours']=df.Q_m3s.resample('D').count()
    d['hours_raw']=df.Q_raw_m3s.resample('D').count()
    d['HYDAT_m3s']=x['DISCHARGE']
    d['HYDAT_flag']=x['DISCHARGE_SYMBOL_EN']
    d.to_csv(BASE/f'daily_checks_{st}.csv')
    vals=[]
    for c,n in [('Q_m3s','hours'),('Q_raw_m3s','hours_raw')]:
        z=d.loc[d[n]==24,[c,'HYDAT_m3s']].dropna()
        e=(z[c]-z.HYDAT_m3s).abs()
        vals.append(dict(id=st,hourly_source=c,n_complete_days=len(e),
                         mean_abs_difference=float(e.mean()),max_abs_difference=float(e.max()),
                         correlation=float(z[c].corr(z.HYDAT_m3s))))
    return vals

def build():
    records=json.loads((BASE/'sources.json').read_text(encoding='utf8'))
    needed={f'source/Discharge.Working@{st}.20110101_{p}.csv.xz' for st in STATIONS for p in ('corrected','raw')}
    needed.update(f'source/{st}_{tag}.json' for st in STATIONS for tag in ('Hydat_daily','station'))
    assert needed <= {x['path'] for x in records},'WSC manifest is incomplete.'
    for entry in records:
        assert hashlib.sha256((BASE/entry['path']).read_bytes()).hexdigest()==entry['sha256']
    stats=[]
    coords=[]
    diagnostics=[]
    variants=[]
    for st in STATIONS:
        meta=station_metadata(st)
        coords.append(meta)
        c,cs=parse(st,'corrected',meta['official_station'])
        r,rs=parse(st,'raw',meta['official_station'])
        stats.extend([cs,rs])
        df=pd.DataFrame({'Q_m3s':c.Q,'Q_raw_m3s':r.Q,'Q_strict_m3s':c.Q_strict,
                         'Q_raw_all_m3s':r.Q_all,'Q_strict_covered_m3s':c.Q_covered,
                         'Q_raw_strict_m3s':r.Q_strict},index=CLOCK)
        for prefix,src in [('corrected',c),('raw',r)]:
            for col in ['n','n_used','n_ice','n_estimated','n_unusable','n_qualifiers','max_gap_min']:
                df[prefix+'_'+col]=src[col]
        df['hour_start_utc']=(df.index+pd.Timedelta(hours=5)).strftime('%Y-%m-%dT%H:%M:%SZ')
        df['hour_end_utc']=(df.index+pd.Timedelta(hours=6)).strftime('%Y-%m-%dT%H:%M:%SZ')
        df.to_csv(BASE/f'hourly_{st}.csv')
        diagnostics.extend(daily(st,df))
        delta=(df.Q_m3s-df.Q_raw_m3s).abs().dropna()
        variants.append(dict(id=st,paired=len(delta),diff_gt_1e_9=int((delta>1e-9).sum()),
                             mean_abs_difference=delta.mean(),max_abs_difference=delta.max(),
                             missing_corrected=' '.join(df.index[df.Q_m3s.isna()].astype(str))))
        print(st,meta,cs,rs,variants[-1],diagnostics[-2:],flush=True)
    pd.DataFrame(coords).to_csv(BASE/'locations.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(BASE/'daily_summary.csv',index=False)
    pd.DataFrame(variants).to_csv(BASE/'corrected_vs_raw.csv',index=False)
    (BASE/'quality.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
if __name__=='__main__':
    build()
