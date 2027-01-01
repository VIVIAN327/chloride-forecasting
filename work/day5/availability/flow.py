"""Read-only station and fixed-test discharge audit."""
from evidence import *
import math,zipfile,io,xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
def dist(y,x,Y,X):
    a,b,c,d=map(math.radians,map(float,(y,x,Y,X)))
    return 12742017.6*math.asin(math.sqrt(math.sin((a-c)/2)**2+math.cos(a)*math.cos(c)*math.sin((b-d)/2)**2))
def ix(rows):
    return {r['station']:r for r in rows}
def fh(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()
CORE=ROOT/'work'
R=CORE/'rebuild'
coords=CORE/'reextract/confirmed_coordinates.csv'
loc=ix(read(coords))
geo_source=CORE/'mechanisms/catchments.csv'
if not geo_source.is_file():geo_source=ROOT/'inputs/flow_areas.csv'
catchments=ix(read(geo_source))
assert set(catchments)==set(loc)
ci=ix([e for e in read(R/'flux_CI.csv') if int(e['block_h'])==168])
books=ix(read(R/'six_checks.csv'))
def frame(p):
    return pd.read_csv(p,parse_dates=[0],index_col=0)
F=frame(R/'features.csv')
B=frame(R/'hourly_budget.csv')
S=frame(R/'six.csv')
hours=pd.date_range('2015-03-31 10:00','2021-04-07 23:00',freq='h')
assert F.index.equals(hours) and S.index.equals(hours) and B.index.equals(hours)
fixed=hours[hours>='2019-06-18 03:00']
assert len(fixed)==15837
mapdir=ROOT/'inputs/cvc_map'
bookdir=Path(os.environ.get('Q_BOOKS',ROOT/'inputs/discharge'))
cmap=mapdir/'official_CVC_map_points.json'
page=mapdir/'cvc_monitoring_map_page.html'
html=page.read_text('utf8')
assert html.strip()
points={e['station_info'].split('<')[0].split()[-1]:e for e in json.loads(cmap.read_bytes()) if e['type_display']=='Streamflow station'}
W=json.loads(data('WSC_bbox'))
assert len(W['features'])==W['numberMatched']==W['numberReturned']
Wlist={e['properties']['STATION_NUMBER']:e for e in W['features']}
meta=[]
dailyq_by_id={}
for g in ['02HB001','02HB008','02HB026']:
    r=json.loads(data('WSC_'+g))['features'][0]
    p=r['properties']
    assert p['STATION_NUMBER']==g and p==Wlist[g]['properties']
    h=json.loads(data('HYDAT_period_'+g))
    archive=json.loads(data('HYDAT_all_02HB026')) if g=='02HB026' else json.loads((CORE/'flow_fix/source'/f'{g}_Hydat_daily.json').read_bytes())
    dailyq=[e['properties'] for e in archive['features'] if e['properties']['DISCHARGE'] is not None]
    last=max(dailyq,key=lambda r:r['DATE'])
    dailyq_by_id[g]=pd.Series({pd.Timestamp(e['DATE']):e['DISCHARGE'] for e in dailyq})
    periods=[e for e in dailyq if '2015-03-31'<=e['DATE']<='2021-04-07']
    assert h['numberMatched']==(0 if g=='02HB026' else 2200)
    meta.append(dict(id=g,official_station=p['STATION_NAME'],status=p['STATUS_EN'],latitude=r['geometry']['coordinates'][1],
        longitude=r['geometry']['coordinates'][0],gross_km2=round(p['DRAINAGE_AREA_GROSS'],1),effective_km2=p['DRAINAGE_AREA_EFFECT'],
        study_daily_rows=h['numberMatched'],study_daily_flow_values=len(periods),
        last_nonNull_flow_in_checked_source=last['DATE'],last_flag=last['DISCHARGE_SYMBOL_EN'],
        checked_dates='complete returned daily archive' if g=='02HB026' else '2015-03-01 to 2021-04-30',
        matched_to_inputs='no' if g=='02HB026' else 'yes',metadata=req('WSC_'+g)['url'],daily_index=req('HYDAT_period_'+g)['url']))
table('wsc_reference.csv',meta)
proof=[dict(source='CVC public map (local snapshot)',file=p.name,sha256=fh(p),source_type='authorized local snapshot') for p in (page,cmap)]
for item in json.loads((CORE/'flow_fix/sources.json').read_bytes()):
    if '02HB' in item['path']:
        p=CORE/'flow_fix'/item['path']
        assert item['sha256']==fh(p)
        proof.append(dict(source='WSC public archive (local copy)',file=p.name,sha256=item['sha256'],url=item['url'],retrieved_utc=item['retrieved_utc']))
for p in (coords,geo_source,R/"flux_CI.csv",R/'features.csv',R/'hourly_budget.csv',R/'six.csv',R/'six_checks.csv'):
    proof.append(dict(source='study',file=p.name,sha256=fh(p)))
match=[]
support=[]
scenario=[]
header=[]
checks=[]
for s,geo in loc.items():
    y,x=map(float,[geo['latitude'],geo['longitude']])
    geom='WQ' if not geo['streamflow_latitude'] else 'supplied flow point'
    fy,fx=(y,x) if geom=='WQ' else (float(geo['streamflow_latitude']),float(geo['streamflow_longitude']))
    area=float(catchments[s]['polygon_area'])
    attribute=float(catchments[s]['drainage_km2'])
    assert area>0 and attribute>0
    confirmed=s in ('Cataract','Silver')
    if confirmed:
        g='02HB001' if s=='Cataract' else '02HB008'
        name=Wlist[g]['properties']['STATION_NAME']
    else:
        g=min(points,key=lambda k:dist(fy,fx,points[k]['lat'],points[k]['long']))
        name=points[g]['name']
    qp=F[s+'_Q']
    qb=B[s+'_Q_m3s']
    cl=B[s+'_Cl_mg_L']
    if confirmed:
        r=Wlist[g]
        assert r['properties']['STATION_NAME']==name
        xx,yy=r['geometry']['coordinates']
        aq=round(r['properties']['DRAINAGE_AREA_GROSS'],1)
        hourly=frame(CORE/'flow_fix'/f'hourly_{g}.csv').reindex(hours)
        ref_pred,ref_budget=hourly['Q_raw_strict_m3s'],hourly['Q_m3s']
        q=qb.resample('D').agg(['count','mean'])
        pair=pd.concat([q['mean'][q['count']==24],dailyq_by_id[g]],axis=1,keys=['q','h']).dropna()
        checks.append(dict(station=s,gauge=g,days=len(pair),first_day=str(pair.index.min().date()),
            last_day=str(pair.index.max().date()),MAE_m3_s=(pair.q-pair.h).abs().mean(),pearson_r=pair.q.corr(pair.h)))
        source_link=req('WSC_'+g)['url']
        detail='file ID, coordinates and daily check'
    else:
        r=points[g]
        assert r['link'] and name
        assert r['link'] in html and g in html and r['lat'] in html and r['long'] in html
        xx,yy=float(r['long']),float(r['lat'])
        closest_cvc=min(points,key=lambda k:dist(fy,fx,points[k]['lat'],points[k]['long']))
        assert closest_cvc==g
        ref_pred=ref_budget=S[s+'_Q']
        aq=None
        source_link=r['link']
        detail='nearest mapped CVC streamflow station to '+geom+' only'
        book=bookdir/books[s]['book']
        with zipfile.ZipFile(book) as f:
            ss=[''.join(e.itertext()) for e in ET.fromstring(f.read('xl/sharedStrings.xml'))]
            sheets=[e.attrib['name'] for e in ET.fromstring(f.read('xl/workbook.xml')).findall('{*}sheets/{*}sheet')]
            assert books[s]['sheet'] in sheets
            tokens=' '.join(ss+sheets)
            header.append(dict(station=s,sheet=books[s]['sheet'],date_time_hour_Q_columns=books[s]['columns'],
                n_strings=len(ss),has_discharge_m3s_label=('Discharge (m3/s)' in tokens),candidate_id_found=g in tokens,
                numeric_station_tokens='|'.join(sorted(set(re.findall(r'(?<!\d)8\d{6}(?!\d)',tokens)))),
                drainage_area_label=bool(re.search('drainage area|catchment area',tokens,re.I)),observations=books[s]['records'],
                station_file_sha256=fh(book)))
    np.testing.assert_allclose(qp,ref_pred,equal_nan=True,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(qb,ref_budget,equal_nan=True,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(cl,F[s+'_Cl'],equal_nan=True,rtol=1e-10,atol=1e-10)
    d=dist(y,x,yy,xx)
    fw=min(Wlist.values(),key=lambda r:dist(fy,fx,*reversed(r['geometry']['coordinates'])))
    match.append(dict(station=s,WQ_lat=y,WQ_lon=x,study_area_km2=area,archived_DrainKm2=attribute,listed_Q_lat=geo['streamflow_latitude'],
         listed_Q_lon=geo['streamflow_longitude'],gauge_id=g,gauge=name,agency='WSC' if confirmed else 'CVC',
         evidence=detail,series_id='confirmed' if confirmed else 'candidate only',gauge_lat=yy,gauge_lon=xx,
         gauge_gross_area_km2=aq,distance_WQ_to_gauge_m=round(d,2),
         distance_listed_Q_to_gauge_m=round(dist(fy,fx,yy,xx),2) if geom!='WQ' else None,
         forecast_Q='raw strict' if confirmed else 'hourly',flux_Q='corrected' if confirmed else 'hourly',original_area_multiplier=1,
         applied_lag_hours=0,nearest_WSC_to_reference_for_check_only=fw['properties']['STATION_NUMBER'],
         reference_point=geom,nearest_WSC_status=fw['properties']['STATUS_EN'],
         nearest_WSC_distance_m=round(dist(fy,fx,*reversed(fw['geometry']['coordinates'])),2),source=source_link))
    valid=(cl>0)&qb.ge(0)
    rate=(86.4*cl*qb).where(valid)
    np.testing.assert_allclose(rate,B[s+'_total_kg_day'],rtol=1e-9,equal_nan=True)
    for version,t in [('all',hours),('fixed',fixed)]+[(f'Apr{year}_Mar{year+1}',hours[(hours>=f'{year}-04-01')&(hours<f'{year+1}-04-01')]) for year in range(2017,2021)]:
        q=qb.loc[t]
        support.append(dict(station=s,period=version,first_hour=t[0],last_hour=t[-1],clock_hours=len(t),
            valid_forecast_Q=qp.loc[t].count(),valid_flux_Q=q.count(),first_valid_flux_Q=q.first_valid_index(),
            last_valid_flux_Q=q.last_valid_index(),valid_C=int((cl.loc[t]>0).sum()),paired_hours=rate.loc[t].count(),
            paired_mean_kg_d=rate.loc[t].mean(),hourly_input_check='passed'))
    paired=rate.loc[fixed].dropna()
    mu=float(paired.mean())
    assert len(paired)>0
    if confirmed:
        f=area/aq
        trial=(86.4*cl.loc[paired.index]*qb.loc[paired.index]*f).mean()
        assert abs(trial-f*mu)<1.e-7
        lo,hi=[float(ci[s][j]) for j in ('flux_lb','flux_ub')]
        scenario.append(dict(station=s,WSC_id=g,paired_hours=len(paired),study_area_km2=area,gross_gauge_km2=aq,
             area_factor=f,source_mean_kg_day=mu,scenario_mean_kg_day=trial,delta_kg_day=trial-mu,change_pct=100*(f-1),
             source_95lo=lo,source_95hi=hi,scenario_95lo=lo*f,scenario_95hi=hi*f,day_block=7,
             source_kg_day_km2=mu/area,scenario_kg_day_km2=trial/area,area_metadata=source_link,
             DrainKm2_check_factor=attribute/aq,DrainKm2_check_kg_day=mu*attribute/aq))
assert len(scenario)==2 and len(match)==8
table('gauge_pairing.csv',match)
table('hourly_support.csv',support)
table('area_scenario.csv',scenario)
table('CVC_source_check.csv',header)
table('HYDAT_crosscheck.csv',checks)
table('existing_evidence.csv',proof)
print(scenario)
print(checks)
