"""Fetch ECCC daily observations for the geographic screen. No credentials required."""
from pathlib import Path
import json,urllib.request,urllib.parse,time,hashlib,os,sys
from datetime import datetime,timezone
from math import radians,asin,sqrt,sin,cos
os.environ.update({k:'1' for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']})
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
W=D.parents[1]
OUT=W.parent/'outputs'/'Day5_Supplementary'/'Weather'
R=D/'raw'
R.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True,parents=True)
URL='https://api.weather.gc.ca/collections/'
INV=URL+'climate-stations/items?bbox=-80.38,43.27,-79.32,44.14&limit=1000&f=json'
def write(tab,path):
    tab.to_csv(path,index=False,float_format='%.12g',encoding='utf-8-sig')
def dist(x,y,u,v):
    a,b,c,d=map(radians,[x,y,u,v])
    return 12742.0176*asin(sqrt(sin((b-d)/2)**2+cos(b)*cos(d)*sin((a-c)/2)**2))
def fetch(url,file):
    if not file.exists():
        for n in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'CreditRiver climate comparison 1.0'}),timeout=55) as r:
                    buf=r.read();assert r.status==200
                j=json.loads(buf);assert 'features' in j
                file.write_bytes(buf)
                break
            except Exception as ex:
                print('retry',file.name,n,str(ex)[:180],flush=True)
                if n>=3:raise
                time.sleep(3*(n+1))
    buf=file.read_bytes()
    obj=json.loads(buf)
    assert obj['numberMatched']==obj['numberReturned']==len(obj['features'])
    return obj['features'],dict(file=file.name,url=url,rows=len(obj['features']),sha256=hashlib.sha256(buf).hexdigest(),downloaded_utc=datetime.fromtimestamp(file.stat().st_mtime,timezone.utc).isoformat())
def inventory():
    inv,meta=fetch(INV,D/'inventory.json')
    sites=pd.read_csv(W/'reextract/data/station_grid.csv')
    assert sites.grid_id.nunique()==5 and len(sites)==8
    rows=[]
    for f in inv:
        s=f['properties']
        dates=[str(s['DLY_'+k+'_DATE'])[:10] for k in ['FIRST','LAST']]
        if dates[0]=='None' or dates[1]=='None' or dates[0]>'2021-03-31' or dates[1]<'2017-04-01':continue
        x,y=f['geometry']['coordinates'][:2]
        for gid,g in sites.groupby('grid_id'):
            z=g.iloc[0]
            near=dist(x,y,z.grid_lon,z.grid_lat)
            st={s.station:dist(x,y,s.lon,s.lat) for _,s in g.iterrows()}
            own=f"{round(y,1):.1f}N_{round(-x,1):.1f}W"
            rows.append(dict(code=s['CLIMATE_IDENTIFIER'],id=s['STN_ID'],gauge=s['STATION_NAME'],lon=x,lat=y,has_hourly_record=s['HAS_HOURLY_DATA'],dly_first=dates[0],dly_last=dates[1],grid_id=gid,sites='|'.join(g.station),distance_km=near,closest_water_site=min(st,key=st.get),closest_water_km=min(st.values()),gauge_grid=own,same_grid=own==gid))
    a=pd.DataFrame(rows).sort_values(['grid_id','distance_km','code'])
    a['rank_km']=a.groupby('grid_id').cumcount()+1
    a['selection']=np.select([a.same_grid,a.distance_km<=20,a.rank_km==1],['same_cell','nearby','outside_20km'],default='excluded')
    a['primary']=a.rank_km.eq(1)
    assert a[['code','grid_id']].duplicated().sum()==0
    write(a,OUT/'Gauge_screen.csv')
    return a,meta
def main():
    a,m=inventory()
    source=[dict(code='inventory',origin='ECCC',**m)]
    print(a.loc[a.selection!='excluded',['code','gauge','distance_km','grid_id','same_grid','selection']].round(2).to_string(index=False),flush=True)
    for g in a[a.selection!='excluded'].code.unique():
        if g=='6152695':
            p=W/'metcheck/gt_6152695.json'
            url=URL+f'climate-daily/items?CLIMATE_IDENTIFIER={g}&datetime=2015-04-01/2021-03-31&limit=2500&f=json'
            assert p.exists()
            status='prior_ECCC_cache'
        else:
            p=R/f'daily_{g}.json'
            url=URL+f'climate-daily/items?CLIMATE_IDENTIFIER={g}&datetime=2017-04-01/2021-03-31&limit=2500&f=json'
            status='ECCC'
        fs,m=fetch(url,p)
        source.append(dict(code=g,origin=status,**m))
        assert {e['properties']['CLIMATE_IDENTIFIER'] for e in fs}=={g}
        t=pd.DataFrame(e['properties'] for e in fs)
        print(g,len(t),[t[k].count() for k in ['TOTAL_PRECIPITATION','TOTAL_RAIN','TOTAL_SNOW','SNOW_ON_GROUND']],flush=True)
        for k in ['TOTAL_PRECIPITATION','TOTAL_RAIN','TOTAL_SNOW','SNOW_ON_GROUND']:
            print(k,t[k+'_FLAG'].value_counts(dropna=False).to_dict(),flush=True)
        write(pd.DataFrame(source),OUT/'Sources_ECCC.csv')
if __name__=='__main__':main()

