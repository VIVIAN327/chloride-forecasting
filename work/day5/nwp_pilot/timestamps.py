"""Bounded S3 availability audit. No model responses are used in setting the rule."""
import sys,os,json,csv,datetime as dt,hashlib,urllib.request as req,xml.etree.ElementTree as et,time
from pathlib import Path
import concurrent.futures as cf
ROOT=Path(__file__).resolve().parent
W=ROOT.parents[1]
C=ROOT/'cache'
O=W.parent/'outputs'/'Day5_Supplementary'/'NWP_pilot'
for p in (C,O):p.mkdir(parents=True,exist_ok=True)
BASE='https://noaa-gfs-bdp-pds.s3.amazonaws.com/'
H=dt.timedelta(hours=1)
UTC=dt.timezone.utc
def stamp(x):return x.astimezone(UTC).strftime('%Y-%m-%dT%H:%M:%SZ') if x else ''
def parse(x):return dt.datetime.fromisoformat(x.replace('Z','+00:00'))
def prefix(cycle):
    folder='atmos/' if cycle>=parse('2021-03-23T12:00:00Z') else ''
    return cycle.strftime('gfs.%Y%m%d/%H/')+folder+cycle.strftime('gfs.t%Hz.pgrb2.0p25.f')
def table(name,rows):
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with (O/name).open('w',encoding='utf-8-sig',newline='') as fp:
        cw=csv.DictWriter(fp,cols);cw.writeheader();cw.writerows(rows)
def read(p):
    with p.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def per_cycle(c):
    key=prefix(c)+'0'
    url=BASE+'?list-type=2&prefix='+key
    file=C/c.strftime('%Y%m%d%H.xml')
    for repeat in range(3):
        try:
            if not file.exists():
                with req.urlopen(url,timeout=12) as r:data=r.read(500000)
                assert len(data)<500000
                et.fromstring(data)
                file.write_bytes(data)
            root=et.fromstring(file.read_bytes())
            assert root.findtext('{*}IsTruncated')=='false' and root.findtext('{*}Prefix')==key
            rows={item.findtext('{*}Key'):(parse(item.findtext('{*}LastModified')),int(item.findtext('{*}Size'))) for item in root.findall('{*}Contents')}
            return c,rows,dict(cycle_utc=stamp(c),source=url,objects=len(rows),sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        except Exception as ex:
            if repeat==2:return c,{},dict(cycle_utc=stamp(c),source=url,error=repr(ex))
            time.sleep(.5*(repeat+1))
def main():
    times=[parse('2021-03-24T00:00:00Z')+6*H*k for k in range(33)]
    probe=[parse(f'{y}-01-15T00:00:00Z') for y in range(2016,2022)]+[parse('2015-04-01T00:00:00Z')]
    with cf.ThreadPoolExecutor(max_workers=3) as pool:result=list(pool.map(per_cycle,times+probe))
    data={c:r for c,r,_ in result}
    table('S3_queries.csv',[m for c,r,m in result])
    rows=[];ready={}
    for c in data:
        for f in range(1,37):
            key=prefix(c)+f'{f:03d}'
            x,n=data[c].get(key,(None,0));idx,ni=data[c].get(key+'.idx',(None,0))
            ready[c,f]=max(x,idx)+H/4 if n and ni else None
            rows.append(dict(cycle_utc=stamp(c),lead_h=f,object=key,bytes=n,last_modified_utc=stamp(x),index_bytes=ni,index_last_modified_utc=stamp(idx),proxy_ready_utc=stamp(ready[c,f]),data_modified_delay_min=round((x-c).total_seconds()/60,2) if x else ''))
    table('S3_object_times.csv',rows)
    # Use the independently screened common start list, fixed UTC minus five hours.
    import numpy as np
    orig=[]
    for st in ('MGCC','Old Derry','Levi','Fletchers','Belfountain','Silver','Cataract','Hwy10'):
        file=W/'day3/runs/y2020/42/predictions/test'/st/'CNN_GRU.npz'
        with np.load(file,allow_pickle=False) as z:orig.append(set(z['issue_time'].astype('datetime64[s]').astype(str)))
    common=set.intersection(*orig)
    assert common, "No common issue times."
    detail=[]
    for i in range(7*24-11):
        issue=parse('2021-03-25T05:00:00Z')+H*i
        local=(issue-5*H).replace(tzinfo=None).isoformat()
        assert issue+12*H<=parse('2021-04-01T05:00:00Z')
        for age in (4,6,12):
            rec=dict(issue_EST=local,issue_utc=stamp(issue),common=int(local in common),min_age_h=age,matched=0)
            for c in reversed(times):
                a=(issue-c)//H
                if not age<=a<=24:continue
                files=[ready[c,f] for f in range(a,a+13)]
                if not all(files) or max(files)>issue:continue
                rec.update(cycle_utc=stamp(c),age_h=a,matched=1,first_file=a,last_file=a+12,proxy_ready_utc=stamp(max(files)),remaining_min=round((issue-max(files)).total_seconds()/60,2))
                break
            detail.append(rec)
    table('Pilot_origins.csv',detail)
    summary=[]
    for scope in ('all','common'):
        for age in (4,6,12):
            rows=[x for x in detail if x['min_age_h']==age and (scope=='all' or x['common'])]
            matches=[x for x in rows if x['matched']]
            ages=[x['age_h'] for x in matches]
            summary.append(dict(scope=scope,min_age_h=age,origins=len(rows),matched=len(ages),min_realized_age=min(ages,default=None),max_realized_age=max(ages,default=None),cycles=len({x['cycle_utc'] for x in matches})))
    table('Coverage.csv',summary)
    print(summary,flush=True)
if __name__=='__main__':main()

