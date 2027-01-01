"""Read-only requests for metadata, GRIB2 headers and individually selected GRIB messages.
Python 3.10+, standard library. Saves all downloaded material to the audit cache only.
"""
from pathlib import Path
import os,sys,csv,hashlib,json,datetime as dt,urllib.request as url,urllib.error,time,re

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','GDAL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'work/day5/availability'
CACHE=WORK/'cache'
OUT=ROOT/'outputs/Day5_Supplementary/Availability'
for p in (WORK,CACHE,OUT):
    p.mkdir(exist_ok=True,parents=True)
os.environ.update(TEMP=str(WORK),TMP=str(WORK))
def digest(b):
    return hashlib.sha256(b).hexdigest()
def table(name,records):
    assert records
    keys=list(dict.fromkeys(k for r in records for k in r))
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=keys)
        w.writeheader()
        w.writerows(records)
def read(name):
    with Path(name).open(encoding='utf-8-sig') as fp:
        return list(csv.DictReader(fp))
def grab(key,href,window=None,limit=1_400_000):
    path=CACHE/key
    meta=CACHE/(key+'.request.json')
    rn=('bytes=%d-%d'%window) if window else ''
    if meta.exists():
        rec=json.loads(meta.read_text('utf-8'))
        assert rec['url']==href and rec['request_range']==rn
        if rec.get('sha256'):
            assert digest(path.read_bytes())==rec['sha256']
            return rec
        # Retain failed attempts and retry the request on the next invocation.
        with (CACHE/(key+'.failures.jsonl')).open('a', encoding='utf-8') as history:
            history.write(json.dumps(rec, sort_keys=True)+'\n')
    rec=dict(id=key,url=href,request_range=rn,retrieved_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))
    try:
        h={'Range':rn} if rn else {}
        req=url.Request(href,headers=h)
        with url.urlopen(req,timeout=15) as resp:
            rec.update(status=resp.status,last_modified=resp.headers.get('Last-Modified',''),
                       content_range=resp.headers.get('Content-Range',''))
            if window:
                assert resp.status==206 and rec['content_range'].startswith('bytes %d-%d/'%window)
                assert window[1]-window[0]+1<=limit
                limit=window[1]-window[0]+1
            data=resp.read(limit+1)
            assert len(data)<=limit
            if window:
                assert len(data)==limit
            path.write_bytes(data)
            rec.update(bytes=len(data),sha256=digest(data))
    except urllib.error.HTTPError as ex:
        rec.update(status=ex.code,error=ex.reason)
    except Exception as ex:
        rec.update(error=type(ex).__name__)
    meta.write_text(json.dumps(rec,ensure_ascii=False,indent=2),'utf-8')
    print(key,rec.get('status'),rec.get('bytes'),rec.get('error',''),flush=True)
    return rec
def data(key):
    return (CACHE/key).read_bytes()
def req(key):
    return json.loads((CACHE/(key+'.request.json')).read_text('utf-8'))
def collect_flow():
    ed='https://api.weather.gc.ca/collections/'
    grab('WSC_bbox',ed+'hydrometric-stations/items?bbox=-80.3,43.45,-79.5,44.1&limit=250&f=json')
    for g in ('02HB001','02HB008','02HB026'):
        grab('WSC_'+g,ed+'hydrometric-stations/items?STATION_NUMBER='+g+'&f=json')
    for g in ('02HB001','02HB008','02HB026'):
        grab('HYDAT_period_'+g,ed+'hydrometric-daily-mean/items?STATION_NUMBER='+g+'&datetime=2015-03-31/2021-04-07&limit=1&f=json')
    grab('HYDAT_last_02HB026',ed+'hydrometric-daily-mean/items?STATION_NUMBER=02HB026&limit=2&sortby=-DATE&f=json')
    grab('HYDAT_all_02HB026',ed+'hydrometric-daily-mean/items?STATION_NUMBER=02HB026&limit=365&sortby=-DATE&f=json')
    save_checks()

def collect():
    grab('GDEX_info','https://gdex.ucar.edu/datasets/d084001/')
    grab('GDEX_fields','https://gdex.ucar.edu/datasets/d084001/metadata/grib2.xml')
    grab('NCEP_status00','https://www.nco.ncep.noaa.gov/pmb/nwprod/prodstat_new/prdst_00_UTC_GFS.html')
    grab('NOAA_catalogue','https://registry.opendata.aws/noaa-gfs-bdp-pds/')
    grab('NOAA_GRIB_moisture','https://www.nco.ncep.noaa.gov/pmb/docs/grib2/grib2_doc/grib2_table4-2-0-1.shtml')
    grab('NOAA_GRIB_land','https://www.nco.ncep.noaa.gov/pmb/docs/grib2/grib2_doc/grib2_table4-2-2-0.shtml')
    grab('AWS_timestamp','https://docs.aws.amazon.com/AmazonS3/latest/userguide/UsingMetadata.html')
    gfs='https://data.gdex.ucar.edu/d084001/{0}/{1}/gfs.0p25.{1}{2:02d}.f{3:03d}.grib2'
    samples=[('20150331',6,12)]+[(str(y)+'0401',0,12) for y in range(2015,2022)]
    samples += [('20210407',h,12) for h in (0,6,12,18)]
    samples += [('20150401',0,h) for h in (3,6,9,15,18,21,24)]
    for d,cycle,lead in samples:
        address=gfs.format(d[:4],d,cycle,lead)
        grab('GFS_%s_%02d_f%03d'%(d,cycle,lead),address,(0,511))
    ref=req('GFS_20150401_00_f012')
    if ref.get('sha256'):
        n=int.from_bytes(data(ref['id'])[8:16],'big')
        if 16<n<600000:
            grab('GFS2015_first_msg',ref['url'],(0,n-1))
    grab('GFS2015_inventory_probe',ref['url']+'.idx')
    cloud='https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.20210407/{0:02d}/atmos/gfs.t{0:02d}z.pgrb2.0p25.f012'
    for hour in (0,6,12,18):
        grab('AWS_idx_%02d'%hour,cloud.format(hour)+'.idx')
        grab('AWS_head_%02d'%hour,cloud.format(hour),(0,511))
    if req('AWS_idx_00').get('sha256'):
        index=data('AWS_idx_00').decode().splitlines()
        for i,line in enumerate(index[:-1]):
            for field,label in [('APCP:surface:6-12 hour acc','p06_12'),('TMP:2 m above ground:12 hour','t2m'),('CSNOW:surface:12 hour','snow_flag')]:
                if ':'+field in line:
                    a,b=int(line.split(':')[1]),int(index[i+1].split(':')[1])-1
                    if b-a>1100000:
                        continue
                    ref=grab('GDEX_'+label,req('GFS_20210407_00_f012')['url'],(a,b))
                    if label=='p06_12':
                        grab('AWS_'+label,cloud.format(0),(a,b))
                    elif ref.get('sha256'):
                        grab('AWS_'+label+'_header',cloud.format(0),(a,a+179))
    for d,f in [('20210115',9),('20210115',12),('20210407',9),('20210227',9),('20210227',12)]:
        stem=d+'_'+str(f)
        folder='atmos/' if d>'20210323' else ''
        link=f'https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d}/00/{folder}gfs.t00z.pgrb2.0p25.f{f:03d}'
        ix=grab('AWS_idx_'+stem,link+'.idx')
        obj=grab('AWS_head_'+stem,link,(0,511))
        nc=gfs.format(d[:4],d,0,f)
        key='GFS_%s_00_f%03d'%(d,f)
        h=grab(key,nc,(0,511))
        if not all(r.get('sha256') for r in (ix,obj,h)):
            continue
        idx=data(ix['id']).decode().splitlines()
        fields={f'APCP:surface:6-{f} hour acc fcst':'rain_and_snow'}
        if d=='20210115':
            fields[f'WEASD:surface:{f} hour fcst']='swe'
            if f==12:
                fields[f'TMP:2 m above ground:{f} hour fcst']='t2m'
                fields[f'CSNOW:surface:{f} hour fcst']='snow_flag'
        for i,line in enumerate(idx[:-1]):
            for field,label in fields.items():
                if ':'+field+':' in line:
                    a,b=int(line.split(':')[1]),int(idx[i+1].split(':')[1])-1
                    if b-a>1100000:
                        continue
                    peek=grab('GDEXpeek_'+stem+'_'+label,nc,(a,a+179))
                    if peek.get('sha256'):
                        msg=data(peek['id'])
                        if msg.startswith(b'GRIB') and int.from_bytes(msg[8:16],'big')==b-a+1:
                            grab('GDEX_'+stem+'_'+label,nc,(a,b))
    save_checks()

def save_checks():
    audit=sorted((json.loads(p.read_text('utf8')) for p in CACHE.glob('*.request.json')),key=lambda e:e['id'])
    table('public_source_checks.csv',audit)
if __name__=='__main__':
    if sys.argv[1:]==['flow']:collect_flow()
    else:collect()
