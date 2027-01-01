"""Fetch only the HRRR Zarr chunks containing the eight stations. Public data only."""
from pathlib import Path
import datetime as dt, urllib.request as ur, time,sys, json, concurrent.futures as cf, csv,io,hashlib,zipfile,threading,os,random
import numpy as np
root=Path(__file__).resolve().parent
import blosc
blosc.set_nthreads(1)
cache=root/'cache';cache.mkdir(exist_ok=True)
S='https://hrrrzarr.s3.amazonaws.com/'
vlist=('2m_above_ground/TMP','surface/APCP_1hr_acc_fcst')
def fetch(name,url,force=False):
 p=cache/name
 for test in range(4):
  try:
   if p.exists() and p.with_suffix('.meta').exists() and not force:
    rec=json.loads(p.with_suffix('.meta').read_text());data=p.read_bytes()
    assert rec['key']==url and hashlib.sha256(data).hexdigest()==rec['sha']
    return data,rec
   with ur.urlopen(ur.Request(S+url,headers={'User-Agent':'CreditRiver-water-quality-research/1.0'}),timeout=22) as f:
    data=f.read(5000000)
    assert int(f.headers['Content-Length'])==len(data)<5000000
    rec=dict(key=url,mtime=f.headers['Last-Modified'],bytes=len(data),sha=hashlib.sha256(data).hexdigest())
    p.write_bytes(data);p.with_suffix('.meta').write_text(json.dumps(rec))
    return data,rec
  except Exception as e:
   if test==3 or (test and getattr(e,'code',0)==404):raise
   time.sleep(.6*(test+1)+random.random()/2)
def locs():
 dest=root/'cells.csv'
 if not dest.exists():
  name=root.parents[2]/'inputs'/'coordinates.csv'
  if not name.exists():raise FileNotFoundError('Provide the authorized inputs/coordinates.csv as described in docs/HRRR.md')
  grid='grid/HRRR_chunk_index.zarr/'
  def coord(v):return np.frombuffer(blosc.decompress(fetch(v,grid+v+'/5.3')[0]),'<f8').reshape(133,450)
  x=(coord('longitude')+180)%360-180;y=coord('latitude');rows=[]
  from sample import sites
  original=list(csv.DictReader(name.read_text(encoding='utf-8-sig').splitlines()))
  clean={r['station']:r for r in original}
  assert len(original)==len(sites) and set(clean)==set(sites)
  for station in sites:
   r=clean[station]
   lat,lon=float(r['latitude']),float(r['longitude']);s=lambda x:np.sin(np.radians(x)/2)**2
   km=2*6371*np.arcsin(np.sqrt(s(y-lat)+np.cos(np.radians(y))*np.cos(np.radians(lat))*s(x-lon)))
   a,b=np.unravel_index(np.nanargmin(km),x.shape)
   assert 0<a<132 and 0<b<448 and (a+665)//150==5 and b<150 and km[a,b]<2.2
   rows.append(dict(station=r['station'],lat=lat,lon=lon,y=a+665,x=b+1350,grid_lat=y[a,b],grid_lon=x[a,b],km=km[a,b]))
  with dest.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 cached=list(csv.DictReader(dest.read_text().splitlines()))
 from sample import sites
 assert [r['station'] for r in cached]==sites
 return cached
def cycles():
 a=dt.datetime(2018,7,13);b=dt.datetime(2021,4,1)
 return [a+dt.timedelta(hours=12*i) for i in range((b-a).days*2+1)]
def task(idx):
 c,var=idx
 v=vlist[var];name=c.strftime('%Y%m%d%H')+str(var)
 prefix=c.strftime('sfc/%Y%m%d/%Y%m%d_%Hz_fcst.zarr/')+v+'/'
 try:
  if 'time' in sys.argv:
   data,rec=fetch(name+'h',prefix+'time/0')
   ts=np.frombuffer(blosc.decompress(data),'<f8')
   # extract.py documents invalid axes, which are a scientific exclusion.
   assert len(ts)>0
  else:
   data,rec=fetch(name,prefix+v+'/0.5.9')
   aa=np.frombuffer(blosc.decompress(data),'<f2').reshape(-1,150,150)
   assert len(aa) in [36,48]
  return rec['bytes']
 except Exception as e:
  if getattr(e,'code',0)==404:return 0
  raise RuntimeError(f'Transport or decoding failure at {name}; retry acquisition before analysis') from e
if __name__=='__main__':
 print('Mapped sites:',len(locs()),flush=True)
 dates=cycles()
 # Round-robin across months, using a deterministic permutation for retries.
 order=[(c,v) for c in dates for v in [0,1]];random.Random(101).shuffle(order)
 if 'quick' in sys.argv:order=order[:16]
 total=0;count=0;start=time.time()
 with cf.ThreadPoolExecutor(10) as tp:
  for i,size in enumerate(tp.map(task,order),1):
   total+=size;count+=int(size>0)
   if i%100==0 or i==len(order):print(i,count,round(total/1e6,1),round(time.time()-start,1),flush=True)
