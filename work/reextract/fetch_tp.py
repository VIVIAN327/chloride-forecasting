"""Retrieve point neighbourhood from NSF NCAR GDEX d633008 via OPeNDAP.
Each time is the end of the accumulation interval, in UTC.
"""
import http.client,threading,struct,re,urllib.request as ur,time,hashlib,csv,sys
from pathlib import Path
from datetime import datetime, timedelta,timezone
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
base='https://thredds.rda.ucar.edu/thredds/dodsC/'
collection='e5land.oper.fc.sfc.accumu'
local=threading.local()
here=Path(__file__).resolve().parent
raw=here/'ncar_tp'
raw.mkdir(exist_ok=True)
def blocks():
 for year in range(2015,2022):
  for month in range(1,13):
   prefix=f'{year}{month:02d}'
   if not '201503'<=prefix<='202104':continue
   for day in [1,6,11,16,21,26]:
    t0=datetime(year,month,day,1,tzinfo=timezone.utc)
    t1=(t0+timedelta(days=7)).replace(day=1,hour=0) if day==26 else t0+timedelta(days=4,hours=23)
    if t1.strftime('%Y%m%d')<'20150329' or t0.strftime('%Y%m%d')>'20210409':continue
    length=int((t1-t0).total_seconds()/3600)+1
    file=f'{collection}.tp_228.{t0:%Y%m%d%H}-{t1:%Y%m%d%H}.nc'
    url=f'{base}files/d633008/{collection}/{prefix}/{file}.dods?tp%5B0:1:{length-1}%5D%5B461:1:467%5D%5B2799:1:2806%5D'
    yield url,raw/(file+'.dods'),int(t0.timestamp()),length
def read(blob,n,start):
 header,body=blob.split(b'\nData:\n',1)
 assert f'Float32 tp[valid_time = {n}][latitude = 7][longitude = 8]'.encode() in header
 def array(n,typ):
  nonlocal body
  assert struct.unpack('>II',body[:8])==(n,n)
  ar=np.frombuffer(body,offset=8,count=n,dtype=typ).astype('float64')
  body=body[8+ar.nbytes//8*np.dtype(typ).itemsize:]
  return ar
 vals=array(n*56,'>f4').reshape(n,7,8)
 ts=array(n,'>f8')
 la=array(7,'>f8');lo=array(8,'>f8')
 assert not body and (ts==np.arange(n)*3600+start).all()
 assert np.max(abs(la-np.arange(439,432,-1)/10))<1e-5 and np.max(abs(lo-np.arange(2799,2807)/10))<1e-5
 return ts,vals
def get(job):
 url,path,start,n=job
 for attempt in range(5):
  try:
   if path.exists():b=path.read_bytes()
   else:
    if getattr(local,'c',None) is None:local.c=http.client.HTTPSConnection('thredds.rda.ucar.edu',timeout=75)
    c=local.c
    c.request('GET',url.split('.edu',1)[1],headers={'User-Agent':'CreditRiverERA5/1.0 hydrology-research; small spatial subset'})
    r=c.getresponse()
    if r.status!=200:
     r.read()
     if r.status in [301,302,307,308]:b=ur.urlopen(url,timeout=75).read()
     else:raise RuntimeError(r.status)
    else:b=r.read()
   read(b,n,start)
   if not path.exists():path.write_bytes(b)
   return path.name,hashlib.sha256(b).hexdigest(),url,n
  except Exception as e:
   if getattr(local,'c',None):local.c.close()
   local.c=None
   print('Retry',path.name,repr(e),flush=True)
   if attempt<4:time.sleep([2,6,12,30][attempt])
   else:raise
if __name__=='__main__':
 jobs=sorted(blocks(),key=lambda j:(not '201901' in j[1].name,not '201902' in j[1].name,not '201903' in j[1].name,j[2]))
 print(len(jobs),jobs[0],flush=True)
 records=[];t=time.monotonic()
 with ThreadPoolExecutor(max_workers=3) as pool:
  tasks=[pool.submit(get,j) for j in jobs]
  for idx,f in enumerate(as_completed(tasks),1):
   try:records.append(f.result())
   except Exception as e:print('Missing',repr(e),flush=True)
   if idx<=5 or idx%10==0 or idx==18:print(idx,len(records),round(time.monotonic()-t,1),flush=True)
 with (here/'precip_sources.csv').open('w',encoding='utf-8-sig',newline='') as out:
  w=csv.writer(out);w.writerow(['block','sha256','url','hours']);w.writerows(sorted(records))
 print(len(records),'validated blocks',flush=True)
 assert len(records)==len(jobs), 'Incomplete TP download. Rerun fetch-era.'
