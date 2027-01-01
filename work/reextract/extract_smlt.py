"""Névé ERA5-Land Standard, bounds 0.00002 m, not uncompressed CDS GRIB.
For the pinned extraction environment see docs/INPUTS.md.
The "deaccumulated_hourly" packing flag is false because deaccumulation occurred during ingestion, before packing.
See neve/era5land_ingest.py. No second differencing. Each time is UTC valid time.
Contains modified Copernicus Climate Change Service Information [2026].
Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.
"""
from pathlib import Path
import sys,os,time,hashlib,json,urllib.request,urllib.error,calendar,tempfile,threading
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent
import numpy as np
from neve.cloudpack import CloudPack
out=root/'months';out.mkdir(exist_ok=True)
repo='https://huggingface.co/datasets/pgodlews/neve-era5-land'
revision='48cfa23d27d71a2e274785c7ffcd8feb9254e175'
catalog=root/'standard_smlt.json'
if not catalog.is_file():
 with urllib.request.urlopen('https://huggingface.co/api/datasets/pgodlews/neve-era5-land/tree/'+revision+'/standard/smlt?limit=1000',timeout=30) as r:
  catalog.write_bytes(r.read())
manifest={v['path'][-12:-5]:v for v in json.loads(catalog.read_text(encoding='utf-8'))}
def rng(url,a,b,n):
 req=urllib.request.Request(url,headers={'Range':f'bytes={a}-{b-1}'})
 with urllib.request.urlopen(req,timeout=42) as r:
  assert r.status==206 and r.headers['Content-Range']==f'bytes {a}-{b-1}/{n}', (r.status,r.headers.get('Content-Range'),a,b,n)
  data=r.read(b-a+8)
 assert len(data)==b-a
 return data
def load_month(k):
 v=manifest[k];n=v['size'];u=repo+'/resolve/'+revision+'/'+v['path']
 yyyy,mm=map(int,k.split('-'));nhr=calendar.monthrange(yyyy,mm)[1]*24
 intervals=[];start=time.time()
 with tempfile.TemporaryDirectory(dir=root) as tmp:
  f=Path(tmp)/'extract.nvpk'
  def get(a,b):
   data=rng(u,a,b,n);intervals.append([a,b])
   with f.open('r+b') as fh:
    fh.seek(a);fh.write(data)
  with f.open('w+b') as fh:fh.truncate(n)
  h=min(n,1120000);get(0,h)
  with CloudPack(str(f),backend='rust') as p:
   assert p.shape==(nhr,1801,3600) and tuple(p.chunks)==(24,96,96)
   assert p.attrs['grid_orientation']=='lat:+90..-90,lon:0..359.9'
   assert p.attrs['year']==yyyy and p.attrs['month']==mm and p.attrs['units']=='m' and p.attrs['var']=='smlt'
   assert p.attrs['source_provider']=='cds-grib' and abs(p.bound['eb']-2e-5)<1e-10
   attrs=p.attrs;bound=p.bound
   table=p.index[:,4,29].copy();startdata=p.data0
   extent=[]
   for band in ['base','detail']:
    offsets=startdata+table[band+'_offset'];lens=table[band+'_length']
    if (lens>0).any():extent.append((int(offsets[lens>0].min()),int((offsets+lens).max())))
  for a,b in extent:
   a=max(a,h)
   if b>a:get(a,b)
  with CloudPack(str(f),backend='rust') as p:
   z=p.read((slice(None),slice(461,468),slice(2799,2807)),threads=1)
  assert z.shape==(nhr,7,8) and np.isfinite(z).all() and z.min()>=0
  times=np.datetime64(k+'-01T00','h')+np.arange(nhr)
  stats=dict(month=k,source_URL=u,source_file_full_SHA256_from_catalog=v['lfs']['oid'],total_source_file_bytes=n,
      requested_ranges_end_exclusive=intervals,requested_bytes=sum(b-a for a,b in intervals),time_UTC=str(times[0]),
      units='m of water equivalent per hour',attrs=attrs,bound=bound,decoded_SHA256=hashlib.sha256(z.tobytes()).hexdigest(),
      run_seconds=round(time.time()-start,2),grid_shape=list(z.shape))
  name='smlt_'+k
  (out/(name+'.json')).write_text(json.dumps(stats,indent=2),encoding='utf-8')
  np.savez_compressed(Path(tmp)/'new.npz',smlt_m=z,time=times,lat=np.arange(439,432,-1)/10,lon=np.arange(-801,-793)/10)
  (Path(tmp)/'new.npz').replace(out/(name+'.npz'))
 print('OK',k,stats['requested_bytes'],stats['run_seconds'],float(z.max()),flush=True)
def worker(k):
 if all((out/f'smlt_{k}.{ext}').is_file() for ext in ('npz','json')):return
 for attempt in range(4):
  try:
   load_month(k);return
  except (OSError,TimeoutError) as e:
   print('retry',k,type(e).__name__,str(e)[:65],flush=True)
   if isinstance(e,urllib.error.HTTPError) and e.code==429:time.sleep(int(e.headers.get('Retry-After',180)))
   else:time.sleep(3*(attempt+1))
  except Exception as e:
   print('error',k,type(e).__name__,str(e)[:125],flush=True)
   raise
 raise RuntimeError(k)
if __name__=='__main__':
 core=['2019-01','2019-02','2019-03']
 months=core+sorted(k for k in manifest if '2015-03'<=k<='2021-04' and k not in core)
 assert len(months)==74, (len(months),list(manifest)[:3])
 with ThreadPoolExecutor(max_workers=3) as pool:
  report=list(pool.map(worker,months))
 print('COMPLETE',len(report),flush=True)
