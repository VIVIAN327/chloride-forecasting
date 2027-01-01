"""Read selected original NOAA GRIB2 messages with GDAL to cross-check the decoded grid."""
from fetch import *
from sourceclock import origin
import subprocess
Q=Path(os.environ['QGIS_HOME'])
env=dict(os.environ,GDAL_DATA=str(Q/'apps/gdal/share/gdal'),PROJ_LIB=str(Q/'share/proj'),GDAL_PAM_ENABLED='NO',GDAL_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',GDAL_CACHEMAX='32')
raw=root/'raw';raw.mkdir(exist_ok=True)
def gdal(exe,args,stdin=None):
 return subprocess.run([str(Q/'bin'/(exe+'.exe')),*args],text=True,encoding='utf8',capture_output=True,env=env,input=stdin,check=True,creationflags=0x08000000).stdout
def message(t):
 c,h=t;pref=c.strftime('hrrr.%Y%m%d/conus/hrrr.t%Hz.wrfsfcf')+f'{h:02d}.grib2'
 idx=ur.urlopen(origin+pref+'.idx',timeout=25).read().decode().splitlines()
 for i,kind in enumerate([f':TMP:2 m above ground:{h} hour fcst:',f':APCP:surface:{h-1}-{h} hour acc fcst:']):
  j,=[m for m,v in enumerate(idx) if kind in v]
  a=int(idx[j].split(':')[1]);b=int(idx[j+1].split(':')[1])-1
  path=raw/(c.strftime('%Y%m%d%H')+f'_{h:02d}_{i}.grb2')
  if not path.exists():
   with ur.urlopen(ur.Request(origin+pref,headers={'Range':f'bytes={a}-{b}'}),timeout=35) as r:
    assert r.status==206 and r.headers['Content-Range'].startswith(f'bytes {a}-{b}/')
    data=r.read(14000000);assert data[:4]==b'GRIB' and data[-4:]==b'7777' and len(data)==b-a+1
    path.write_bytes(data)
  info=json.loads(gdal('gdalinfo',['-json',str(path)]))
  band=info['bands'][0];m=band['metadata'][''];unit=m['GRIB_UNIT']
  assert info['size']==[1799,1059] and int(m['GRIB_VALID_TIME'].split()[0])==(c-dt.datetime(1970,1,1)).total_seconds()+3600*h
  assert (i==0 and unit=='[C]') or (i==1 and 'kg' in unit)
  pts=''.join(f"{r['x']} {1058-int(r['y'])}\n" for r in locs())
  xp=[float(z) for z in gdal('gdallocationinfo',['-valonly',str(path)],pts).splitlines()]
  yield dict(cycle=c,lead=h,field=i,unit=unit,key=pref,start=a,end=b,grib=xp)
def run(t):
 for it in range(3):
  try:return list(message(t))
  except Exception as ex:
   if it==2:raise RuntimeError('Could not validate original GRIB messages') from ex
def main():
 cases=[(dt.datetime(y,1,15),h) for y in (2019,2020,2021) for h in (7,18,29)]+[(dt.datetime(2020,12,25,12),h) for h in (9,19,31)]
 with cf.ThreadPoolExecutor(4) as tp:ans=[r for batch in tp.map(run,cases) for r in batch]
 out=[]
 for r in ans:
  p=cache/(r['cycle'].strftime('%Y%m%d%H')+str(r['field']))
  if not p.exists():raise FileNotFoundError('Missing Zarr sample; finish acquisition first')
  arr=np.frombuffer(blosc.decompress(p.read_bytes()),'<f2').reshape(-1,150,150)
  for s,g in zip(locs(),r.pop('grib')):
   v=float(arr[r['lead']-1,int(s['y'])%150,int(s['x'])%150])-(273.15 if not r['field'] else 0)
   out.append(dict(r,station=s['station'],original=g,zarr=v,abs_error=abs(v-g)))
 assert len(out)==len(cases)*len(locs())*2
 if out:
  with open('GRIB_crosscheck.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
  for i in [0,1]:
   rows=[q for q in out if q['field']==i];print(i,len(rows),max(q['abs_error'] for q in rows),sum(q['original']>0 for q in rows))
if __name__=='__main__':main()
