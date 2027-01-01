"""Independently inventory original NOAA HRRR GRIB object modification times, skipping optional external indexes."""
from fetch import *
from xml.etree import ElementTree as ET
D=root/'inventory';D.mkdir(exist_ok=True)
origin='https://noaa-hrrr-bdp-pds.s3.amazonaws.com/'
def inventory(c):
 prefix=c.strftime('hrrr.%Y%m%d/conus/hrrr.t%Hz.wrfsfcf')
 path=D/c.strftime('%Y%m%d%H.xml')
 for attempt in range(4):
  try:
   if not path.exists():
    with ur.urlopen(origin+'?list-type=2&prefix='+prefix,timeout=14) as req:
     raw=req.read(300000);tree=ET.fromstring(raw)
    assert tree.findtext('{*}IsTruncated')=='false' and tree.findtext('{*}Prefix')==prefix
    path.write_bytes(raw)
   xml=path.read_bytes();tree=ET.fromstring(xml)
   assert tree.findtext('{*}IsTruncated')=='false' and tree.findtext('{*}Prefix')==prefix
   inf={q.findtext('{*}Key'):q for q in tree.findall('{*}Contents')}
   ans=[]
   for lead in range(1,36):
    key=prefix+f'{lead:02d}.grib2'; obj=inf.get(key)
    if obj is not None and int(obj.findtext('{*}Size'))>1000000:
     stamp=obj.findtext('{*}LastModified');ans.append([c.isoformat(),lead,stamp,int(obj.findtext('{*}Size')),key])
   return ans
  except Exception as e:
   if attempt==3:raise RuntimeError('NOAA inventory incomplete; retry before analysis') from e
   time.sleep(1+attempt)
if __name__=='__main__':
 C=[c for c in cycles() if c>=dt.datetime(2020,3,30)]
 with cf.ThreadPoolExecutor(5) as p, (root/'GRIB_clock.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow('cycle_utc lead_h object_modified_utc bytes key'.split())
  for i,r in enumerate(p.map(inventory,C)):
   w.writerows(r)
   if i%100==0:print(i,len(r),flush=True)
 print(len(C))
