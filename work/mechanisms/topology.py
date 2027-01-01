import sqlite3,hashlib,sys,os
from pathlib import Path
import numpy as np,pandas as pd
from pyproj import Transformer
import shapely
from shapely.ops import transform
D=Path(__file__).resolve().parent
g=(Path(sys.argv[1]) if len(sys.argv)>1 else D.parents[1]/'inputs/catchments.gpkg').resolve()
conn=sqlite3.connect(g.as_uri()+'?mode=ro&immutable=1',uri=True)
def decode(v):
 assert v[:2]==b'GP'
 raw=shapely.from_wkb(v[8+[0,32,48,48,64][(v[3]>>1)&7]:])
 assert raw.is_valid and not raw.is_empty
 return raw
us=Transformer.from_crs(4326,26917,always_xy=True).transform
pts={};polys={};stats=[];records=[]
for s,b,z in conn.execute('select station,geom,watershed_name from Stations_Watershed_Affiliation'):
 site='Fletchers' if s=='Fletcher' else s
 point=decode(b)
 pts[site]=transform(us,point)
for s,b,area,r,i,forest in conn.execute('select station,geom,DrainKm2,RoadDens,ImpervPct,ForestPct from Station_Upstream_Watersheds'):
 site='Fletchers' if s=='Fletcher' else s
 pol=decode(b)
 polys[site]=pol
 stats.append(dict(station=site,drainage_km2=area,polygon_area=pol.area/1e6,archived_RoadDens=r,archived_ImpervPct=i,archived_ForestPct=forest,offset_m=pol.distance(pts[site]),within_own_polygon=pol.covers(pts[site])))
for a in pts:
 for b in pts:
  if a==b:continue
  overlap=polys[b].intersection(polys[a]).area/polys[a].area
  inside=polys[b].covers(pts[a])
  dist=polys[b].boundary.distance(pts[a])
  records.append(dict(A=a,B=b,A_covered_by_B=inside,A_boundary_distance_m=dist,share_A_in_B=overlap,straight_line_km=pts[a].distance(pts[b])/1000,nested=(inside and overlap>=0.99 and dist>100 and polys[a].area<polys[b].area)))
pd.DataFrame(stats).to_csv(D/'catchments.csv',index=False,float_format='%.10g')
pd.DataFrame(records).to_csv(D/'nested.csv',index=False,float_format='%.10g')
print(pd.DataFrame(stats).round(3).to_string(index=False))
print(pd.DataFrame(records).query('A_covered_by_B or share_A_in_B>0.99').round(4).to_string(index=False))
print(hashlib.sha256(g.read_bytes()).hexdigest())
