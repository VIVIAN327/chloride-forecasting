"""Rebuild the ELC urban fraction from a local, authorized 2026 layer."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import sqlite3,json
import numpy as np,pandas as pd,shapely
from pyproj import Transformer
from topology import polys,decode,g
from hydro import load,write,sha
D=Path(__file__).resolve().parent
src=g.parent/'CVC_ELC_2026.gpkg'
base='https://services1.arcgis.com/d0ZCwU7eGKVeNiEE/arcgis/rest/services/ELC_2026/FeatureServer/0'
def main():
    # Feature IDs, attributes and geometry must refer to the SAME authorized snapshot.
    con=sqlite3.connect(src.as_uri()+'?mode=ro&immutable=1',uri=True)
    local=con.execute("select fid, ELC_CODE, TYPE, Hectares, geom from elc_2026 where LandU_Clas='Urban' order by fid").fetchall()
    ref=pd.read_sql_query("select fid AS FID, Data_Year from elc_2026 where LandU_Clas='Urban' order by fid",con).set_index('FID')
    con.close()
    assert len(ref)>0 and ref.index.is_unique and list(ref.index)==[r[0] for r in local]
    reference=g.parent/'qgis_authoritative_station_areas.csv'
    if reference.is_file():
        auth=pd.read_csv(reference).set_index('station')
        auth.index=auth.index.str.replace('Credit ','',regex=False)
        auth=auth.rename(index={'Fletcher':'Fletchers'})
    crs=Transformer.from_crs(4326,26917,always_xy=True)
    def raw_geom(v):return shapely.from_wkb(v[8+[0,32,48,48,64][(v[3]>>1)&7]:])
    polys1=np.array([raw_geom(b[4]) for b in local],dtype=object)
    geo=shapely.transform(polys1,crs.transform,interleaved=False)
    bad=~shapely.is_valid(geo)
    print('Original invalid',sum(~shapely.is_valid(polys1)),'projected invalid',sum(bad))
    geo[bad]=shapely.make_valid(geo[bad])
    assert shapely.is_valid(geo).all()
    tree=shapely.STRtree(geo)
    details=[];summary=[]

    for name,P in polys.items():
        ii=tree.query(P,predicate='intersects')
        area=shapely.area(shapely.intersection(geo[ii],P))/1e6
        yr=ref.iloc[ii].Data_Year.to_numpy(int)
        for y in sorted(set(yr)):
            mask=yr==y
            details.append(dict(station=name,Data_Year=y,objects=int((area[mask]>0).sum()),area_km2=area[mask].sum(),share_urban_pct=100*area[mask].sum()/area.sum()))
        rate=100*area.sum()/(P.area/1e6)
        ref_pct=np.nan
        if reference.is_file():
            ref_pct=100*auth.loc[name,'urban_km2']/auth.loc[name,'drainage_area_km2']
            assert abs(ref_pct-rate)<.01 and round(rate)==round(ref_pct),(name,ref_pct,rate)
        summary.append(dict(station=name,polygon_km2=P.area/1e6,urban_km2=area.sum(),urban_pct=rate,archived_qgis_pct=ref_pct,manuscript_pct=round(rate),
                             share_urban_pre2015_pct=100*sum(area[yr<2015])/sum(area),
                             share_urban_2015_2021_pct=100*sum(area[(yr>=2015)&(yr<=2021)])/sum(area),
                             share_urban_2023_pct=100*sum(area[yr==2023])/sum(area)))
    write(details,'urban_by_year');write(summary,'urban_provenance')
    print(pd.DataFrame(summary).round(4).to_string(index=False))
    (D/'ELC_inventory.json').write_text(json.dumps({'url':base,'date_field':'Data_Year','invalid_original':int(sum(~shapely.is_valid(polys1))),'projected_repaired':int(sum(bad)),'n_features_matched':len(ref),'source_hashes':{p.name:sha(p) for p in [g,src,reference] if p.exists()}},indent=2))
if __name__=='__main__':main()
