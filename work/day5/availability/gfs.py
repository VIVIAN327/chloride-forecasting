"""Decode selected GRIB2 messages locally, with no further network activity."""
from evidence import *
import subprocess,math,shutil
from email.utils import parsedate_to_datetime
UTC=dt.timezone.utc
def u(b,a,k=4):
    return int.from_bytes(b[a:a+k],'big')
def initial(b):
    return dt.datetime(u(b,28,2),*b[30:35],tzinfo=UTC)
def stamp(t):
    return t.isoformat().replace('+00:00','Z')
def start_hour(t):
    return dt.datetime.fromtimestamp(int(t),UTC)
heads=[]
hashkey={}
for p in sorted(CACHE.glob('GFS_*')):
    if '.' in p.name:
        continue
    b=p.read_bytes()
    assert len(b)==512 and b[:4]==b'GRIB' and b[7]==2
    assert b[20]==1 and b[41]==3 and b[113]==4 and b[126]==1 and b[35]==0 and b[36]==1
    assert u(b,67)==1440 and u(b,71)==721 and u(b,100)==u(b,104)==250000
    t=initial(b)
    h=u(b,127)
    assert p.name==t.strftime('GFS_%Y%m%d_%H_f')+f'{h:03d}'
    row=dict(source_id=p.name,cycle_utc=stamp(t),lead_h=h,valid_utc=stamp(t+dt.timedelta(hours=h)),
             dx_deg=u(b,100)/1e6,dy_deg=u(b,104)/1e6,nx=u(b,67),ny=u(b,71),
             first_parameter_discipline_category_id=f'{b[6]}-{b[118]}-{b[119]}',
             first_message_length=u(b,8,8),grib_edition=2,bytes_read=512,url=req(p.name)['url'])
    heads.append(row)
    hashkey[row['cycle_utc'],h]=p.name
assert len(heads)==24
table('GFS_headers.csv',heads)
objects=[]
inventory=[]
for p in sorted(CACHE.glob('AWS_head_*')):
    if '.' in p.name:
        continue
    b=data(p.name)
    t=initial(b)
    h=u(b,127)
    key=hashkey[stamp(t),h]
    fi=p.name.replace('AWS_head_','AWS_idx_')
    ix=data(fi).decode().splitlines()
    tm=parsedate_to_datetime(req(p.name)['last_modified'])
    delay=(tm-t).total_seconds()/3600
    objects.append(dict(cycle_utc=stamp(t),lead_h=h,object_modified_utc=stamp(tm),
         delta_from_cycle_h=round(delay,5),same_day=(t.date()==tm.date()),nc_header_equal=(data(key)==b),
         has_SNOM=any(':SNOM:' in line for line in ix),has_SMRATE=any(':SMRATE:' in line for line in ix),
         index_modified=req(fi)['last_modified'],
         index_id=fi,object_id=p.name,source_id=key,object_bytes=req(p.name)['content_range'].split('/')[-1],
         url=req(p.name)['url']))
    for line in ix:
        n,pos,d,f,level,interval,*_=line.split(':')
        if (f=='TMP' and level=='2 m above ground') or f in ('APCP','WEASD','SNOD','SNOM','SMRATE','CSNOW'):
            inventory.append(dict(index_id=fi,cycle_utc=stamp(t),lead_h=h,field=f,level=level,interval=interval,
                                message=n,offset=pos))
table('GFS_object_times.csv',objects)
table('GFS_field_inventory.csv',inventory)
gdal=os.environ.get('GDAL_BIN')
env=dict(os.environ,GDAL_PAM_ENABLED='NO',GRIB_NORMALIZE_UNITS='YES',GRIB_ADJUST_LONGITUDE_RANGE='YES')
if gdal:
    home=Path(gdal).parent
    if (home/'apps/gdal/share/gdal').is_dir():
        env['GDAL_DATA']=str(home/'apps/gdal/share/gdal')
        env['PROJ_LIB']=str(home/'share/proj')
def cmd(program,*args,inputs=None):
    tool=shutil.which(program,path=gdal)
    if not tool:
        raise RuntimeError('Install GDAL with GRIB support and set GDAL_BIN.')
    z=subprocess.run([tool,*args],env=env,text=True,capture_output=True,input=inputs,check=True)
    if 'ERROR' in z.stderr:
        raise RuntimeError(z.stderr)
    return z.stdout
stations=read(ROOT/'work/reextract/confirmed_coordinates.csv')
xy=[(round(float(r['longitude'])*4)/4,round(float(r['latitude'])*4)/4) for r in stations]
pts=''.join(f'{x:.2f} {y:.2f}\n' for x,y in xy)
assert data('AWS_p06_12')==data('GDEX_p06_12')
for key in ('snow_flag','t2m'):
    assert data('AWS_'+key+'_header')==data('GDEX_'+key)[:180]
decoded=[]
values={}
tags=['GFS2015_first_msg','GDEX_p06_12','GDEX_t2m','GDEX_snow_flag',
      'GDEX_20210407_9_rain_and_snow','GDEX_20210115_9_rain_and_snow','GDEX_20210115_12_rain_and_snow',
      'GDEX_20210115_9_swe','GDEX_20210115_12_swe','GDEX_20210115_12_t2m','GDEX_20210115_12_snow_flag',
      'GDEX_20210227_9_rain_and_snow','GDEX_20210227_12_rain_and_snow']
for tag in tags:
    b=data(tag)
    assert b[:4]==b'GRIB' and b[-4:]==b'7777' and u(b,8,8)==len(b)
    report=json.loads(cmd('gdalinfo','-json',CACHE/tag))
    assert report['size']==[1440,721] and len(report['bands'])==1
    info=report['bands'][0]['metadata']['']
    t=start_hour(info['GRIB_REF_TIME'])
    tt=start_hour(info['GRIB_VALID_TIME'])
    lead=(tt-t).total_seconds()/3600
    assert t==initial(b)
    first=u(b,127)
    name=info['GRIB_ELEMENT']
    if 'rain_and_snow' in tag or tag=='GDEX_p06_12':
        assert name.startswith('APCP') and first==6 and lead in [9,12] and info['GRIB_PDS_PDTN']=='8'
    elif tag.endswith('t2m'):
        assert name=='TMP' and info['GRIB_UNIT']=='[C]' and '2-' in info['GRIB_SHORT_NAME']
    elif tag.endswith('swe'):
        assert name=='WEASD'
    elif tag.endswith('snow_flag'):
        assert name=='CSNOW'
    values[tag]=[float(s) for s in cmd('gdallocationinfo','-valonly','-geoloc',CACHE/tag,inputs=pts).splitlines()]
    assert len(values[tag])==8 and all(math.isfinite(x) for x in values[tag])
    decoded.append(dict(id=tag,cycle_utc=stamp(t),valid_utc=stamp(tt),interval_start_h=first,interval_end_h=lead,
        variable=name,unit=info['GRIB_UNIT'],level=info['GRIB_SHORT_NAME'],message_bytes=len(b),sha256=digest(b),
        gdal=cmd('gdalinfo','--version').strip(),min_site_value=min(values[tag]),max_site_value=max(values[tag])))
table('GFS_decoded_messages.csv',decoded)
sites=[]
for date in ('2021-01-15','2021-04-07'):
    winter=date=='2021-01-15'
    for i,s in enumerate(stations):
        v=lambda key:values[key][i]
        a=v('GDEX_20210115_9_rain_and_snow' if winter else 'GDEX_20210407_9_rain_and_snow')
        b=v('GDEX_20210115_12_rain_and_snow' if winter else 'GDEX_p06_12')
        assert b-a>=-0.01
        x,y=xy[i]
        sites.append(dict(cycle_utc=date+'T00:00:00Z',station=s['station'],longitude_deg=x,latitude_deg=y,
            temperature_12h_degC=round(v('GDEX_20210115_12_t2m' if winter else 'GDEX_t2m'),4),
            snow_flag_12h=v('GDEX_20210115_12_snow_flag' if winter else 'GDEX_snow_flag'),
            total_precip_06_09_mm=round(a,5),total_precip_06_12_mm=round(b,5),derived_precip_09_12_mm=round(b-a,5),
            snow_water_09_mm=round(v('GDEX_20210115_9_swe'),4) if winter else None,
            snow_water_12_mm=round(v('GDEX_20210115_12_swe'),4) if winter else None))
for i,s in enumerate(stations):
    x,y=xy[i]
    a=values['GDEX_20210227_9_rain_and_snow'][i]
    b=values['GDEX_20210227_12_rain_and_snow'][i]
    assert b>=a
    sites.append(dict(cycle_utc='2021-02-27T00:00:00Z',station=s['station'],longitude_deg=x,latitude_deg=y,
            total_precip_06_09_mm=round(a,5),total_precip_06_12_mm=round(b,5),derived_precip_09_12_mm=round(b-a,5)))
table('GFS_site_examples.csv',sites)
print('PASS',len(heads),'headers',len(decoded),'complete messages',len(set(xy)),'shared grid points')
