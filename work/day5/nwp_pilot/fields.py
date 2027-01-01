"""Decode one 12 h case per day in the predeclared final-week 6 h age pilot."""
from timestamps import *
import math,subprocess,re,email.utils
Q=Path(os.environ['QGIS_HOME'])
env=dict(os.environ,GDAL_DATA=str(Q/'apps/gdal/share/gdal'),PROJ_LIB=str(Q/'share/proj'),GDAL_PAM_ENABLED='NO',GDAL_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',GDAL_CACHEMAX='32')
def get(name,obj,modified,rng=None):
    p=C/name
    side=p.with_suffix(p.suffix+'.json')
    header={} if rng is None else {'Range':'bytes=%d-%d'%rng}
    for trial in range(4):
        try:
            if not side.exists():
                with req.urlopen(req.Request(BASE+obj,headers=header),timeout=30) as r:
                    date=email.utils.parsedate_to_datetime(r.headers['Last-Modified'])
                    assert stamp(date)==modified
                    if rng is not None:
                        assert r.status==206 and r.headers['Content-Range'].startswith('bytes %d-%d/'%rng)
                    data=r.read(1800000)
                    if rng is not None:
                        assert data.startswith(b'GRIB') and data.endswith(b'7777') and len(data)==rng[1]-rng[0]+1==int.from_bytes(data[8:16],'big')
                    assert len(data)<1800000
                    p.write_bytes(data)
                    meta=dict(object=obj,file=p.name,modified=modified,range=header.get('Range',''),sha256=hashlib.sha256(data).hexdigest(),size=len(data))
                    side.write_text(json.dumps(meta),'utf8')
            rec=json.loads(side.read_text('utf8'))
            assert rec['modified']==modified and rec['object']==obj and rec['sha256']==hashlib.sha256(p.read_bytes()).hexdigest() and rec['range']==header.get('Range','')
            return rec
        except Exception:
            if trial==3:raise
            time.sleep(1+trial)
def download(r):
    file=r['object']
    f=int(r['lead_h']);cycle=parse(r['cycle_utc'])
    name=cycle.strftime('%Y%m%d%H')+f'_{f:03d}'
    idx=get(name+'.idx',file+'.idx',r['index_last_modified_utc'])
    lines=(C/idx['file']).read_text().splitlines()
    assert all(t.split(':')[2]=='d='+cycle.strftime('%Y%m%d%H') for t in lines)
    out=[idx]
    for variable in ['TMP','APCP']:
        hits=[]
        for i,line in enumerate(lines[:-1]):
            terms=line.split(':')
            if variable=='TMP' and f':TMP:2 m above ground:{f} hour fcst:' in line:
                hits.append((f,i))
            if variable=='APCP' and ':APCP:surface:' in line:
                step=re.fullmatch(r'(\d+)-(\d+) hour acc fcst',terms[5])
                if step and int(step[2])==f:hits.append((int(step[1]),i))
        assert hits,(file,variable)
        start,index=max(hits)
        a,b=int(lines[index].split(':')[1]),int(lines[index+1].split(':')[1])-1
        rec=get(name+'_'+variable+'.grib2',file,r['last_modified_utc'],(a,b))
        rec.update(lead_h=f,start_h=start,variable=variable,index_entry=lines[index])
        out.append(rec)
    return out
def gdal(exe,args,stdin=None):
    return subprocess.run([str(Q/'bin'/(exe+'.exe')),*args],text=True,encoding='utf8',capture_output=True,env=env,input=stdin,check=True,creationflags=0x08000000).stdout
def single(example):
    issue=parse(example['issue_utc']);cyc=parse(example['cycle_utc'])
    assert issue.hour==5 and issue.month==3 and 25<=issue.day<=31
    first=int(example['first_file']);last=int(example['last_file'])
    selected=[x for x in read(O/'S3_object_times.csv') if x['cycle_utc']==example['cycle_utc'] and first<=int(x['lead_h'])<=last]
    assert len(selected)==13 and all(parse(x['proxy_ready_utc'])<=issue for x in selected)
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        manifest=sum(pool.map(download,selected),[])
    print('downloaded',len(manifest),flush=True)
    stations=read(W/'reextract/confirmed_coordinates.csv')
    loc=[(round(float(x['longitude'])*4)/4,round(float(x['latitude'])*4)/4) for x in stations]
    assert len(loc)==8
    points=''.join(f'{x} {y}\n' for x,y in loc)
    obs={};low={}
    for entry in manifest:
        if not entry.get('variable'):continue
        path=str(C/entry['file']);k=entry['variable'];f=entry['lead_h']
        info=json.loads(gdal('gdalinfo',['-json',path]))
        meta=info['bands'][0]['metadata']['']
        elem='TMP' if k=='TMP' else f"APCP{f-entry['start_h']:02d}"
        assert info['size']==[1440,721] and meta['GRIB_ELEMENT']==elem,meta
        assert int(meta['GRIB_FORECAST_SECONDS'])==3600*entry['start_h']
        assert int(meta['GRIB_REF_TIME'].split()[0])==int(cyc.timestamp()) and int(meta['GRIB_VALID_TIME'].split()[0])==int((cyc+f*H).timestamp()),meta
        unit=meta['GRIB_UNIT']
        entry['unit']=unit
        x=[float(a) for a in gdal('gdallocationinfo',['-valonly','-geoloc',path],points).splitlines()]
        assert len(x)==8 and all(math.isfinite(z) for z in x)
        if k=='TMP':assert unit=='[C]',meta
        if k=='APCP':
            assert 'kg' in unit and 'm' in unit and all(z>=0 for z in x),meta
            low[f]=entry['start_h']
        obs[k,f]=x
    rows=[]
    for f in range(first+1,last+1):
        assert low[f] in (f-1,low[f-1])
        for i,st in enumerate(stations):
            tp=obs['APCP',f][i]-(0. if low[f]==f-1 else obs['APCP',f-1][i])
            rows.append(dict(station=st['station'],grid_lon=loc[i][0],grid_lat=loc[i][1],cycle_utc=stamp(cyc),issue_utc=stamp(issue),proxy_ready_utc=example['proxy_ready_utc'],h=f-first,valid_utc=stamp(cyc+f*H),forecast_step_h=f,T2m_C_end=round(obs['TMP',f][i],4),total_precip_mm_raw_diff=round(tp,6),negative_increment=int(tp < -1e-6),accumulation_start_h=low[f]))
    assert len(rows)==96 and len({x['valid_utc'] for x in rows})==12
    print('verified',len(rows),'distinct cells',len(set(loc)),'negative differences',sum(r['negative_increment'] for r in rows))
    return rows,manifest
def main():
    examples=[x for x in read(O/'Pilot_origins.csv') if x['common']=='1' and x['min_age_h']=='6' and x['matched']=='1' and x['issue_EST'].endswith('T00:00:00')]
    assert len(examples)==7
    out=[];sources=[]
    for e in examples:
        rows,manifest=single(e)
        out.extend(rows);sources.extend(manifest)
    assert len(out)==672
    table('Daily_12h.csv',out)
    table('GRIB_ranges.csv',sources)
    table('Example_12h.csv',out[:96])
if __name__=='__main__':main()

