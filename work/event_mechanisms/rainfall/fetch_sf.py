"""Anonymous HTTP Range sampling of pinned Névé standard ERA5-Land sf. Single-threaded."""
import sys,os,json,time,tempfile,hashlib,calendar,urllib.request,urllib.error
sys.dont_write_bytecode=True
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','RAYON_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
D=Path(__file__).resolve().parent
W=D.parent.parent
import numpy as np
from neve.cloudpack import CloudPack
REV='48cfa23d27d71a2e274785c7ffcd8feb9254e175'
REPO='pgodlews/neve-era5-land'
CAT=f'https://huggingface.co/api/datasets/{REPO}/tree/{REV}/standard/sf?limit=1000'
LOCAL=D/'sf_catalog.json'
SUB=D/'months'
SUB.mkdir(exist_ok=True)
if not LOCAL.exists():
    with urllib.request.urlopen(CAT,timeout=60) as r: LOCAL.write_bytes(r.read(400000))
FILES={x['path'][-12:-5]:x for x in json.loads(LOCAL.read_bytes())}

def partial(url,a,b,n):
    assert 0<=a<b<=n and b-a<9_000_000
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'Range':f'bytes={a}-{b-1}'}),timeout=55) as r:
                assert r.status==206 and r.headers['Content-Range']==f'bytes {a}-{b-1}/{n}'
                x=r.read(b-a+1)
                assert len(x)==b-a
                return x
        except (OSError,TimeoutError) as ex:
            if attempt==3:raise
            wait=int(ex.headers.get('Retry-After',180)) if getattr(ex,'code',0)==429 else 2**(attempt+1)
            print('retry',str(ex)[:60],wait,flush=True)
            time.sleep(wait)

def fetch(k,low_volume=False):
    file=SUB/f'sf_{k}.npz'
    if file.exists() and file.with_suffix('.json').exists():
        return json.loads(file.with_suffix('.json').read_bytes())['downloaded_bytes']
    item=FILES[k]
    n=item['size'];url=f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/'+item['path']
    shape=(calendar.monthrange(*map(int,k.split('-')))[1]*24,1801,3600)
    requests=[]
    def take(a,b):
        if b<=a:return
        blob=partial(url,a,b,n)
        with path.open('r+b') as f:
            f.seek(a);f.write(blob)
        requests.append([a,b])
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        path=Path(tmp)/'source.nvpk'
        with path.open('wb') as f:f.truncate(n)
        header=min(1120000,n);take(0,header)
        with CloudPack(str(path),backend='rust') as pack:
            assert pack.shape==shape and tuple(pack.chunks)==(24,96,96)
            att,bound=pack.attrs,pack.bound
            assert att['var']=='sf' and att['units']=='m' and att['profile']=='standard'
            assert (att['year'],att['month'])==tuple(map(int,k.split('-')))
            assert att['grid_orientation']=='lat:+90..-90,lon:0..359.9'
            assert 'hourly increment' in att['long_name'] and att['source_provider']=='ecmwf-arco'
            assert abs(bound['eb']-.00010)<1e-10
            index=pack.index[:,4,29].copy()
            origin=pack.data0
        ranges=[]
        for band in ['base','detail']:
            offsets=index[band+'_offset']+origin
            lens=index[band+'_length']
            if band=='base' and low_volume:
                # Further reduce transferred bytes for a small group of remaining months.
                for start in range(0,len(lens),2):
                    sl=slice(start,start+2)
                    use=lens[sl]>0
                    if use.any():
                        ranges.append((max(int(offsets[sl][use].min()),header),int((offsets[sl]+lens[sl])[use].max())))
                continue
            if (lens>0).any():
                ranges.append((max(int(offsets[lens>0].min()),header),int((offsets+lens)[lens>0].max())))
        for a,b in ranges:take(a,b)
        with CloudPack(str(path),backend='rust') as pack:
            z=pack.read((slice(None),slice(461,468),slice(2799,2807)),threads=1)
        assert z.shape==(shape[0],7,8) and np.isfinite(z).all() and z.min()>=0
        ts=np.datetime64(k+'-01T00','h')+np.arange(shape[0])
        rec=dict(month=k,url=url,file_sha256_catalog=item['lfs']['oid'],total_source_bytes=n,
                 ranges_excl_end=requests,downloaded_bytes=sum(b-a for a,b in requests),attrs=att,
                 bound=bound,decoded_sha256=hashlib.sha256(z.tobytes()).hexdigest())
        file.with_suffix('.json').write_text(json.dumps(rec,indent=2),encoding='utf8')
        local=Path(tmp)/'out.npz'
        np.savez_compressed(local,sf_m=z,time=ts,lat=np.arange(439,432,-1)/10,lon=np.arange(-801,-793)/10)
        local.replace(file)
        print('ok',k,rec['downloaded_bytes'],float(z.max()),flush=True)
        return rec['downloaded_bytes']

if __name__=='__main__':
    months=sorted(k for k in FILES if '2015-03'<=k<='2021-04')
    assert len(months)==74
    # Retrieve the rolling test range first. The final April includes the first UTC hours of April 1.
    months.sort(key=lambda k:(k<'2017-03',k))
    nbytes=0
    for k in (sys.argv[1:] or months):
        nbytes+=fetch(k,low_volume=nbytes>=420_000_000)
    print('validated payload bytes',nbytes,flush=True)
