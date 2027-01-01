from fetch import *
import pandas as pd
def decode(c,v):
 idx=vlist.index(v);b=c.strftime('%Y%m%d%H')+str(idx)
 def local(name,key,dtype):
  path=cache/name
  if not path.exists():raise FileNotFoundError(b)
  r=json.loads(path.with_suffix('.meta').read_text())
  assert r['key']==c.strftime('sfc/%Y%m%d/%Y%m%d_%Hz_fcst.zarr/')+v+'/'+key
  data=path.read_bytes();assert r['sha']==hashlib.sha256(data).hexdigest()
  return np.frombuffer(blosc.decompress(data),dtype),r
 ts,tmeta=local(b+'h','time/0','<f8')
 expected=(c-dt.datetime(1970,1,1)).total_seconds()/3600+np.arange(1,len(ts)+1)
 if len(ts) not in [36,48] or not np.array_equal(ts,expected):raise ValueError('time_axis')
 a,rec=local(b,v+'/0.5.9','<f2')
 a=a.reshape((len(ts),150,150))[:35,yy,xx].astype('float64')
 if not np.isfinite(a).all() or not ((a.min()>=0 and a.max()<220) if idx else (a.min()>200 and a.max()<340)):raise ValueError('value_range')
 if not idx:a-=273.15
 rec.update(time_sha=tmeta['sha'],time_key=tmeta['key'],n=len(ts),cycle=c,field=idx)
 return a,rec
def extract(c):
 ref=dict(cycle=c)
 try:
  vals,recs=zip(*(decode(c,v) for v in vlist))
  return dict(ref,reason='valid'),np.stack(vals,-1),recs
 except FileNotFoundError as e:return dict(ref,reason='missing_file'),None,[]
 except ValueError as e:return dict(ref,reason=str(e)),None,[]
if __name__=='__main__':
 sites=locs(); yy=np.array([int(s['y'])%150 for s in sites]);xx=np.array([int(s['x'])%150 for s in sites])
 clist=cycles()
 with cf.ThreadPoolExecutor(6) as p: allrows=list(p.map(extract,clist))
 rec=pd.DataFrame([r[0] for r in allrows]);rec.to_csv('cycle_qa.csv',index=False)
 print(rec['reason'].value_counts())
 print(rec[(rec.reason!='valid')&(rec.reason!='missing_file')].head(12))
 if not any(r[1] is not None for r in allrows):raise RuntimeError('No usable HRRR cycles. Inspect cycle_qa.csv.')
 pd.DataFrame([m for r in allrows for m in r[2]]).to_csv('weather_manifest.csv',index=False)
 idx=[c for c,row in zip(clist,allrows) if row[1] is not None]
 values=np.stack([r[1] for r in allrows if r[1] is not None])
 np.savez_compressed('weather.npz',cycles=np.array(idx,'datetime64[h]'),values=values,sites=np.array([r['station'] for r in sites]))
 print(values.shape,values[:,:,:,0].min(),values[:,:,:,0].max(),values[:,:,:,1].max())
