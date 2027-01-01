"""Read-only Day 3 checkpoint replay and paired missing-input simulation, protocol 1.0."""
import os,sys,time,hashlib,json,datetime,traceback,gc
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='-1',CAUSAL_DEVICE='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='1',NUMEXPR_NUM_THREADS='1',TF_CPP_MIN_LOG_LEVEL='2')
sys.dont_write_bytecode=True
A=Path(__file__).resolve().parent
W=A.parents[1]
O=W.parent/'outputs/Day5_Supplementary/Imputation'
D=W/'day3'
sys.path.insert(0,str(W/'causal_model'))
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def put(p,data):
 q=p.with_suffix('.part')
 q.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
 for i in range(30):
  try:q.replace(p);return
  except PermissionError:time.sleep(.2)
 raise IOError('Failed to replace '+p.name)
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
t0=time.monotonic()
lockhash=digest(A/'protocol.json')

P=read(A/'protocol.json')
E=read(D/'experiment.json')
sites=E['stations'];years=P['years'];seeds=P['seeds'];R=P['mask_replicates']
assert seeds==[42,43,45] and len(sites)==8 and R==3
N=len(years)*len(seeds)*len(sites)
script_hash=digest(A/'run.py')
expected=[None]*len(years)
def emit(phase,n=0,item='',eta=None,**args):
 info=dict(phase=phase,completed=n,total=N,unit='station x fold x seed per phase',ETA=eta,last_update=now(),item=item,pid=os.getpid(),elapsed_s=int(time.monotonic()-t0),**args)
 put(A/'status.json',info)
 print(info['last_update'],phase,n,'/',N,item,eta or '',flush=True)
def prepare(f):
 cfg=D/'runs'/f/'42'/'plan.json'
 assert digest(cfg)==E['hashes'][f+'/42']
 p=read(cfg)
 d=timeline(p,sites[0],True,expected=E['design'][f]['prefix_hash'])
 u=d.common_starts('test')
 assert len(u)==E['design'][f]['test_common']
 i=u[:,None]+np.arange(-48,0)
 u=u[d.obs[i].all((1,2))]
 assert len(u)>0 and np.all(np.diff(u)>0)
 k=years.index(f)
 if expected[k] is None:expected[k]=len(u)
 assert len(u)==expected[k]
 ts=d.t-np.timedelta64(1,'h')
 assert np.all(ts[u]==d.t[u-1])
 assert np.all(d.raw[u[:,None]+np.arange(12),::3]>0)
 assert np.array_equal(d.cnn[u-1],d.cnn[u[:,None]+np.arange(-48,0)][:,-1])
 return d,u,ts
def select(f,s,site,d,u):
 root=D/'runs'/f/str(s)
 plan=root/'plan.json'
 assert digest(plan)==E['hashes'][f'{f}/{s}']
 p=read(plan)
 assert p['seed']==s and p['channels']=='full' and p['equal_loss'] and not p['smoke']
 assert p['feature_hash']==E['source_sha256'] and p['station_names']==sites
 rc=site+'__CNN_GRU.json'
 a=read(root/'receipts/test'/rc)
 b=read(root/'receipts/fit'/rc)
 assert a['station']==site and a['seed']==s and a['phase']=='test' and not a['smoke'] and a['name']=='CNN_GRU'
 assert a['weights']==b['weights'] and a['prefix_hash']==d.training_hash==b['prefix_hash']
 w=root/'models'/site/'CNN_GRU'/'cnn.weights.h5'
 h=digest(w)
 assert h==a['weights'][w.relative_to(root).as_posix()]
 pred=root/a['predictions']
 assert digest(pred)==a['prediction_hash']
 j=d.targets[site]
 assert j==sites.index(site)*3
 with np.load(pred) as v:
  row=np.searchsorted(v['starts'],u)
  assert np.array_equal(v['starts'][row],u)
  fx=v['prediction'][row];y=v['actual'][row]
 assert np.allclose(y,d.raw[u[:,None]+np.arange(12),j],rtol=0,atol=1e-9)
 model.load_weights(str(w))
 return j,fx,y,dict(fold=f,seed=s,station=site,n=len(u),weight_sha256=h,forecast_sha256=a['prediction_hash'],training_hash=d.training_hash)
def forecast(x,j,d):
 out=[]
 for b in range(0,len(x),512):
  z=x[b:b+512];v=z[:,-1,j,None]
  pred=infer(z,v).numpy()
  out.append(d.transforms.decode(pred,j,last_scaled=v))
 z=np.concatenate(out)
 assert np.isfinite(z).all()
 return z
def mask_inputs(f,d,u,ts):
 ntr=E['design'][f]['train_hours']
 assert ntr==d.bounds['train'][1]
 months=pd.DatetimeIndex(ts).month.to_numpy()
 cold=(months>=11)|(months<=4)
 tr=np.arange(48,ntr+1)
 holes=np.r_[0,(~d.obs).sum(1).cumsum()]
 donors=tr[d.obs[tr-1,::3].all(1)&(holes[tr]>holes[tr-48])]
 assert donors.max()<=ntr
 tr_cold=cold[:ntr]
 T=d.transforms
 med=(T.ml_median*T.scale+T.offset).astype('float32')
 raw=d.raw[:ntr].copy()
 raw[:,T.logged]=np.log1p(raw[:,T.logged])
 sm=np.stack([np.nanmedian(raw[tr_cold==c],axis=0) for c in [False,True]])
 fallback=~np.isfinite(sm)
 sm=np.where(fallback,T.ml_median,sm)
 sm=(sm*T.scale+T.offset).astype('float32')
 I=u[:,None]+np.arange(-48,0)
 X=d.cnn[I]
 assert d.obs[I].all() and not np.any(I>=u[:,None])
 out=[];qa=[]
 for rep in range(1,R+1):
  rng=np.random.default_rng([20261229,int(f[1:]),rep]);v=np.empty_like(u)
  for c in [False,True]:
   take=cold[u]==c;pool=donors[cold[donors]==c]
   v[take]=rng.choice(pool,size=int(take.sum()),replace=True)
  assert np.all(cold[v]==cold[u])
  donor_ids=v[:,None]+np.arange(-48,0)
  assert np.max(donor_ids)<ntr and np.min(donor_ids)>=0
  m=~d.obs[donor_ids]
  assert m.any((1,2)).all() and not m[:,-1,::3].any()
  ix=np.arange(48,dtype='int16')[None,:,None]
  last=np.maximum.accumulate(np.where(m,-1,ix),axis=1)
  assert np.all(last<=ix) and not (m&(last>=ix)).any()
  X0=np.where(m,med,X)
  X1=np.where(last<0,med,np.take_along_axis(X,np.maximum(last,0),axis=1))
  w=cold[I].astype('int8')
  X2=np.where(m,sm[w],X)
  for z in (X0,X1,X2):
   assert np.all(np.isfinite(z)) and np.array_equal(z[:,-1,::3],X[:,-1,::3])
   assert np.array_equal(z[~m],X[~m])
  # Independent checks on the transformed-space median and forward-fill implementation.
  sample=np.linspace(0,len(u)-1,12,dtype=int)
  raw_mask=np.where(m[sample],np.nan,d.raw[I[sample]])
  assert np.array_equal(T.encode(raw_mask.reshape(-1,24))[1].reshape(raw_mask.shape),X0[sample])
  prev=np.broadcast_to(med,(len(sample),24))
  for t in range(48):
   prev=np.where(m[sample,t],prev,X[sample,t])
   assert np.array_equal(prev,X1[sample,t])
  out.append([X0,X1,X2])
  for c in [False,True]:
   q=cold[u]==c;sub=m[q]
   counts=sub.sum((1,2))
   qa.append(dict(fold=f,mask=rep,issue_season='Nov_Apr' if c else 'May_Oct',histories=int(q.sum()),donor_pool=int((cold[donors]==c).sum()),unique_donors=int(len(np.unique(v[q]))),masked_cells=int(sub.sum()),cells=int(sub.size),missing_pct=float(100*sub.mean()),p50_masked=float(np.median(counts)),p95_masked=float(np.quantile(counts,.95)),any_whole_channel=int(sub.all(1).any(1).sum()),missing_Cl=int(sub[:,:,::3].sum()),missing_Ta=int(sub[:,:,1::3].sum()),missing_Q=int(sub[:,:,2::3].sum()),forward_fallback_cells=int((last[q]<0).sum()),seasonal_fallback_cells=int((sub&fallback[w[q]]).sum()),anchor_violations=0,mask_sha256=hashlib.sha256(np.packbits(sub).tobytes()).hexdigest()))
 return out,qa
def run():
 global np,pd,timeline,model,infer
 emit('loading')
 import numpy as np,pandas as pd,tensorflow as tf,model_adapters
 from benchmark import timeline
 tf.config.set_visible_devices([],'GPU')
 tf.config.threading.set_inter_op_parallelism_threads(1)
 tf.config.threading.set_intra_op_parallelism_threads(2)
 assert not tf.config.get_visible_devices('GPU')
 cfg=read(D/'runs/y2017/42/plan.json')
 assert digest(Path(cfg['features']))==E['source_sha256']
 for p,h in cfg['code_hashes'].items():
  if Path(p).name in ['benchmark.py','causal_data.py','model_adapters.py','Original_CNN_GRU_Graph.py']:assert digest(Path(p))==h
 model=model_adapters.cnn(Path(cfg['reference']),24,seed=42,equal_loss=True)
 @tf.function(input_signature=[tf.TensorSpec([None,48,24],tf.float32),tf.TensorSpec([None,1],tf.float32)])
 def infer(x,v):
  return model(dict(sequence=x,last_scaled=v,future_weather=tf.zeros([tf.shape(x)[0],12,24],tf.float32)),training=False)
 assert model.count_params()==113478
 versions={'python':sys.version.split()[0],'numpy':np.__version__,'tensorflow':tf.__version__,'pandas':pd.__version__,'diagnostic_hash':digest(A/'diagnostic_plan.json'),'protocol_hash':lockhash,'runner_hash':script_hash,'source_hash':E['source_sha256'],'experiment_hash':digest(D/'experiment.json')}
 p=A/'locked_v2.json'
 if p.is_file():assert read(p)==versions
 else:put(p,versions)
 for phase in ['replay','masked']:
  t=time.monotonic();done=0;added=0
  summary=[];maskqa=[]
  for f in years:
   d,u,ts=prepare(f)
   if phase=='replay':
    X=d.cnn[u[:,None]+np.arange(-48,0)]
   else:
    assert read(A/'replay_passed.json')['verified']==N
    batch,qa=mask_inputs(f,d,u,ts)
    maskqa.extend(qa)
    put(A/(f+'_masks.json'),qa)
   for s in seeds:
    for site in sites:
     dst=A/'cells'/f/str(s)
     dst.mkdir(exist_ok=True,parents=True)
     rc=dst/(site+'_'+phase+'.json')
     ff=dst/(site+'.npz')
     if rc.exists():
      row=read(rc)
      if phase=='masked':assert digest(ff)==row['residual_sha256']
     else:
      j,fx,y,row=select(f,s,site,d,u)
      if phase=='replay':
       replay=forecast(X,j,d)
       np.testing.assert_allclose(replay,fx,atol=5e-4,rtol=2e-5)
       row.update(max_abs_diff_mg_L=float(abs(replay-fx).max()),mean_abs_diff_mg_L=float(abs(replay-fx).mean()),checked_values=int(fx.size))
      else:
       a=read(dst/(site+'_replay.json'))
       assert all(row[k]==a[k] for k in row)
       err=[fx-y]
       for rep in batch:
        for z in rep:err.append(forecast(z,j,d)-y)
       temp=ff.with_suffix('.part.npz')
       np.savez_compressed(temp,errors=np.stack(err),index=u-E['design'][f]['train_hours']-E['design'][f]['validation_hours'])
       temp.replace(ff)
       row.update(residual_sha256=digest(ff),evaluated=int(len(u)*R*3*12))
      put(rc,row)
      added+=1
     done+=1;summary.append(row)
     eta=round((N-done)*(time.monotonic()-t)/added) if added else None
     emit(phase,done,f+' '+str(s)+' '+site,eta,ETA_unit='seconds to end of current phase',new_cells=added)
   if phase=='replay':del X
   else:del batch
   del d
   gc.collect()
  assert done==N
  if phase=='replay':
   put(A/'replay_passed.json',dict(verified=N,time=now(),max_abs_diff_mg_L=max(x['max_abs_diff_mg_L'] for x in summary),checked_values=sum(x['checked_values'] for x in summary)))
  else:
   put(A/'inference_done.json',dict(verified=N,time=now(),masked_predictions=sum(x['evaluated'] for x in summary),runner=script_hash))
 emit('inference_done',N)
 if (A/'summary.py').exists():
  from summary import summarise
  summarise()
if __name__=='__main__':
 fp=open(A/'single.lock','a+b')
 if os.name=='nt':
  import msvcrt
  fp.seek(0);msvcrt.locking(fp.fileno(),msvcrt.LK_NBLCK,1)
 else:
  import fcntl
  fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:run()
 except BaseException as ex:
  emit('error',item=str(ex)[:300]);traceback.print_exc();sys.exit(1)
