"""Exact empirical group Shapley values, full-precision decoded units, no gradient approximation."""
from spec import *
import numpy as np,pandas as pd,itertools,math,time
from benchmark import timeline

import model_adapters as arch
Z=A/'shap';Z.mkdir(exist_ok=True)
G=['local_Cl','peer_Cl','air_temperature','discharge']
K=192;M=32
def selected(d,f):
 rng=np.random.default_rng(716200+FOLDS.index(f))
 def choose(ids,n):
  edges=np.linspace(0,len(ids),n+1,dtype=int)
  return ids[rng.integers(edges[:-1],edges[1:])]
 bg=np.stack([choose(k,M//2) for k in np.array_split(d.common_starts('train'),2)])
 # Each half of the chronological background is split evenly across the two sensitivity sets.
 bg=bg.ravel()
 test=choose(d.common_starts('test'),K)
 assert len(np.unique(bg))==M and len(np.unique(test))==K
 assert bg[-1]+11<d.bounds['validation'][0] and test[0]>=d.bounds['test'][0]
 assert len(d.common_starts('test'))==E['design'][f]['test_common']
 return bg,test
def weights():
 L=np.zeros((16,4))
 for i in range(4):
  for k in range(16):
   if k&(1<<i):continue
   r=bin(k).count('1');w=math.factorial(r)*math.factorial(3-r)/24
   L[k,i]-=w;L[k|(1<<i),i]+=w
 return L
def shapley(array):return np.einsum('nkh,kg->nhg',array,weights())
def verify(v,sv):
 errs=np.max(np.abs(v[:,-1]-v[:,0]-sv.sum(axis=-1)))
 assert np.isfinite(v).all() and errs<1.e-7
 return float(errs)
def matrices(f):
 p=rd(run(f,42)/'plan.json')
 d=timeline(p,SITES[0],True,expected=E['design'][f]['prefix_hash'])
 bg,u=selected(d,f);ix=np.r_[bg,u][:,None]+np.arange(-48,0)
 x=d.cnn[ix]; assert x.shape==(M+K,48,24)
 return d,u,bg,x
def single(f,s,st,d,u,bg,x,model,infer):
 started=time.monotonic()
 r=run(f,s);i=SITES.index(st);j=i*3
 a=verify_receipt(r,'test',NET,st,s)
 assert a['prefix_hash']==d.training_hash and d.targets[st]==j
 assert sha(r/'plan.json')==E['hashes'][f'{f}/{s}']
 path=r/'models'/st/NET/'cnn.weights.h5'
 assert sha(path)==a['weights'][path.relative_to(r).as_posix()]
 model.load_weights(str(path))
 with np.load(r/a['predictions']) as v:
  row=np.searchsorted(v['starts'],u)
  assert np.array_equal(v['starts'][row],u)
  pred=v['prediction'][row];y=v['actual'][row]
 np.testing.assert_allclose(y,d.raw[u[:,None]+np.arange(12),j],atol=1e-9)
 B=x[:M];X=x[M:]
 def forward(z):
  out=[]
  for start in range(0,len(z),512):
   z1=z[start:start+512]
   v=z1[:,-1,j,None]
   delta=infer(z1,v).numpy()
   out.append(d.transforms.decode(delta,j,last_scaled=v))
  return np.concatenate(out,0)
 groups=np.tile(np.array([1,2,3]),8);groups[j]=0
 masks=(np.arange(16)[:,None]&(1<<groups[None,:]))!=0
 values=np.empty((2,K,16,12));reliance=np.zeros((K,4,12))
 bgpred=forward(B)
 values[0,:,0]=bgpred[::2].mean(0)
 values[1,:,0]=bgpred[1::2].mean(0)
 fx=forward(X)
 dev=float(np.max(abs(fx-pred)));np.testing.assert_allclose(fx,pred,atol=5e-4,rtol=2e-5)
 values[:,:,15]=fx
 for k in range(1,15):
  for begin in range(0,K,16):
   z=np.where(masks[k],X[begin:begin+16,None,:,:],B[None,:,:,:])
   q=forward(z.reshape(-1,48,24)).reshape(-1,M,12)
   values[0,begin:begin+16,k]=q[:,0::2].mean(1)
   values[1,begin:begin+16,k]=q[:,1::2].mean(1)
   if k in (14,13,11,7):
    idx=[14,13,11,7].index(k)
    reliance[begin:begin+16,idx]=np.abs(q-y[begin:begin+16,None,:]).mean(1)-np.abs(fx-y)[begin:begin+16]
 v=values.mean(0);phi=shapley(v);err=verify(v,phi)
 # Replacing local Cl also replaces the duplicated most-recent value and the residual anchor.
 pre=d.raw[u-1,j];bpre=d.raw[bg-1,j]
 delta=phi.copy();delta[:,:,0]-=pre[:,None]-bpre.mean()
 err_delta=float(np.max(abs(delta.sum(2)+bgpred.mean(0)-bpre.mean()-(fx-pre[:,None]))))
 assert err_delta<1.e-7
 # Reference curve for history dynamics is a constant sequence at each channel's endpoint.
 flat=np.empty_like(v)
 for k in range(15):flat[:,k]=forward(np.where(masks[k],X,X[:,-1:,:]))
 flat[:,15]=fx
 dyn=shapley(flat);err_dyn=verify(flat,dyn)
 idx=u[:,None]+np.arange(-48,0)
 observed=d.obs[idx]
 item=dict(station=st,fold=f,seed=s,origins=u,issue_time=d.t[u-1],background=bg,bg_last=bpre,background_time=d.t[bg-1],last=pre,
  prediction=fx,actual=y,baselines=bgpred,coalition_halves=values,concentration=phi,change=delta,flat=flat,dynamics=dyn,
  replacement_dMAE=reliance.transpose(0,2,1),groups=np.array(G),group_observed=np.stack([observed[:,:,groups==k].mean((1,2)) for k in range(4)],1),
  latest_observed=np.stack([observed[:,-1,groups==k].mean(1) for k in range(4)],1))
 dst=Z/f/str(s);dst.mkdir(exist_ok=True,parents=True)
 file=dst/(st+'.npz');temp=dst/(st+'.temp.npz')
 np.savez_compressed(temp,**item);temp.replace(file)
 info=dict(fold=f,seed=s,station=st,weight_hash=sha(path),output_hash=sha(file),script_hash=sha(Path(__file__)),training_hash=d.training_hash,seconds=round(time.monotonic()-started,3),
           sample=K,bg=M,prediction_max_abs_diff=dev,efficiency_err=err,delta_err=err_delta,dynamics_err=err_dyn)
 put(file.with_suffix('.json'),info)
 print(dt.datetime.now(),f,s,st,round(info['seconds'],1),dev,err,flush=True)
def main():
 import tensorflow as tf
 tf.config.set_visible_devices([],'GPU')
 tf.config.threading.set_inter_op_parallelism_threads(1)
 tf.config.threading.set_intra_op_parallelism_threads(2)
 cfg=rd(OLD/'plan.json');guard(cfg)
 ref=Path(cfg['reference'])
 model=arch.cnn(ref,24,seed=42,equal_loss=True)
 @tf.function(input_signature=[tf.TensorSpec([None,48,24],tf.float32),tf.TensorSpec([None,1],tf.float32)])
 def infer(z,v):
  return model(dict(sequence=z,last_scaled=v,future_weather=tf.zeros([tf.shape(z)[0],12,24],tf.float32)),training=False)
 for f in FOLDS:
  d,u,bg,x=matrices(f)
  for s in SEEDS:
   for st in SITES:
    rec=Z/f/str(s)/(st+'.json')
    if rec.exists():
     a=rd(rec)
     assert sha(rec.with_suffix('.npz'))==a['output_hash'] and a['script_hash']==sha(Path(__file__))
     continue
    single(f,s,st,d,u,bg,x,model,infer)
 print('ALL EXPLANATIONS VERIFIED',flush=True)
if __name__=='__main__':main()
