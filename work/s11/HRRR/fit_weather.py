from sample import *
import time,sys,warnings
from pathlib import Path
Z=np.load('locked.npz')
X=Z['X'];Y=Z['raw'];TIME=Z['time'];T=pd.DatetimeIndex(TIME)
W=[None,Z['W6'],Z['W12']]
A=np.array([1.,10.,100.,1000.,10000.]);D=Path('pred');D.mkdir(exist_ok=True)
def target(s,j):
 return Y[s[:,None]+np.arange(12),j]
def indices(j):
 return [Z[p+str(i)] for p,i in [('fit',j),('val',j),('test',8)]]
def wet(j,h,I,v):
 assert h>=1 and v in [1,2]
 zz=[W[v][s,:h,j,:].reshape(len(s),-1).astype('float64') for s in I]
 assert all(np.isfinite(q).all() for q in zz)
 mu=zz[0].mean(0);sd=zz[0].std(0)
 return [(q-mu)/np.where(sd>1.e-8,sd,1.) for q in zz]
def hist(I):return [np.ascontiguousarray(X[s[:,None]+np.arange(-48,0)].reshape(len(s),-1)) for s in I]
def xgb_model(j):
 from xgboost import XGBRegressor
 I=indices(j);xx=hist(I);i=3*j;mu=Z['mu'][i];sd=Z['sd'][i]
 y=[((target(s,j)[:,-1]-mu)/sd).astype('float32') for s in I[:2]]
 path=D/f'Trees_{j}.npz'
 if path.exists():raise FileExistsError('Use a clean output folder for the XGBoost fits.')
 preds=[];rec=[]
 for v in range(3):
  temp=time.time()
  ds=xx if not v else [np.column_stack((x,m.astype('float32'))) for x,m in zip(xx,wet(j,12,I,v))]
  model=XGBRegressor(objective="reg:squarederror",eval_metric="mae",n_estimators=300,max_depth=6,learning_rate=.05,subsample=1.,colsample_bytree=1.,reg_lambda=1.,tree_method="hist",device=os.getenv("XGB_DEVICE","cuda"),n_jobs=3,random_state=42,early_stopping_rounds=30)
  model.fit(ds[0],y[0],eval_set=[(ds[1],y[1])],verbose=False)
  bst=model.get_booster();device=json.loads(bst.save_config())['learner']['generic_param']['device']
  if os.getenv("XGB_DEVICE","cuda")=='cuda':assert device.startswith("cuda")
  pred=model.predict(ds[2]).astype(float)*sd+mu
  assert np.isfinite(pred).all()
  preds.append(pred[:,None,None]);rec.append((model.best_iteration+1,float(model.best_score)*sd))
  print('fit',j,v,len(I[0]),device,model.best_iteration+1,round(time.time()-temp,1),flush=True)
 np.savez(path,s=I[2],pred=preds,selection=rec)
def ridge(j):
 # Use a spectral decomposition of the history cross-product. Schur complements give exact augmented solutions for each lead and penalty.
 I=indices(j);xx=hist(I);ref=xx[0].mean(0,dtype='float64')
 X0,X1,X2=(x.astype(float)-ref for x in xx)
 b0,b1,b2=[Y[s-1,j,None] for s in I]
 yt=target(I[0],j)-b0;m=yt.mean(0);yt-=m
 yval=target(I[1],j)-b1-m
 cross=X0.T@X0;lam,U=np.linalg.eigh(cross)
 C=X0.T@yt
 H=U.T@C
 output=np.zeros((3,len(I[2]),12,1));params=np.zeros((3,12,2))
 for v in range(3):
  best=np.full(12,np.inf)
  if v:
   zz=wet(j,12,I,v);z0,z1,z2=zz;G=U.T@(X0.T@z0);R=z0.T@z0;K=z0.T@yt
  for alpha in A:
   den=1./(lam[:,None]+alpha)
   U0=U@(H*den)
   vh=X1@U0;th=X2@U0
   if v:
    sf=U@(G*den);sm=R+alpha*np.eye(24)-G.T@(den*G);rhs=K-G.T@(den*H)
    coeff=np.zeros((24,12))
    for h in range(1,13):
     a=2*h
     coeff[:a,h-1]=np.linalg.solve(sm[:a,:a],rhs[:a,h-1])
    vh+=(z1-X1@sf)@coeff;th+=(z2-X2@sf)@coeff
    if alpha==100 and j==0:
     # Test the accelerated solver against a direct calculation for three independent leads.
     for h in [1,5,12]:
      aa=np.column_stack((X0,z0[:,:2*h]));ab=np.column_stack((X1,z1[:,:2*h]))
      direct=ab@np.linalg.solve(aa.T@aa+np.eye(aa.shape[1])*alpha,aa.T@yt[:,h-1])
      assert np.allclose(direct,vh[:,h-1],rtol=1e-7,atol=1e-6)
   err=np.abs(vh-yval).mean(0);keep=err<best
   best[keep]=err[keep]
   output[v,:,:,0][:,keep]=(th+b2+m)[:,keep]
   params[v,keep,0]=alpha;params[v,keep,1]=err[keep]
 assert np.isfinite(output).all() and (params[:,:,0]>0).all()
 np.savez(D/f'Ridge_{j}.npz',s=I[2],pred=output,selection=params)
def cal(j):
 # Use out-of-year predictions only. Restrict to within-year sequences and verify all parent timestamps and targets.
 full=indices(j)
 I=[s[(T[s].month!=3)|(T[s].day!=31)|(T[s].hour<=12)] for s in full]
 assert np.array_equal(I[2],full[2])
 output=np.zeros((3,len(I[2]),12,len(seeds)));params=np.zeros((3,12,len(seeds),2))
 for k,seed in enumerate(seeds):
  prev=np.full((len(Y),12),np.nan)
  for y in [2018,2019,2020]:
   file=work/f'day3/runs/y{y}/{seed}/predictions/test'/sites[j]/'CNN_GRU.npz'
   p=np.load(file);s=p['starts'];assert np.array_equal(TIME[s],p['issue_time'])
   assert np.all(p['target_times']==TIME[s,None]+np.arange(1,13)*np.timedelta64(1,'h'))
   assert (TIME[s[0]]>=np.datetime64(f'{y}-04-01')) and (TIME[s[-1]+11]<np.datetime64(f'{y+1}-04-01'))
   assert np.allclose(target(s,j),p['actual'],rtol=1e-8) and np.allclose(p['last_chloride'].reshape(-1),Y[s-1,j])
   assert np.isnan(prev[s]).all();prev[s]=p['prediction']
  assert all(np.isfinite(prev[s]).all() for s in I)
  for h in range(1,13):
   b=[prev[s,h-1] for s in I];yy=[Y[s+h-1,j]-bb for bb,s in zip(b,I[:2])]
   base=[np.column_stack((bb,Y[s-1,j])) for bb,s in zip(b,I)]
   mu=base[0].mean(0);sd=base[0].std(0);base=[(x-mu)/sd for x in base]
   for v in range(3):
    x,y,z=base if not v else [np.column_stack((aa,bb)) for aa,bb in zip(base,wet(j,h,I,v))]
    m=yy[0].mean();G=x.T@x;g=x.T@(yy[0]-m)
    beta=np.column_stack([np.linalg.solve(G+a*np.eye(len(g)),g) for a in A])
    mae=np.abs(y@beta+m-yy[1][:,None]).mean(0);best=mae.argmin()
    output[v,:,h-1,k]=b[2]+m+z@beta[:,best];params[v,h-1,k]=A[best],mae[best]
 assert np.isfinite(output).all()
 np.savez(D/f'Cal_{j}.npz',s=I[2],pred=output,selection=params,ntrain=len(I[0]),nval=len(I[1]))
if __name__=='__main__':
 start=time.time()
 for name in sys.argv[1:]:
  for j in range(8):
   {'Trees':xgb_model,'Ridge':ridge,'Cal':cal}[name](j)
   print(name,j,round(time.time()-start,1),flush=True)
