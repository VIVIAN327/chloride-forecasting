from score import *
import sys,platform,datetime
import xgboost,blosc
import scipy
print('versions',platform.python_version(),np.__version__,pd.__version__,scipy.__version__,blosc.__version__,xgboost.__version__)
assert len(s)>0 and ok.all() and ok12.all(), 'Archive availability differs. Inspect hour_audit_local.csv.'
# independent date inventory and GRIB-clock slack
h=pd.read_csv('hour_audit_local.csv',low_memory=False)
h=h[h.common=='test'].reset_index(drop=True)
assert pd.to_datetime(h.issue_local).tolist()==list(t)
gr=pd.read_csv('GRIB_clock.csv')
m=gr.pivot(index='cycle_utc',columns='lead_h',values='object_modified_utc')
issued=pd.to_datetime(h.issue_local)+pd.Timedelta(hours=5)
checks=[]
for a in [6,12]:
 init=pd.to_datetime(h[f'cycle{a}_utc'])
 age=((issued-init)/pd.Timedelta(hours=1)).to_numpy().astype(int)
 assert age.min()>=a and age.max()<a+12 and (init.dt.hour.isin([0,12])).all()
 idx=m.index.get_indexer(init.dt.strftime('%Y-%m-%dT%H:%M:%S'))
 assert min(idx)>=0 and m.shape[1]==35
 keys=m.to_numpy()[idx[:,None],age[:,None]+np.arange(12)]
 maxstamp=pd.to_datetime(keys.max(axis=1),utc=True).tz_localize(None)
 mins=(issued-maxstamp)/pd.Timedelta(minutes=1)-15
 assert (mins>=0).all()
 checks.append(dict(rule=a,start=str(t[0]),end=str(t[-1]),n=len(t),first_cycle=str(init.min()),last_cycle=str(init.max()),cycles=int(init.nunique()),min_age=int(min(age)),max_age=int(max(age)),pass_with_15m=int((mins>=0).sum()),min_slack_minutes=mins.min(),latest_slack_minutes=mins.max(),hours_switched=(h.cycle6_utc!=h.cycle12_utc).sum()))
print(checks)
pd.DataFrame(checks).to_csv('clock_summary.csv',index=False)
# Scores and common target windows
R=pd.read_csv('paired_results.csv');sta=pd.read_csv('station_results.csv')
models=[]
for name,H,P in saved():
 models.append(name)
 assert P.shape==(3,len(s),len(H),8,9 if name=='Cal' else 1)
 truth=y[:,np.array(H)-1]
 for ix in range(3):
  for j in range(8):
   for l,lead in enumerate(H):
    vals=[np.mean(np.abs(P[ix,:,l,j,k]-truth[:,l,j])) for k in range(P.shape[-1])]
    row=sta[(sta.model==name)&(sta.station==sites[j])&(sta.age==[6,6,12][ix])&(sta.h==lead)].iloc[0]
    assert abs(np.mean(vals)-row['mae1' if ix else 'mae0'])<1.e-9
 for a in (6,12):
  for hh in H:
   q=R[(R.model==name)&(R.h==hh)&(R.group=='all')&(R.age==a)].iloc[0]
   e=sta[(sta.model==name)&(sta.h==hh)&(sta.age==a)]
   assert all(abs(q[met]-e[met].mean())<1.e-9 for met in ['mae0','mae1','change'])
assert len(models)==3 and len(sta)==400
print('all 400 pairs verified')
# independent calendar alignment across forecast horizons
pred=np.load('weather.npz');cycles=pred['cycles'];common=pd.to_datetime(h.issue_local).to_numpy()
for a in (6,12):
 hrs=pd.to_datetime(h[f'cycle{a}_utc']).to_numpy()
 idx=pd.Index(cycles).get_indexer(pd.to_datetime(hrs));assert np.all(idx>=0)
 for L in range(1,13):
  offset=((common+np.timedelta64(5+L,'h')-hrs)/np.timedelta64(1,'h')).astype(int)
  v=pred['values'][idx,offset-1]
  assert np.allclose(v,z['W'+str(a)][s,L-1],atol=1e-5)
if Path('GRIB_crosscheck.csv').exists():
 assert len(pd.read_csv('GRIB_crosscheck.csv'))==12*8*2
else: print('GRIB decoding cross-check not performed. Run hr_step.py audit separately.')
assert len(set(t))==len(t)
print('all UTC offsets and station inputs verified')
frozen=[]
for fp in sorted(Path('pred').glob('*.npz'))+[Path('locked.npz'),Path('weather.npz'),Path('protocol.md')]:
 frozen.append((fp.name,hashlib.sha256(fp.read_bytes()).hexdigest()))
pd.DataFrame(frozen,columns=['file','sha256']).to_csv('run_digests.csv',index=False)
