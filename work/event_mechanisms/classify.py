"""Day3 diagnostic classes determined from observations after the forecasts were issued."""
from audit_weather import *
for d in [W/'day3'/'scores',W.parent/'outputs'/'Day3_Seeds_Rolling']:
    assert d.is_dir()
sys.path.insert(0,str(W/'day3'))
import evaluate as e
assert Path(e.__file__).resolve()==(W/'day3'/'evaluate.py').resolve()
assert hashlib.sha256(e.FEAT.read_bytes()).hexdigest()==e.EXP['source_sha256']
FOLDS=e.FOLDS[1:]
STATIONS=e.SITES
HS=np.array([1,5,12],int)
MODELS=e.B+e.MODELS
RUNS=[(m,0) for m in e.B]+[(m,s) for m in e.MODELS for s in e.SEEDS]
RUN_KEYS=pd.DataFrame(RUNS,columns=['model','seed'])
RUNIDX={m:np.flatnonzero(RUN_KEYS.model.to_numpy()==m) for m in MODELS}
WX=['low','precip_only','melt_only','mixed']
CL=['rising','falling','peak','below','censored']
CELL=pd.read_csv(A/'station_grid.csv',index_col='station')
MET=met_table()

def predictions(f,i):
    station=STATIONS[i]
    u=e.origins(f,'test',i)
    common=e.COMMON[u]
    assert int(common.sum())==e.EXP['design'][f]['test_common']
    observed=e.C[u[:,None]+(HS-1),i]
    pred=np.empty((len(u),len(HS),len(RUNS)),dtype='float64')
    for k,(m,s) in enumerate(RUNS):
        p=e.read_pred(f,'test',i,u,m,s)
        dig=hashlib.sha256(np.ascontiguousarray(p,dtype='<f8').tobytes()).hexdigest()
        assert dig==DIGEST[f,s,m,station]
        pred[:,:,k]=p[:,HS-1]
    assert (pred[:,:,RUNIDX['XGBoost']]==pred[:,:,RUNIDX['XGBoost'][:1]]).all()
    assert (pred[:,:,0]==e.C[u-1,i,None]).all()
    return u,observed,pred

def runs(x):
    return np.flatnonzero(x&~np.r_[False,x[:-1]]),np.flatnonzero(x&~np.r_[x[1:],False])

def event_labels(x,q,start,base,rec):
    # Runs above a station's training quantile must have two observed low boundaries.
    code=np.where(np.isfinite(x),3,-1);ids=np.zeros(len(x),int)
    for k,(a,b) in enumerate(zip(*runs(x>q)),1):
        censored=a==0 or b==len(x)-1 or not np.isfinite(x[a-1]) or not np.isfinite(x[b+1])
        pk=a+int(np.argmax(x[a:b+1]))
        ids[a:b+1]=k
        if censored:code[a:b+1]=4
        else:
            code[a:pk]=0;code[pk+1:b+1]=1;code[pk]=2
        if rec is not None:
            rec.append(dict(**base,event_id=k,threshold_mgL=q,first_hour=e.G[start+a],
                peak_hour=e.G[start+pk],last_hour=e.G[start+b],observed_h=b-a+1,
                censored=bool(censored),peak_mgL=x[pk],n_pre_peak=pk-a,n_post_peak=b-pk))
    return code,ids

def classes(f,i,events):
    station=STATIONS[i]
    lo,hi=e.window(f,'test')
    train=e.C[:e.EXP['design'][f]['train_hours'],i]
    x=e.C[lo:hi,i]
    ts=pd.DatetimeIndex(e.G[lo:hi])
    utc=ts.tz_localize('Etc/GMT+5').tz_convert('UTC')+pd.Timedelta(hours=1)
    assert (utc.tz_localize(None)==ts+pd.Timedelta(hours=6)).all()
    key=CELL.loc[station,'grid_id']
    def forcing(k):
        p=MET[k+'_precip_signed_mm'].clip(lower=0)
        m=MET[k+'_snowmelt_mmwe']
        return p,m
    def cast(a):
        out=a.reindex(utc).to_numpy()
        assert np.isfinite(out).all() and np.all(out>=0)
        return out
    ps,ms=forcing(key)
    p,m=cast(ps),cast(ms)
    lowp,lows=cast(ps.rolling(6).sum()),cast(ms.rolling(6).sum())
    pind,mind=forcing(f"{CELL.loc[station,'grid_lat']+.1:.1f}N_{-CELL.loc[station,'grid_lon']:.1f}W") if station=='MGCC' else (ps,ms)
    def wc(p,m,thr):return (p>=thr).astype(int)+2*(m>=thr).astype(int)
    main=wc(p,m,.10)
    weather={'W10':main,'W05':wc(p,m,.05),'W20':wc(p,m,.20),'W6h':wc(lowp,lows,.60),
             'Wclipped':np.where(abs(m-.10)<=.02,-1,main),
             'Winland':wc(cast(pind),cast(mind),.1),
             'Wcold':np.where(ts.month.isin([11,12,1,2,3]),main,-1)}
    labels=[];masks=[];groups=[]
    def add(scenario,group,mask,identity=None):
        labels.append((scenario,group))
        masks.append(mask)
        if identity is None:
            identity=np.cumsum(mask&~np.r_[False,mask[:-1]])
        groups.append(identity)
    add('ALL','all',np.ones(len(ts),bool))
    for tag,codes in weather.items():
        for k,cl in enumerate(WX):add(tag,cl,codes==k)
    base={'fold':f,'station':station}
    info=pd.DataFrame({'fold':f,'station':station,'target_start_est':ts,'weather_end_utc':utc,
        'P_mm':p,'SM_mmwe':m,'weather':np.array(WX)[main],'Cl_mgL':x})
    for q in [.90,.85,.95]:
        t=np.nanquantile(train,q)
        phase,idx=event_labels(x,t,lo,dict(**base,quantile=q),events)
        tag='C'+str(round(q*100))
        for k,name in enumerate(CL):
            add(tag,name,phase==k,idx if k!=3 else None)
        if q==.90:
            info['train_q90_mgL']=t
            info['event_id']=idx
            info['phase']=np.where(phase<0,'missing',np.array(CL)[phase])
            dx=np.diff(x,prepend=np.nan)
            add('Cstrict','rising',(phase==0)&(dx>0),idx)
            add('Cstrict','falling',(phase==1)&(dx<0),idx)
            two=np.intersect1d(idx[phase==0],idx[phase==1])
            for k in range(2):add('Ctwo',CL[k],(phase==k)&np.isin(idx,two),idx)
    assert np.all(np.stack(masks[1:5]).sum(0)==1)
    return labels,np.stack(masks,axis=1),np.stack(groups,axis=1),info

DIGEST={}
for fold in FOLDS:
    for seed in [0,*e.SEEDS]:
        d=pd.read_csv(e.SC/f'{fold}_{seed}_integrity.csv')
        for rr in d[d.part=='test'].itertuples():
            assert rr.fold==fold and rr.seed==seed
            DIGEST[fold,seed,rr.model,rr.station]=rr.prediction_sha256
assert len(DIGEST)==len(FOLDS)*len(STATIONS)*len(RUNS)
