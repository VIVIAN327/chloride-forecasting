"""Time-matched forecast losses grouped by post hoc estimated liquid precipitation."""
from water import *
PARENT=D.parent
sys.path.insert(0,str(PARENT))
from classify import FOLDS,STATIONS as NAMES,MODELS,HS,e

def cats(x):
    def label(l,m,L=.20,M=.10):return (l>=L).astype(int)+2*(m>=M).astype(int)
    l=x.liquid.to_numpy(); m=x['melt'].to_numpy(); sf=x.sf.to_numpy();tp=x.tp.to_numpy()
    main=label(l,m)
    # With the package's bounds, a given value can cross the threshold only in the following bands.
    lo=np.maximum(0,tp-sf-.10);hi=np.minimum(tp,np.maximum(0,tp-sf+.10))
    unknown=((lo<.20)&(hi>=.20))|((m-.02<.10)&(m+.02>=.10))
    safe=~unknown
    return {'L20':main,'L10':label(l,m,.10),'L30':label(l,m,.30),'L50':label(l,m,.50),
            'L20M20':label(l,m,.20,.20),'robust':np.where(safe,main,-1),
            'snow_excluded':np.where(sf<.10,main,-1),
            'guarded':np.where(safe&(sf<.10),main,-1),
            'Nov_Mar':np.where(x.index.month.isin([11,12,1,2,3]),main,-1),
            'warm2':np.where(x.air_C.to_numpy()>2,main,-1),
            'warm4':np.where(x.air_C.to_numpy()>4,main,-1),
            'W10_prev':label(tp,m,.10,.10)}

def vals(fold,station,w):
    a,b=e.window(fold,'test')
    ts=e.DATA.index[a:b]
    assert ts[0]==pd.Timestamp(int(fold[1:]),4,1) and ts[-1]==pd.Timestamp(int(fold[1:])+1,4,1)-pd.Timedelta(hours=1)
    key=STATIONS.loc[station,'grid_id']
    def fields(key):
        v=w[[key+'_'+k for k in ('liquid','sf','melt','tp')]].rename(columns=lambda s:s[len(key)+1:])
        z=v.reindex(ts)
        z['air_C']=e.DATA[station+'_Ta'].iloc[a:b]
        return z,v
    z,v=fields(key)
    assert z[['liquid','sf','melt','tp']].notna().all().all()
    c=cats(z)
    q=fields(ALT)[0] if station=='MGCC' else z
    c['MGCC_north']=cats(q)['L20']
    y=v.rolling(6,min_periods=6).sum().reindex(ts)
    assert y.notna().all().all()
    c['L6h']=(y.liquid.to_numpy()>=1.20).astype(int)+2*(y['melt'].to_numpy()>=.60).astype(int)
    return ts,a,z,c

def events(c):
    starts=np.r_[0,np.flatnonzero(np.diff(c)!=0)+1]
    stops=np.r_[starts[1:],len(c)]
    return starts,stops

def calc():
    w=pd.read_csv(D/'water_hourly_UTC.csv.gz',parse_dates=['hour_start_est','time_end_utc'])
    assert (w.time_end_utc.dt.tz_localize(None)==w.hour_start_est+pd.Timedelta(hours=6)).all()
    w.index=w.hour_start_est
    score=[];pulses=[];info=[];blocks=[];meta=[];checks=[]
    for fold in FOLDS:
        for station in NAMES:
            ts,start,z,c=vals(fold,station,w)
            series=c['L20']
            ranges=list(zip(*events(series)))
            rid=np.cumsum(np.r_[True,series[1:]!=series[:-1]])
            sel=pd.DataFrame({'fold':fold,'station':station,'time_est':ts,'liquid_mm':z.liquid.to_numpy(),
                      'sf_mmwe':z.sf.to_numpy(),'melt_mmwe':z['melt'].to_numpy(),'Tair_C':z.air_C.to_numpy(),
                      'category':np.array(LABELS)[series],'run_id':rid,
                      'phase_uncertain':c['robust']<0})
            for r,(a,b) in enumerate(ranges,1):
                meta.append(dict(fold=fold,station=station,run_id=r,category=LABELS[series[a]],
                     first_est=ts[a],last_est=ts[b-1],n_hours=b-a,censored=a==0 or b==len(ts),
                     liquid_mm=z.liquid.iloc[a:b].sum(),SF_mm=z.sf.iloc[a:b].sum(),M_mm=z['melt'].iloc[a:b].sum()))
            with np.load(PARENT/'computed'/f'{fold}_{station}.npz') as archive:
                assert archive['model'].tolist()==MODELS
                for cohort in ['common','station']:
                    tr=archive[cohort+'_target']
                    d=tr-start
                    assert d.min()>=0 and d.max()<len(z)
                    sel[cohort+'_same_target']=np.isin(np.arange(len(z)),d)
                    loss=np.stack([archive[cohort+'_AE'+str(h)] for h in HS],axis=1)
                    bias=np.stack([archive[cohort+'_bias'+str(h)] for h in HS],axis=1)
                    assert np.all(np.isfinite(loss)) and np.all(np.isfinite(bias))
                    for tag,group in c.items():
                        for k,cl in enumerate(LABELS):
                            take=(group[d]==k)
                            n=take.sum()
                            ids=np.cumsum(np.r_[True,group[1:]!=group[:-1]])
                            nseg=np.unique(ids[d[take]]).size
                            ae=loss[take].sum(axis=0);bs=bias[take].sum(axis=0)
                            for j,m in enumerate(MODELS):
                                score.append(dict(fold=fold,station=station,cohort=cohort,scenario=tag,category=cl,
                                            model=m,n=int(n),runs=nseg,
                                            **{'AE'+str(h):ae[ii,j] for ii,h in enumerate(HS)},
                                            **{'SE'+str(h):bs[ii,j] for ii,h in enumerate(HS)}))
                    # Consecutive runs of the same class. Exclude annual-edge censoring, require >=2 hours.
                    for r,(a,b) in enumerate(ranges,1):
                        if a==0 or b==len(ts) or b-a<2 or series[a]==0:continue
                        l=np.searchsorted(d,a);u=np.searchsorted(d,b)
                        if u-l<2:continue
                        means=loss[l:u].mean(axis=0)
                        for j,m in enumerate(MODELS):
                            pulses.append(dict(fold=fold,station=station,cohort=cohort,model=m,run_id=r,
                                              category=LABELS[series[a]],n_segment_h=b-a,n_used=u-l,
                                              **{'MAE'+str(h):means[ii,j] for ii,h in enumerate(HS)}))
                    for days in (7,14):
                        length=days*24
                        nblock=len(z)//length
                        bid=np.minimum(d//length,nblock-1)
                        for k,cl in enumerate(LABELS):
                            subset=series[d]==k
                            weights=(bid[subset,None]==np.arange(nblock)).T.astype(float)
                            count=weights.sum(1)
                            byblock=(weights@loss[subset].reshape(-1,len(HS)*len(MODELS))).reshape(nblock,len(HS),len(MODELS))
                            for t in range(nblock):
                                for j,m in enumerate(MODELS):
                                    blocks.append([days,fold,station,cohort,cl,m,t,count[t],*byblock[t,:,j]])
            info.append(sel)
    pd.DataFrame(score).to_csv(D/'loss_sums.csv.gz',index=False,float_format='%.12g')
    pd.DataFrame(pulses).to_csv(D/'paired_runs.csv.gz',index=False,float_format='%.12g')
    pd.DataFrame(meta).to_csv(D/'weather_runs.csv.gz',index=False,float_format='%.12g')
    pd.concat(info).to_csv(D/'weather_by_station.csv.gz',index=False,float_format='%.10g')
    blocks=pd.DataFrame(blocks,columns=['days','fold','station','cohort','category','model','block','n','AE1','AE5','AE12'])
    blocks.groupby(['days','fold','cohort','category','model','block']).sum(numeric_only=True).to_csv(D/'calendar_blocks.csv.gz',float_format='%.12g')

def summarize():
    s=pd.read_csv(D/'loss_sums.csv.gz')
    keys=['cohort','scenario','category','model']
    def means(x):
        x=x.copy()
        for h in ['1','5','12']:
            x['MAE'+h]=x.pop('AE'+h)/x.n.replace(0,np.nan)
            x['bias'+h]=x.pop('SE'+h)/x.n.replace(0,np.nan)
        x['MAE_growth']=x.MAE12-x.MAE1
        x['slope_1_5']=(x.MAE5-x.MAE1)/4
        x['slope_5_12']=(x.MAE12-x.MAE5)/7
        return x
    sums=['n','runs','AE1','AE5','AE12','SE1','SE5','SE12']
    out=means(s);out.to_csv(D/'station_year.csv.gz',index=False,float_format='%.10g')
    for by,name in [([], 'network'),(['station'],'station'),(['fold'],'annual')]:
        x=s if not by else s[s.scenario=='L20']
        net=means(x.groupby(by+keys,as_index=False)[sums].sum())
        aux=out.groupby(by+keys,as_index=False).agg(n_nonempty=('MAE1','count'),unweighted_MAE12=('MAE12','mean'))
        net=net.merge(aux,on=by+keys,validate='1:1')
        base=net.loc[net.model=='Persistence',by+keys[:-1]+['MAE12']].rename(columns={'MAE12':'Persistence_MAE12'})
        net=net.merge(base,on=by+keys[:-1],validate='m:1')
        net['skill12']=1-net.MAE12/net.Persistence_MAE12.replace(0,np.nan)
        net.to_csv(D/(name+'.csv'),index=False,float_format='%.11g',encoding='utf-8-sig')
        if not by:
            prev=pd.read_csv(PARENT/'network_matched.csv').query("scenario=='W10'").rename(columns={'group':'category'})
            prev.category=prev.category.replace({'precip_only':'liquid_only'})
            result=net[net.scenario=='W10_prev'].merge(prev,on=['category','cohort','model'],validate='1:1')
            assert len(result)==56
            np.testing.assert_array_equal(result.n,result.n_hours)
            for h in ['1','5','12']:np.testing.assert_allclose(result['MAE'+h],result['MAE_'+h],rtol=1e-8)
            print(net.query("model=='CNN_GRU' and cohort=='common' and scenario=='L20'").round(2).to_string(index=False))
    cuts=[]
    for label,cut in [('no_Fletchers',s.station!='Fletchers'),('no_MGCC',s.station!='MGCC'),
                        ('no_both',~s.station.isin(['MGCC','Fletchers'])),*[(f'no_{f}',s.fold!=f) for f in FOLDS]]:
        c=means(s[cut&(s.scenario=='L20')].groupby(keys,as_index=False)[sums].sum())
        c['subset']=label
        cuts.append(c)
    pd.concat(cuts).to_csv(D/'leave_out.csv',index=False,float_format='%.10g')
    t=pd.read_csv(D/'paired_runs.csv.gz')
    other=[]
    for label,r in [('at_least_two',t),('full_runs',t[t.n_used==t.n_segment_h]),('min_6h',t[t.n_used>=6])]:
        g=r.groupby(['cohort','category','model'],as_index=False)
        u=g.agg(n_events=('run_id','count'),n_hours=('n_used','sum'),MAE1=('MAE1','mean'),MAE5=('MAE5','mean'),MAE12=('MAE12','mean'))
        u['sample']=label;other.append(u)
    pd.concat(other).to_csv(D/'run_means.csv',index=False,float_format='%.11g')

if __name__=='__main__':calc();summarize()
