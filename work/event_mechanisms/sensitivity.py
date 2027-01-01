"""High-event threshold robustness and leave-one-test-year-out weather sensitivity."""
from classify import *
def event_checks():
    episodes=pd.read_csv(D/'Cl_episodes.csv',parse_dates=['peak_hour','first_hour','last_hour'])
    events=episodes[~episodes.censored]
    rows=[]
    for fold in FOLDS:
        for station in STATIONS:
            cases=events[(events.fold==fold)&(events.station==station)]
            with np.load(D/'computed'/f'{fold}_{station}.npz') as z:
                assert z['model'].tolist()==MODELS
                for cohort in ['station','common']:
                    ta=e.G[z[cohort+'_target']]
                    loss=np.stack([z[cohort+'_AE'+str(h)] for h in HS],axis=1)
                    for quant in [.85,.90,.95]:
                        take=cases[cases['quantile']==quant]
                        lo=np.searchsorted(ta,take.first_hour.to_numpy())
                        pick=np.searchsorted(ta,take.peak_hour.to_numpy())
                        skip=np.searchsorted(ta,take.peak_hour.to_numpy(),side='right')
                        hi=np.searchsorted(ta,take.last_hour.to_numpy(),side='right')
                        good=(lo<pick)&(skip<hi)
                        if not good.any():continue
                        total=np.stack([np.stack((loss[a:b].sum(axis=0),loss[c:d].sum(axis=0)))
                               for a,b,c,d in zip(lo[good],pick[good],skip[good],hi[good])])
                        counts=np.stack((pick[good]-lo[good],hi[good]-skip[good]),axis=1)
                        means=total/counts[:,:,None,None]
                        for j,h in enumerate(HS):
                            for k,m in enumerate(MODELS):
                                rows.append(dict(fold=fold,station=station,cohort=cohort,quantile=quant,model=m,h=h,
                                        n_events=good.sum(),rise_hours=counts[:,0].sum(),fall_hours=counts[:,1].sum(),
                                        rise_event_sum=means[:,0,j,k].sum(),fall_event_sum=means[:,1,j,k].sum(),
                                        rise_hour_sum=total[:,0,j,k].sum(),fall_hour_sum=total[:,1,j,k].sum()))
    t=pd.DataFrame(rows)
    k=['cohort','quantile','model','h']
    z=t.groupby(k).sum(numeric_only=True)
    z['n_site_years']=t.groupby(k).size()
    for w in ['rise','fall']:
        z[w+'_event_MAE']=z[w+'_event_sum']/z.n_events
        z[w+'_hour_MAE']=z[w+'_hour_sum']/z[w+'_hours']
    for g in ['event','hour']:
        z[g+'_difference']=z['rise_'+g+'_MAE']-z['fall_'+g+'_MAE']
    z=z.drop(columns=[c for c in z if c.endswith('_sum')]).reset_index()
    v=pd.read_csv(D/'paired_event_intervals.csv',dtype={'period':str})
    r=v[(v.days==7)&(v.period.isin(['1','5','12']))].copy();r['h']=r.period.astype(int)
    y=z[z['quantile']==.9].merge(r,on=['cohort','h','model'],validate='one_to_many')
    assert len(y)==2*3*len(MODELS)*2
    np.testing.assert_allclose(y.difference,np.where(y.weight=='event',y.event_difference,y.hour_difference),atol=1e-8)
    z.to_csv(D/'paired_thresholds.csv',index=False,float_format='%.11g',encoding='utf-8-sig')
    print(z[(z.model=='CNN_GRU')&(z.cohort=='common')&(z.h==12)].round(2).to_string(index=False))
def weather():
    a=pd.read_csv(D/'annual_matched.csv')
    a=a[a.scenario=='W10'].copy()
    for j in HS:a['AE'+str(j)]=a.n_hours*a['MAE_'+str(j)]
    rows=[]
    for f in FOLDS:
        r=a[a.fold!=f].groupby(['cohort','group','model'])[['n_hours','AE1','AE5','AE12']].sum()
        for j in HS:r['MAE_'+str(j)]=r.pop('AE'+str(j))/r.n_hours
        r['omitted']=f
        rows.append(r.reset_index())
    res=pd.concat(rows,ignore_index=True)
    res.to_csv(D/'weather_leave_year.csv',index=False,float_format='%.11g',encoding='utf-8-sig')
    print(res[(res.model=='CNN_GRU')&(res.cohort=='common')].pivot(index='omitted',columns='group',values='MAE_12').round(2))
if __name__=='__main__':
    event_checks()
    weather()
