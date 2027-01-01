"""Same high-concentration events, two weighting schemes. Secondary paired block intervals."""
from classify import *
DRAWS=2000
def run():
    episodes=pd.read_csv(D/'Cl_episodes.csv',parse_dates=['peak_hour'])
    peaks=episodes.loc[(episodes['quantile']==.90)&(~episodes.censored),['fold','station','event_id','peak_hour']]
    data=pd.read_csv(D/'Cl_event_pairs.csv.gz').merge(peaks,on=['fold','station','event_id'],how='left',validate='many_to_one')
    assert data.peak_hour.notna().all()
    keys=['fold','station','event_id','cohort']
    assert data.groupby(keys).size().eq(3*len(MODELS)).all()
    assert data.groupby(keys).n_rise.nunique().eq(1).all() and data.groupby(keys).n_fall.nunique().eq(1).all()
    data['AE_rise']=data.MAE_rise*data.n_rise
    data['AE_fall']=data.MAE_fall*data.n_fall
    data['n']=1
    cols=['n','n_rise','n_fall','MAE_rise','MAE_fall','AE_rise','AE_fall']
    dk=['cohort','station','model','h']
    sites=data.groupby(dk)[cols].sum()
    sites['event_weighted_rise_minus_fall']=(sites.MAE_rise-sites.MAE_fall)/sites.n
    sites['hour_weighted_rise_minus_fall']=sites.AE_rise/sites.n_rise-sites.AE_fall/sites.n_fall
    sites[['n','n_rise','n_fall','event_weighted_rise_minus_fall','hour_weighted_rise_minus_fall']].to_csv(D/'paired_event_station.csv',float_format='%.9g')
    rows=[]
    for days in (7,14):
        rng=np.random.default_rng(92462+days)
        sums=None
        for f in FOLDS:
            lo,hi=e.window(f,'test')
            nblocks=(hi-lo)//(24*days)
            subset=data[data.fold==f].copy()
            subset['block']=np.minimum((subset.peak_hour-pd.Timestamp(e.G[lo]))//pd.Timedelta(days=days),nblocks-1)
            assert subset.block.min()>=0
            idx=pd.MultiIndex.from_product([range(nblocks),['common','station'],MODELS,HS])
            z=subset.groupby(['block','cohort','model','h'])[cols].sum().reindex(idx,fill_value=0)
            ds=rng.multinomial(nblocks,np.full(nblocks,1/nblocks),size=DRAWS)
            sample=np.vstack([np.ones(nblocks),ds])@z.to_numpy().reshape(nblocks,-1)
            sums=sample if sums is None else sums+sample
        out=sums.reshape(DRAWS+1,2,len(MODELS),3,len(cols))
        for c,cohort in enumerate(['common','station']):
            for m,model in enumerate(MODELS):
                n,up,dn,ur,dr,ua,da=np.moveaxis(out[:,c,m],-1,0)
                assert np.all(n>0)&np.all(up>0)&np.all(dn>0)
                for tag,rise,fall in [('event',ur/n,dr/n),('hour',ua/up,da/dn)]:
                    diff=rise-fall
                    for j,h in enumerate(HS):
                        lo,hi=np.quantile(diff[1:,j],[.025,.975])
                        rows.append(dict(cohort=cohort,model=model,days=days,weight=tag,period=str(h),
                            n_events=int(n[0,j]),up_hours=int(up[0,j]),down_hours=int(dn[0,j]),
                            rise=rise[0,j],fall=fall[0,j],difference=diff[0,j],lower=lo,upper=hi))
                    for j,k in [(0,1),(1,2),(0,2)]:
                        change=diff[:,k]-diff[:,j]
                        lo,hi=np.quantile(change[1:],[.025,.975])
                        rows.append(dict(cohort=cohort,model=model,days=days,weight=tag,
                            period=f'change_{HS[j]}_{HS[k]}',n_events=int(n[0,j]),up_hours=int(up[0,j]),down_hours=int(dn[0,j]),
                            rise=rise[0,k]-rise[0,j],fall=fall[0,k]-fall[0,j],difference=change[0],lower=lo,upper=hi))
    res=pd.DataFrame(rows)
    res.to_csv(D/'paired_event_intervals.csv',index=False,float_format='%.11g',encoding='utf-8-sig')
    print(res.query("model=='CNN_GRU' and cohort=='common' and days==7").round(2).to_string(index=False))
    s=pd.read_csv(D/'station_matched.csv')
    s=s[s.scenario=='W10'].copy()
    sel=[]
    for key,names in [('full',[]),('without_Fletchers',['Fletchers']),('without_MGCC',['MGCC']),('without_both',['MGCC','Fletchers'])]:
        p=s[~s.station.isin(names)].copy()
        for j in HS:p['ae'+str(j)]=p['MAE_'+str(j)]*p.n_hours
        t=p.groupby(['cohort','model','group'])[['n_hours','ae1','ae5','ae12']].sum()
        for j in HS:t['MAE_'+str(j)]=t['ae'+str(j)]/t.n_hours
        t['subset']=key
        sel.append(t.reset_index().drop(columns=['ae1','ae5','ae12']))
    final=pd.concat(sel,ignore_index=True)
    final.to_csv(D/'weather_leave_out.csv',index=False,float_format='%.9g',encoding='utf-8-sig')
    print(final.query("cohort=='common' and model=='CNN_GRU'").pivot(index='subset',columns='group',values='MAE_12').round(2))
if __name__=='__main__':run()
