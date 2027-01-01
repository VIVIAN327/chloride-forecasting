"""Paired, within-year calendar-block bootstrap of conditional MAE and contrasts."""
from classify import *
RNGSEED=246801
REPS=2000

def block_stats(cohort,days,rng):
    overall=None
    draws=None
    for fold in FOLDS:
        start,stop=e.window(fold,'test')
        n=(stop-start)//(24*days)
        # Include the final 1 or 2 days in the final block to avoid a very short block.
        stats=None
        for station in STATIONS:
            with np.load(D/'computed'/f'{fold}_{station}.npz',allow_pickle=False) as z:
                assert z['model'].tolist()==MODELS
                targets=z[cohort+'_target']
                keys=z['main_scenario_group']
                classes=z[cohort+'_group']
                loss=np.stack([z[cohort+'_'+kind+str(h)] for kind in ['AE','bias'] for h in HS],axis=1)
            if stats is None:
                stats=np.zeros((n,len(keys),1+loss.shape[1]*len(MODELS)))
            where=np.minimum((targets-start)//(24*days),n-1)
            assert where.min()>=0 and targets.max()<stop and np.all(np.diff(targets)>0)
            hours=np.column_stack([np.ones(len(loss)),loss.reshape(len(loss),-1)])
            edges=np.searchsorted(where,np.arange(n+1))
            for k in range(n):
                ix=slice(edges[k],edges[k+1]);stats[k]+=classes[ix].T@hours[ix]
        if overall is None:
            overall=np.zeros(stats.shape[1:])
            draws=np.zeros((REPS,*stats.shape[1:]))
        overall+=stats.sum(axis=0)
        weights=rng.multinomial(n,np.full(n,1/n),size=REPS)
        draws+=(weights@stats.reshape(n,-1)).reshape(draws.shape)
    joined=np.concatenate([overall[None],draws],axis=0)
    counts=joined[:,:,:1]
    avg=joined[:,:,1:]/np.where(counts>0,counts,np.nan)
    data=avg.reshape(len(joined),len(keys),6,len(MODELS))
    a,b,c,d,g,h=(data[:,:,i,:] for i in range(6))
    early,late=(b-a)/4,(c-b)/7
    out={'MAE1':a,'MAE5':b,'MAE12':c,'change_1_12':c-a,'slope_1_5':early,'slope_5_12':late,
         'early_minus_late':early-late,'bias1':d,'bias5':g,'bias12':h,
         'MAE12_minus_AR48':c-c[:,:,MODELS.index('AR48'),None],
         'MAE12_minus_Persistence':c-c[:,:,MODELS.index('Persistence'),None]}
    rows=[]
    labels=[g for sc,g in keys]
    for scenario,group in keys:
        if group=='censored':continue
        j=labels.index(group)
        ref={'precip_only':'low','melt_only':'low','mixed':'low','rising':'falling'}.get(group)
        for type_,base in [('level',None),('contrast',ref)]:
            if type_=='contrast' and not base:continue
            for tag,val in out.items():
                z=val[:,j,:] if not base else val[:,j,:]-val[:,labels.index(base),:]
                lo,hi=np.nanquantile(z[1:],(.025,.975),axis=0)
                for k,m in enumerate(MODELS):
                    rows.append(dict(cohort=cohort,days=days,scenario=scenario,group=group,reference=base or '',
                                     kind=type_,model=m,measure=tag,estimate=z[0,k],lower=lo[k],upper=hi[k],
                                     n_reps=int(np.isfinite(z[1:,k]).sum()),target_hours=int(counts[0,j,0])))
    return pd.DataFrame(rows)

if __name__=='__main__':
    assert (D/'verified.json').exists()
    acc=[]
    for days in [7,14]:
        for cohort in ['common','station']:
            acc.append(block_stats(cohort,days,np.random.default_rng(RNGSEED+days)))
    tab=pd.concat(acc,ignore_index=True)
    ref=pd.read_csv(D/'network_matched.csv')
    check=tab[(tab.kind=='level')&(tab.measure=='MAE12')].merge(ref,on=['cohort','scenario','group','model'],validate='many_to_one')
    assert len(check)==len(tab[(tab.kind=='level')&(tab.measure=='MAE12')])
    np.testing.assert_allclose(check.estimate,check.MAE_12,rtol=1e-8)
    np.testing.assert_array_equal(check.target_hours,check.n_hours)
    tab.to_csv(D/'paired_calendar_intervals.csv',index=False,float_format='%.11g',encoding='utf-8-sig')
    print('verified paired block intervals',len(tab),'minimum draws',tab.n_reps.min())
