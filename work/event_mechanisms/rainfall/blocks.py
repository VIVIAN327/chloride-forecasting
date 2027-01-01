"""Synchronized non-overlapping block resampling of pooled station-hour contributions."""
from water import *
def main():
    blocks=pd.read_csv(D/'calendar_blocks.csv.gz')
    scores=pd.read_csv(D/'network.csv').query("scenario=='L20'")
    models=sorted(scores.model.unique());cohorts=['common','station']
    allrows=[]
    for days in (7,14):
        rng=np.random.default_rng(246801+days)
        draws=None
        for f in ['y2017','y2018','y2019','y2020']:
            b=blocks[(blocks.fold==f)&(blocks.days==days)]
            n=364//days
            order=pd.MultiIndex.from_product([range(n),cohorts,LABELS,models])
            arr=b.set_index(['block','cohort','category','model'])[['n','AE1','AE5','AE12']].reindex(order).to_numpy()
            assert np.isfinite(arr).all()
            weights=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=2000)])
            tmp=weights@arr.reshape(n,-1)
            draws=tmp if draws is None else draws+tmp
        z=draws.reshape(2001,2,4,len(models),4)
        assert np.all(z[0,:,:,:,0]>0)
        loss=z[:,:,:,:,1:]/np.where(z[:,:,:,:,:1]>0,z[:,:,:,:,:1],np.nan)
        rows={}
        for j,h in enumerate([1,5,12]):rows[f'MAE{h}']=loss[:,:,:,:,j]
        rows['growth']=rows['MAE12']-rows['MAE1']
        rows['slope_difference']=(rows['MAE5']-rows['MAE1'])/4-(rows['MAE12']-rows['MAE5'])/7
        for other in ['AR48','Persistence']:
            rows['MAE12_minus_'+other]=rows['MAE12']-rows['MAE12'][:,:,:,models.index(other),None]
        for k,v in rows.items():
            for j,cohort in enumerate(cohorts):
                for a,cat in enumerate(LABELS):
                    for ref in [None]+([0] if a else [])+([1] if a>=2 else [])+([2] if a==3 else []):
                        y=v[:,j,a,:] if ref is None else v[:,j,a,:]-v[:,j,ref,:]
                        low,high=np.nanquantile(y[1:],[.025,.975],axis=0)
                        for ii,model in enumerate(models):
                            allrows.append(dict(days=days,cohort=cohort,category=cat,model=model,metric=k,
                                    reference=LABELS[ref] if ref is not None else 'none',
                                    estimate=y[0,ii],lower95=low[ii],upper95=high[ii],valid_draws=np.isfinite(y[1:,ii]).sum()))
    final=pd.DataFrame(allrows)
    pairs=final[(final.metric=='MAE12')&(final.reference=='none')].merge(scores,on=['cohort','category','model'],validate='m:1')
    assert len(pairs)==112
    np.testing.assert_allclose(pairs.MAE12,pairs.estimate,rtol=1e-8)
    final.to_csv(D/'paired_intervals.csv',index=False,float_format='%.11g')
    print('intervals',len(final),'verified',len(pairs),'minimum replications',final.valid_draws.min())
if __name__=='__main__':main()
