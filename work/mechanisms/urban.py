"""Fixed-test urban-cover analysis using the revised observation and mass-balance matrices."""
from hydro import *
from itertools import combinations
from scipy.stats import t as tdist

def subset_map():
    nest=load('nested')
    def disjoint(names):
        return not any(nest.A.isin(names)&nest.B.isin(names)&(nest.share_A_in_B>1e-6))
    for k in range(8,2,-1):
        sets=[l for l in combinations(S,k) if disjoint(l)]
        if sets:break
    assert k==5 and len(sets)==2
    d={'all':S}
    for s in S:d['without_'+s]=[a for a in S if a!=s]
    for names in sets:
        label='disjoint_'+('Hwy10' if 'Hwy10' in names else 'Cataract')
        d[label]=list(names);d[label+'_no_Fletchers']=[a for a in names if a!='Fletchers']
    return d
def urban_stuff():
    geo=load('urban_provenance').set_index('station').loc[S]
    urban=geo.manuscript_pct.to_numpy(dtype=float)
    areas=load('catchments').set_index('station').loc[S].polygon_area.to_numpy()
    np.testing.assert_allclose(areas,geo.polygon_km2,rtol=1e-9)
    a,b=segment('fixed');t=clock[a:b]
    new=read(W/'rebuild/hourly_budget.csv').loc[t]

    for s in S:
        np.testing.assert_allclose(new[s+'_Cl_mg_L'],data.loc[t,s+'_Cl'],equal_nan=True)
        np.testing.assert_allclose(new[s+'_total_kg_day'],data.loc[t,s+'_Cl']*Qb.loc[t,s+'_Q']*86.4,rtol=1e-9,equal_nan=True)
    write([dict(station=s,urban_pct=urban[i],area_km2=areas[i],h_ii=1/8+(urban[i]-urban.mean())**2/np.sum((urban-urban.mean())**2)) for i,s in enumerate(S)],'urban_inputs')
    hashes={q.name:sha(q) for q in [D/'urban_provenance.csv',D/'catchments.csv',W/'rebuild/hourly_budget.csv']}
    (D/'urban_sources.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    return new,t,urban,areas
def block(y,period):
    # Each replicate resamples the same calendar blocks at all 8 sites.
    starts=np.arange(0,len(y),period);k=len(starts)
    w=np.vstack([np.ones(k),np.random.default_rng(98760+period+len(y)).multinomial(k,np.ones(k)/k,size=3000)])
    def total(a):return w@np.add.reduceat(a,starts,axis=0)
    n=total(np.isfinite(y).astype('float64'));a=np.nan_to_num(y)
    u=total(a);v=total(a**2)
    with np.errstate(invalid='ignore',divide='ignore'):
        res=np.sqrt(np.maximum(0,v-u**2/n)/(n-1))
        if period==1:res[(w>0).sum(axis=1)<2]=np.nan
        return u/n,res
def fit(ur,x,ids):
    u=ur[ids];X=x[:,ids];n=len(ids)
    a=u-u.mean();b=X-X.mean(axis=1,keepdims=True)
    ss=a@a;bt=b@a/ss
    with np.errstate(invalid="ignore",divide="ignore"):
        r=(b@a)/np.sqrt(ss*(b*b).sum(axis=1))
    intercept=X[0].mean()-bt[0]*u.mean()
    res=b[0]-bt[0]*a
    lev=1/n+a*a/ss
    mse=(res@res)/(n-2)
    cooks=res**2*lev/((1-lev)**2*2*mse)
    margins=tdist.ppf(.975,n-2)*np.sqrt(mse/ss)
    out=dict(n_sites=n,bootstrap_valid_r=np.isfinite(r[1:]).sum(),intercept=intercept,spearman=cor(rankdata(u),rankdata(X[0])),
             slope_independent_t_lo=bt[0]-margins,slope_independent_t_hi=bt[0]+margins,
             largest_cook=S[ids[np.argmax(cooks)]],max_cook=max(cooks))
    for key,v in [('slope',bt),('r',r),('r2',r**2)]:
        out[key]=v[0];out[key+'_lo'],out[key+'_hi']=np.nanpercentile(v[1:],[2.5,97.5])
    return out
def main():
    new,t,urban,areas=urban_stuff();subsets=subset_map()
    stations=[];reg=[];monthly=[]
    def emit(tag,period,variable,y,kind):
        for m,v in zip(('mean','sd'),block(y,period)):
            for s,u,c,n in zip(S,urban,v[0],np.isfinite(y).sum(axis=0)):
                stations.append(dict(version=tag,block=period,time_unit=kind,indicator=variable,stat=m,station=s,urban=u,value=c,n=n))
            for name,sites in subsets.items():
                estimate=fit(urban,v,[S.index(s) for s in sites])
                reg.append(dict(version=tag,block=period,time_unit=kind,indicator=variable,stat=m,subset=name,**estimate))
    included={}
    for tag,frame in [('revised',new)]:
        C=frame[[s+'_Cl_mg_L' for s in S]].rolling(96,min_periods=96).mean()
        series={k:frame[[s+'_'+k+'_kg_day' for s in S]].to_numpy() for k in ('total','base_alloc','quick_alloc')}
        np.testing.assert_allclose(series['total'],series['base_alloc']+series['quick_alloc'],rtol=1e-8,atol=1e-6,equal_nan=True)
        for bh in [168,336]:
            emit(tag,bh,'Cl96',C.to_numpy(),'hour')
            shared=C.to_numpy().copy();shared[~np.isfinite(shared).all(axis=1)]=np.nan
            emit(tag,bh,'Cl96_common',shared,'hour')
            emit(tag,bh,'total_flux',series['total'],'hour')
            emit(tag,bh,'total_flux_area',series['total']/areas,'hour')
        periods=t.to_period('M')
        for ym in periods.unique():
            keep=(periods==ym)
            n=np.isfinite(series['total'][keep]).sum(axis=0)
            frac=n/(ym.days_in_month*24)
            means={k:np.array([mean(row) for row in v[keep].T]) for k,v in series.items()}
            for j,s in enumerate(S):
                monthly.append(dict(version=tag,month=str(ym),station=s,observed=n[j],coverage=frac[j],valid_all_sites=frac.min()>=.90 and keep.sum()==ym.days_in_month*24,
                                   **{k:u[j] for k,u in means.items()}))
        mt=pd.DataFrame(monthly);sel=mt[(mt.version==tag)&mt.valid_all_sites]
        included[tag]=set(sel.month)

        print(tag,sorted(included[tag]))
    mt=pd.DataFrame(monthly);write(mt,'urban_months')
    for tag,months in included.items():
        assert len(months)>=3
        subset=mt[(mt.version==tag.split('_')[0])&mt.month.isin(months)]
        for key in ('base_alloc','quick_alloc','total'):
            a=subset.pivot(index='month',columns='station',values=key)[S].to_numpy()
            assert np.isfinite(a).all()
            for w in [1,2]:
                emit(tag,w,key,a,'month')
                emit(tag,w,key+'_area',a/areas,'month')
    write(stations,'urban_values');write(reg,'urban_fits')
    q=pd.DataFrame(reg)
    print(q.query('version=="revised" and subset in ["all","without_Fletchers"] and ((indicator=="Cl96" and block==336) or (indicator in ["base_alloc","quick_alloc","total","total_area"] and stat=="mean" and block==1))')[['version','indicator','stat','subset','slope','slope_lo','slope_hi','r2','r2_lo','r2_hi']].round(4).to_string(index=False))
if __name__=='__main__':main()
