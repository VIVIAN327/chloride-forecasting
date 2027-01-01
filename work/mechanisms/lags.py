"""Correlations at fixed hourly lags and independent matching of observed chloride pulse peaks."""
from hydro import *
from scipy.optimize import linear_sum_assignment

def change(v,tag):
    if tag=='Cl_anomaly7d':
        return v-pd.Series(v).rolling(169,center=True,min_periods=169).mean().to_numpy()
    k=1 if tag.endswith('_d1') else 24
    w=np.full(len(v),np.nan)
    m=validrun(v)>k
    w[m]=v[m]-np.roll(v,k)[m]
    return w
def match(a,b,w):
    if not len(a) or not len(b):return [],[],[]
    d=(np.array(b)[None,:]-np.array(a)[:,None])
    cost=np.abs(d).astype(float)
    cost[cost>w]=(len(a)+len(b)+1)*(w+1)
    i,j=linear_sum_assignment(cost)
    keep=abs(d[i,j])<=w
    return d[i[keep],j[keep]],np.array(a)[i[keep]],np.array(b)[j[keep]]
def run():
    lag=np.arange(-48,49)
    curves=[];peaks=[];peakpairs=[];features=[];agg=[]
    all_events=load('events')
    nested=load('nested')
    for A,B in nested[nested.nested][['A','B']].itertuples(index=False):
        peaks_by={}
        for typ in ['Cl_d1','Cl_d24','Cl_anomaly7d','Q_d1','Q_d24','Ta_d1']:
            suffix='_'+typ.split('_')[0]
            pooled=[]
            for f in F[1:]:
                a,b=segment(f)
                x=change(data[A+suffix].values[a:b],typ)
                y=change(data[B+suffix].values[a:b],typ)
                # Exact same valid centers at all lags for a given pair, year and transform.
                valid=np.isfinite(x)&np.isfinite(y)
                use=np.flatnonzero(validrun(np.where(valid,1.,np.nan))>=97)-48
                obs=x[use,None];resp=y[use[:,None]+lag]
                assert len(obs)>100 and np.isfinite(obs).all() and np.isfinite(resp).all()
                def matrix(z):return z.reshape((len(use),-1))
                # Shared 14-day calendar block draws for the entire network, by year.
                k=(len(x)+335)//336
                m=use//336
                piv=np.r_[0,np.flatnonzero(np.diff(m))+1]
                weights=np.random.default_rng(351+F.index(f)).multinomial(k,np.ones(k)/k,size=1000)
                weights=np.vstack([np.ones(k),weights])
                def total(v):
                    zz=matrix(v);summary=np.zeros((k,zz.shape[1]))
                    summary[m[piv]]=np.add.reduceat(zz,piv,axis=0)
                    return weights@summary
                n=total(np.ones_like(obs))
                with np.errstate(divide='ignore',invalid='ignore'):
                    tx=total(obs);ty=total(resp)
                    Z=(total(obs*resp)-tx*ty/n)/np.sqrt((total(obs**2)-tx**2/n)*(total(resp**2)-ty**2/n))
                np.testing.assert_allclose(Z[0,48],cor(obs.ravel(),resp[:,48]),atol=1e-8)
                pooled.append(Z)
                j=np.argmax(Z[0])
                features.append(dict(A=A,B=B,transform=typ,fold=f,n=len(use),peak_lag=int(lag[j]),peak_r=Z[0,j],zero_r=Z[0,48],endpoint=abs(lag[j])==48))
                curves.append(pd.DataFrame(dict(A=A,B=B,transform=typ,fold=f,n=len(use),lag=lag,r=Z[0])))
            z=np.mean(pooled,axis=0)
            assert np.isfinite(z).all()
            j=np.argmax(z[0]);rbest=lag[np.argmax(z[1:],axis=1)]
            q=np.percentile(rbest,[2.5,97.5],method='nearest')
            row=dict(A=A,B=B,transform=typ,peak_lag=int(lag[j]),peak_r=z[0,j],zero_r=z[0,48],endpoint=abs(lag[j])==48,
                     lag_p025=q[0],lag_p975=q[1],share_peak_positive=np.mean(rbest>0),share_peak_zero=np.mean(rbest==0),share_peak_at_edge=np.mean(abs(rbest)==48),
                     positive_peak_r=np.max(z[0,49:]),negative_peak_r=np.max(z[0,:48]))
            agg.append(row)
            curves.append(pd.DataFrame(dict(A=A,B=B,transform=typ,fold='equal_year',n=None,lag=lag,r=z[0])))
        for p in (.90,.95):
            for mx in [24,48]:
                for f in F[1:]:
                    a,b=segment(f)
                    z=all_events[(all_events.fold==f)&(all_events.q==p)&(all_events.separation_h==12)]
                    aa,bb=[clock.get_indexer(pd.to_datetime(z.loc[z.station==s,'peak'])) for s in [A,B]]
                    assert np.all(aa>=a) and np.all(bb>=a)
                    meta=dict(A=A,B=B,fold=f,q=p,tolerance_h=mx)
                    delta,ap,bp=match(aa,bb,mx)
                    assert len(set(ap))==len(ap)==len(set(bp))
                    peaks.append(dict(**meta,n_A=len(aa),n_B=len(bb),matches=len(delta),
                                      median_delta=med(delta),positive=sum(int(j>0) for j in delta),negative=sum(int(j<0) for j in delta)))
                    for da,pa,pb in zip(delta,ap,bp):
                        peakpairs.append(dict(**meta,A_peak=clock[pa],B_peak=clock[pb],delta=da))
    ev=pd.DataFrame(peakpairs)
    agg=pd.DataFrame(agg)
    idx=['A','B','q','tolerance_h']
    q=pd.DataFrame(peaks).groupby(idx)[['n_A','n_B','matches','positive','negative']].sum()
    q=q.join(ev.groupby(idx).delta.agg(['median','min','max']))
    q=q.join(ev.groupby(idx).delta.quantile([.25,.75]).unstack().rename(columns={.25:'p25',.75:'p75'}))
    write(q.reset_index(),'peak_match_summary');write(peaks,'peak_match_annual');write(peakpairs,'peak_matches')
    write(pd.concat(curves),'lag_curves');write(features,'lags_annual');write(agg,'lags')
    print(agg.query('B=="MGCC" and A in ["Old Derry","Levi","Fletchers","Silver"]').round(3).to_string(index=False))
    print(q.reset_index().query('B=="MGCC" and q==.9 and tolerance_h==48').to_string(index=False))
if __name__=='__main__':run()
