"""Re-use the actual four model archives at all nine seeds. Labels by observed direction, never evaluated as issue-time decisions."""
from hydro import *

def fit():
    ev=load('events').query('q==.9 and separation_h==12').copy()
    history=load('skills').set_index(['fold','station','cohort','model'])
    results=[];rows=[];check=[]
    b_desc={};b_drop={}
    for f in F[1:]:
        a,b=segment(f);n=b-a
        starts=origins(f)
        k=(n+335)//336
        w=np.vstack([np.ones(k),np.random.default_rng(2738+F.index(f)).multinomial(k,np.ones(k)/k,size=2000)])
        def series(ix,z):
            return w@np.bincount(ix//336,weights=z,minlength=k)
        for s in S:
            all_u=starts[s];relative=all_u-a
            truth=data[s+'_Cl'].values[all_u[:,None]+np.arange(12)]
            last=data[s+'_Cl'].values[all_u-1]
            tr=np.array([0,4,11]);t=truth[:,tr]
            e=ev[(ev.station==s)&(ev.fold==f)]
            labels=np.full(n,'outside',dtype='<U9')
            valid=np.full(n,-1,dtype=np.int64)
            for record in e.itertuples():
                i,p,j=clock.get_indexer(pd.to_datetime([record.start,record.peak,record.end]))-a
                assert i<=p<=j and i>=0 and j<n
                valid[i:j+1]=record.Index
                labels[i:p]='pre_peak';labels[p]='peak';labels[p+1:j+1]='post_peak'
            obs=data[s+'_Cl'].to_numpy()[a:b];q=data[s+'_Q'].to_numpy()[a:b]
            v=np.flatnonzero(validrun(obs)>=13)-12
            x=obs[v];y=obs[v+12]
            def total(z):return series(v+1,z)
            ns=total(np.ones(len(x)))
            dx=total(x);dy=total(y)
            r=(total(x*y)-dx*dy/ns)/np.sqrt((total(x*x)-dx**2/ns)*(total(y*y)-dy**2/ns))
            def rb(c):
                j=np.flatnonzero(validrun(c)>=2)
                return series(j,abs(c[j]-c[j-1]))/series(j,c[j])
            buf=np.zeros(n)
            for lo,hi in ranges(np.isfinite(obs)):
                if hi-lo>24:buf[lo+12:hi-12]=1
            gi=clock.get_indexer(pd.to_datetime(e.peak))-a
            freq=series(gi,np.ones(len(gi)))*1000/series(np.arange(n),buf)
            for key,z in [('raw_rho_12',r),('flash_Q',rb(q)),('flash_Cl',rb(obs)),('event_90_12',freq)]:
                b_desc[key,s]=b_desc.get((key,s),0)+z/4
            for model in M+['Persistence']:
                if model=='Persistence':errs=(last[:,None]-t)[None,:,:]
                else:
                    mats=[]
                    for seed in seeds:
                        p=E/'runs'/f/str(seed)/'predictions/test'/s/(model+'.npz')
                        with np.load(p,allow_pickle=False) as z:
                            np.testing.assert_array_equal(z['starts'],all_u)
                            np.testing.assert_allclose(z['actual'],truth,rtol=1e-10)
                            mats.append(z['prediction'][:,tr])
                    errs=np.stack(mats)-t[None,:,:]
                ae=np.mean(abs(errs),axis=0);se=np.mean(errs**2,axis=0);bias=np.mean(errs,axis=0)
                for co,keep in [('station',np.ones(len(t),bool)),('common',np.isin(all_u,starts['common']))]:
                    iii=relative[keep]
                    def S0(v):return series(iii,v[keep])
                    num=S0(np.ones(len(t)))
                    nse=[]
                    for j,h in enumerate(tr):
                        yt=t[:,j];den=S0(yt**2)-S0(yt)**2/num
                        nse.append(1-S0(se[:,j])/den)
                        if model!='Persistence':
                            old=history.loc[(f,s,co,model)]
                            np.testing.assert_allclose(nse[-1][0],old['NSE_'+str(h+1)],atol=1e-8)
                            np.testing.assert_allclose(mean(ae[keep,j]),old['MAE_'+str(h+1)],atol=1e-7)
                            check.append([f,co,s,model,int(h+1),int(num[0])])
                    drop=nse[0]-nse[2]
                    b_drop[co,model,s]=b_drop.get((co,model,s),0)+drop/4
                    for j,h in enumerate(tr):
                        event=valid[relative+h]
                        phase=labels[relative+h]
                        target=t[:,j]
                        oneback=data[s+'_Cl'].values[all_u+h-1]
                        for label,mask in [('pre_peak',phase=='pre_peak'),('peak',phase=='peak'),('post_peak',phase=='post_peak'),
                                           ('rising',target>oneback),('falling',target<oneback),('unchanged',target==oneback)]:
                            u=keep&mask
                            out=dict(fold=f,station=s,cohort=co,model=model,h=h+1,phase=label,n=u.sum(),n_distinct_pulses=len(set(event[u])-{-1}),
                                     obs_mean=mean(target[u]),bias=mean(bias[u,j]),MAE=mean(ae[u,j]),persistence_MAE=mean(np.abs(last[u]-target[u])))
                            rows.append(out)
        print('verified',f,flush=True)
    assert len(check)==4*8*4*2*3
    write(rows,'limbs')
    z=pd.DataFrame(rows)
    sm=z.groupby(['model','cohort','phase','h']).agg(cells=('MAE','count'),n_targets=('n','sum'),MAE=('MAE','mean'),bias=('bias','mean'),obs=('obs_mean','mean'),persistence_MAE=('persistence_MAE','mean')).reset_index()
    write(sm,'limbs_summary')
    def norm(x):
        a=rankdata(np.array(x).T,axis=1);a-=a.mean(axis=1,keepdims=True)
        return a/np.sqrt((a*a).sum(axis=1,keepdims=True))
    ref=load('robustness').set_index(['descriptor','cohort','model','outcome'])
    desc=load('station_features').query('cohort=="common"').set_index('station')
    for desc_key in ['raw_rho_12','flash_Q','flash_Cl','event_90_12']:
        X=[b_desc[desc_key,s] for s in S]
        for s,val in zip(S,X):np.testing.assert_allclose(val[0],desc.loc[s,desc_key],rtol=1e-8)
        for co in ['common','station']:
            for model in M+['Persistence']:
                Y=[b_drop[co,model,s] for s in S]
                for subset,idx in [('all',np.arange(8)),('no_Fletchers',np.array([i for i,s in enumerate(S) if s!='Fletchers']))]:
                    rho=(norm(np.array(X)[idx])*norm(np.array(Y)[idx])).sum(axis=1)
                    if model!='Persistence':
                        match=ref.loc[(desc_key,co,model,'drop_NSE')]
                        np.testing.assert_allclose(rho[0],match['spearman' if subset=='all' else 'no_Fletchers'],atol=1e-8)
                    assert np.isfinite(rho).all()
                    lo,hi=np.percentile(rho[1:],[2.5,97.5])
                    results.append(dict(descriptor=desc_key,cohort=co,model=model,subset=subset,rho=rho[0],rho_lo=lo,rho_hi=hi))
    write(results,'block_associations')
    print(pd.DataFrame(results).query('cohort=="common" and subset=="all" and (descriptor=="raw_rho_12" or model=="CNN_GRU")').round(3).to_string(index=False))
    print(sm.query('cohort=="common" and model=="CNN_GRU" and h==12').round(2).to_string(index=False))
if __name__=='__main__':fit()
