from hydro import *
from urban import subset_map
def signatures():
    g=load('annual_features').merge(load('urban_inputs')[['station','urban_pct','area_km2']],on='station',validate='many_to_one')
    g['raw_tau_cap336_h']=g.raw_tau_e_h.fillna(336)
    g['anomaly_tau_cap336_h']=g.anomaly_tau_e_h.fillna(336)
    col=['raw_rho_12','anomaly_rho_12','raw_area72_h','anomaly_area72_h','raw_tau_cap336_h','anomaly_tau_cap336_h','change_rho_1','Nov_Apr_rho_12','May_Oct_rho_12','flash_Cl','flash_Q','flash_Q_budget','flash_daily_Cl','flash_daily_Q','event_90_12','event_95_12','event_90_6','event_90_24','absHI_raw24','absHI_raw12','absHI_raw36','absHI_budget24','signed_HI','urban_pct','area_km2','Cl_sd','Cl_CV']
    shifts=[]
    for co in ['station','common']:
        v=g[['fold','station']+col].copy()
        for k in ('rho_12','flash_Cl','flash_Q'):v['matched_'+k]=g[co+'_'+k]
        v['cohort']=co
        shifts.append(v)
    g=pd.concat(shifts,ignore_index=True)
    assert not g.isna().any().any(),g.isna().sum()
    return g
def skills():
    z=[]
    for f in F:
        a=pd.read_csv(E/'scores'/f'{f}_station_summary.csv').query('part=="test" and subset=="all" and h in [1,5,12] and model in @M')
        cols=['n','NSE','MAE','MAE_skill','MSE_skill','nMAE','r2']
        z.append(a.set_index(['fold','station','cohort','model','h'])[cols].unstack())
    a=pd.concat(z);a.columns=['_'.join([j,str(k)]) for j,k in a.columns]
    a=a.reset_index()
    out=a.copy()
    out['drop_NSE']=a.NSE_1-a.NSE_12
    out['early_rate']=(a.NSE_1-a.NSE_5)/4
    out['late_rate']=(a.NSE_5-a.NSE_12)/7
    out['early_minus_late']=out.early_rate-out.late_rate
    out['rise_nMAE']=a.nMAE_12-a.nMAE_1
    out['drop_r2']=a.r2_1-a.r2_12
    out['rise_MAE']=a.MAE_12-a.MAE_1
    out['gain_MAE_skill']=a.MAE_skill_12-a.MAE_skill_1
    keys=['station','cohort','model']
    agg=out.query('fold!="fixed"').drop(columns='fold').groupby(keys,as_index=False).mean()
    agg['fold']='equal_year'
    for j in ['n_1','n_5','n_12']:agg[j]*=4
    out=pd.concat([out,agg],ignore_index=True)
    tab=pd.read_csv(E/'intervals/rolling_decline.csv').query('station!="network" and block_h==168 and stat=="NSE" and model in @M')
    m=agg.merge(tab,on=keys,validate='one_to_one',suffixes=('','_b'))
    for u,v in [('drop_NSE','drop_1_12'),('early_rate','rate_early'),('late_rate','rate_late'),('early_minus_late','early_minus_late_b')]:
        np.testing.assert_allclose(m[u],m[v],atol=1e-9)
    assert len(m)==64
    write(out,'skills');return out
def assoc():
    sig=signatures();sk=skills()
    ids=['station','cohort','fold']
    xx=[i for i in sig.columns if i not in ids]
    yy=['drop_NSE','rise_nMAE','early_rate','late_rate','early_minus_late','MAE_skill_12','MSE_skill_12','MAE_12','drop_r2','gain_MAE_skill']
    pd.testing.assert_frame_equal(sig[ids].sort_values(ids).reset_index(drop=True),sk[sk.fold!='equal_year'][ids].drop_duplicates().sort_values(ids).reset_index(drop=True))
    def combined(mask):
        return [a[a.fold.isin(mask)].drop(columns='fold').groupby(keys)[c].mean().loc[S] for a,keys,c in [(sg,'station',xx),(scores,['station','model'],yy)]]
    def col(z):
        a=z-z.mean(axis=0);return a/np.sqrt((a*a).sum(axis=0))
    ss=subset_map();rows=[];tab=[]
    for co in ('common','station'):
        sg=sig[sig.cohort==co]
        scores=sk[sk.cohort==co]
        for label in ['equal_year',*F]+['exclude_'+f for f in F[1:]]+['other_years_vs_'+f for f in F[1:]]:
            if label in F: xx1,yy1=combined([label])
            elif label=='equal_year':xx1,yy1=combined(F[1:])
            else:
                omit=label.split('_')[-1]
                xx1,yy1=combined([e for e in F[1:] if e!=omit])
                if label.startswith('other'):yy1=combined([omit])[1]
            if label=='equal_year':
                z=xx1.reset_index();z['cohort']=co;tab.append(z)
            for sub,st in ss.items():
                if label!='equal_year' and sub!='all':continue
                X=xx1.loc[st].values
                Y=yy1.unstack().loc[st]
                A=col(X).T@col(Y.values)
                Rho=col(rankdata(X,axis=0)).T@col(rankdata(Y.values,axis=0))
                for k,j in enumerate(xx):
                    for l,(met,model) in enumerate(Y.columns):
                        rows.append(dict(fold=label,cohort=co,subset=sub,n_sites=len(st),model=model,descriptor=j,outcome=met,spearman=Rho[k,l],pearson=A[k,l]))
    rows=pd.DataFrame(rows)
    write(rows,'associations')
    write(pd.concat(tab),'station_features')
    results=[]
    for co in ('common','station'):
        w=rows[(rows.cohort==co)]
        def embed(g,prefix):
            return g.groupby(['descriptor','outcome','model']).spearman.agg(['min','max']).add_prefix(prefix)
        main=w.query('fold=="equal_year" and subset=="all"').set_index(['descriptor','outcome','model'])[['spearman','pearson']]
        for name,mask in [('LOO_',w.subset.str.startswith('without_')),('disjoint_',w.subset.isin(['disjoint_Hwy10','disjoint_Cataract'])),('year_',w.fold.isin(F[1:])),('omit_year_',w.fold.str.startswith('exclude_')),('other_years_',w.fold.str.startswith('other_'))]:
            main=main.join(embed(w[mask],name))
        for name,mask in [('no_Fletchers',w.subset=='without_Fletchers'),('fixed',w.fold=='fixed')]:
            main=main.join(w.loc[mask].set_index(['descriptor','outcome','model'])[['spearman']].rename(columns={'spearman':name}))
        main['cohort']=co
        results.append(main.reset_index())
    res=pd.concat(results)
    write(res,'robustness')
    print(res.query('outcome=="drop_NSE" and cohort=="common" and model=="CNN_GRU" and descriptor in ["raw_rho_12","anomaly_rho_12","flash_Q","flash_Cl","event_90_12","absHI_raw24","signed_HI","urban_pct","area_km2"]').round(3).to_string(index=False))
if __name__=='__main__':assoc()
