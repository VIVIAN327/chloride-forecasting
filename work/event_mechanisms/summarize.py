"""Summarize station metrics, sensitivity analyses and matched events after per-run scoring."""
from classify import *
from pathlib import Path
KEYS=['fold','station','cohort','alignment','scenario','group','h','model']
METRICS=['MAE','bias','RMSE','skill_vs_persistence']
def seed_average():
    all_dfs=[]
    for fold in FOLDS:
        for station in STATIONS:
            z=pd.read_csv(D/'computed'/f'{fold}_{station}.csv.gz')
            g=z.groupby(KEYS,sort=False)
            assert (g.n_hours.nunique()==1).all()
            means=g[METRICS+['obs_mean']].mean().join(g[METRICS].std().add_suffix('_seed_sd'))
            for k in ['n_hours','n_runs_or_episodes']:means[k]=g[k].first()
            means['n_runs']=g.size()
            means=means.reset_index()
            all_dfs.append(means)
    v=pd.concat(all_dfs,ignore_index=True)
    v.to_csv(D/'station_fold.csv.gz',index=False,float_format='%.11g')
    return v

def aggregate(v):
    # Pooled means preserve the number of site-hours, not the number of random seeds.
    z=v.copy()
    for k in ['MAE','bias','obs_mean']:
        z[k+'_sum']=z[k]*z.n_hours
    z['n_cells']=(z.n_hours>0).astype(int)
    for by,fn in [([], 'network'),(['station'],'station'),(['fold'],'annual')]:
        keys=by+KEYS[2:]
        data=z if len(by)==0 else z[z.scenario.isin(['ALL','W10','C90'])]
        g=data.groupby(keys,sort=False)
        sums=g[['MAE_sum','bias_sum','obs_mean_sum','n_cells','n_hours','n_runs_or_episodes']].sum()
        valid=sums.n_hours.replace(0,np.nan)
        sums['MAE']=sums.MAE_sum/valid
        sums['mean_bias']=sums.bias_sum/valid
        sums['observed_mean']=sums.obs_mean_sum/valid
        sums['equal_cell_MAE']=g.MAE.mean()
        sums['equal_cell_bias']=g.bias.mean()
        sums['min_cell_h']=g.n_hours.min()
        sums['max_cell_h']=g.n_hours.max()
        sums=sums.drop(columns=['MAE_sum','bias_sum','obs_mean_sum']).reset_index()
        base=sums.loc[sums.model=='Persistence',[*keys[:-1],'MAE']].rename(columns={'MAE':'persistence_MAE'})
        sums=sums.merge(base,on=keys[:-1],validate='many_to_one')
        sums['skill_vs_persistence']=1-sums.MAE/sums.persistence_MAE.replace(0,np.nan)
        sums.to_csv(D/(fn+'.csv'),index=False,float_format='%.10g',encoding='utf-8-sig')
        selected=sums[sums.alignment=='same_target'].copy()
        piv=selected.pivot(index=[k for k in keys if k!='h'],columns='h',values=['MAE','mean_bias','n_hours','equal_cell_MAE'])
        piv.columns=[col+'_'+str(h) for col,h in piv.columns]
        assert (piv.n_hours_1==piv.n_hours_5).all() and (piv.n_hours_1==piv.n_hours_12).all()
        piv=piv.rename(columns={'n_hours_1':'n_hours'}).drop(columns=['n_hours_5','n_hours_12'])
        piv['MAE_change_1_12']=piv.MAE_12-piv.MAE_1
        piv['slope_1_5']=(piv.MAE_5-piv.MAE_1)/4
        piv['slope_5_12']=(piv.MAE_12-piv.MAE_5)/7
        piv['early_minus_late']=piv.slope_1_5-piv.slope_5_12
        piv.reset_index().drop(columns='alignment').to_csv(D/(fn+'_matched.csv'),index=False,float_format='%.10g',encoding='utf-8-sig')
    pairs=pd.read_csv(D/'Cl_event_pairs.csv.gz')
    pairs['rise_minus_fall']=pairs.MAE_rise-pairs.MAE_fall
    g=pairs.groupby(['cohort','model','h'])
    out=g[['MAE_rise','MAE_fall','bias_rise','bias_fall','rise_minus_fall']].mean()
    out['n_events']=g.size()
    out['n_station_years']=g.apply(lambda p:len(p[['station','fold']].drop_duplicates()),include_groups=False)
    out.to_csv(D/'Cl_event_paired_mean.csv',float_format='%.10g',encoding='utf-8-sig')
if __name__=='__main__':
    assert (D/'verified.json').exists()
    aggregate(seed_average())
