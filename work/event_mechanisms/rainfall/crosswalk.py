"""Check temporal alignment and isolate the change caused by subtracting snowfall at fixed threshold."""
from liquid_scores import *

def check():
    w=pd.read_csv(D/'water_hourly_UTC.csv.gz',parse_dates=['hour_start_est']).set_index('hour_start_est')
    rows=[];controls=[]
    for cell in CELLS:
        p=w[cell+'_tp'].loc[(w.index>=T0)&(w.index<TEND)]
        for delta in [-1,0,1]:
            s=w[cell+'_sf'].shift(delta).reindex(p.index)
            assert s.notna().all()
            r=p-s
            controls.append(dict(cell=cell,snowfall_shift_hours=delta,n=len(p),
                n_below_minus011=int((r<-.11).sum()),min_residual_mm=r.min(),sum_negative_mm=-r[r<0].sum()))
    ctrl=pd.DataFrame(controls)
    ctrl.to_csv(D/'time_shift_controls.csv',index=False)
    assert (ctrl.loc[ctrl.snowfall_shift_hours==0,'n_below_minus011']==0).all()
    for f in FOLDS:
        for station in NAMES:
            ts,start,z,c=vals(f,station,w)
            with np.load(PARENT/'computed'/f'{f}_{station}.npz') as archive:
                assert archive['model'].tolist()==MODELS
                for cohort in ['common','station']:
                    ix=archive[cohort+'_target']-start
                    errors={h:archive[cohort+'_AE'+str(h)] for h in HS}
                    old=c['W10_prev'][ix];new=c['L10'][ix]
                    assert np.isin(old-new,[0,1]).all() and (old//2==new//2).all()
                    for k,t in sorted(set(zip(old,new))):
                        mask=(old==k)&(new==t)
                        idx=ix[mask]
                        for j,m in enumerate(MODELS):
                            rows.append(dict(cohort=cohort,model=m,old=['low','precip_only','melt_only','mixed'][k],
                                     new=LABELS[t],n=len(idx),n_SF_ge010=int((z.sf.iloc[idx]>=.1).sum()),
                                     **{'AE'+str(h):errors[h][mask,j].sum() for h in HS}))
    out=pd.DataFrame(rows).groupby(['cohort','model','old','new'],as_index=False).sum(numeric_only=True)
    for h in HS:
        out['MAE'+str(h)]=out.pop('AE'+str(h))/out.n
    out.to_csv(D/'class_switch.csv',index=False,float_format='%.12g')
    print(out.query("cohort=='common' and model=='CNN_GRU'").round(3).to_string(index=False))
    print(ctrl.to_string(index=False))
    net=pd.read_csv(D/'network.csv')
    for k in ['old','new']:
        name='W10_prev' if k=='old' else 'L10'
        a=net[net.scenario==name]
        x=out.assign(category=out[k].replace({'precip_only':'liquid_only'}),absvals=out.MAE12*out.n)
        keys=['cohort','category','model']
        x=x.groupby(keys,as_index=False)[['n','absvals']].sum()
        x=a.merge(x,on=keys,validate='1:1')
        assert len(x)==56 and (x.n_x==x.n_y).all()
        np.testing.assert_allclose(x.MAE12,x.absvals/x.n_x)
if __name__=='__main__':check()
