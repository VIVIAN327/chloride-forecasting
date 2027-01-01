"""Use the frozen Day3 reader. Score separately before aggregating across random seeds."""
from classify import *
import time
DATA_DIR=D/'computed'
DATA_DIR.mkdir(exist_ok=True)
MAIN=('ALL','W10','C90')
def mae_summary(group,counts,y,A,B,sq):
    n=counts[:,None]
    def ratio(u,v):return np.divide(u,v,out=np.full_like(u,np.nan,dtype=float),where=v>0)
    scores={'MAE':ratio(A,n),'bias':ratio(B,n),'RMSE':np.sqrt(ratio(sq,n)),
            'skill_vs_persistence':1-ratio(A,A[:,:1])}
    j=np.arange(len(group)).repeat(len(RUNS))
    df=group.iloc[j].reset_index(drop=True)
    for col in ['model','seed']:df[col]=np.tile(RUN_KEYS[col].to_numpy(),len(group))
    for col,r in scores.items():df[col]=r.ravel()
    return df
def main():
    all_support=[];events=[];check=[];meta=[];timeline=[];event_pairs=[]
    begin=time.time()
    for fold in FOLDS:
        lo,hi=e.window(fold,'test')
        for i,station in enumerate(STATIONS):
            u,y,p=predictions(fold,i)
            labels,flags,identity,info=classes(fold,i,events)
            err=p-y[:,:,None]
            run_rows=[]
            ids=np.arange(lo,hi)
            main_ids=np.flatnonzero([s in MAIN for s,g in labels])
            zdata={}
            for cohort,keep in [('station',np.ones(len(u),bool)),('common',e.COMMON[u])]:
                targetsets=[u[keep]+h-1 for h in HS]
                same=np.intersect1d(np.intersect1d(targetsets[0],targetsets[1]),targetsets[2])
                assert len(same)>0
                info[cohort+'_origin']=np.isin(ids,u[keep])
                info[cohort+'_matched_target']=np.isin(ids,same)
                zdata[cohort+'_target']=same
                zdata[cohort+'_group']=flags[same-lo][:,main_ids]
                for matched in [False,True]:
                    for j,h in enumerate(HS):
                        select=np.searchsorted(u,same-h+1) if matched else np.flatnonzero(keep)
                        ti=u[select]+h-1
                        if matched:assert np.array_equal(ti,same) and keep[select].all()
                        yy=y[select,j]
                        rr=err[select,j,:]
                        d=ti-lo
                        np.testing.assert_array_equal(yy,e.C[ti,i])
                        if matched:
                            ae=np.stack([np.abs(rr[:,RUNIDX[model]]).mean(axis=1) for model in MODELS],axis=1)
                            bias=np.stack([rr[:,RUNIDX[model]].mean(axis=1) for model in MODELS],axis=1)
                            zdata[cohort+'_AE'+str(h)]=ae
                            zdata[cohort+'_bias'+str(h)]=bias
                            # Equal weight for fully represented high-Cl events with both limbs available.
                            rv=info.event_id.to_numpy()[d]
                            ph=info.phase.to_numpy()[d]
                            rise=np.flatnonzero(ph=='rising')
                            fall=np.flatnonzero(ph=='falling')
                            for no in np.intersect1d(rv[rise],rv[fall]):
                                up=rise[rv[rise]==no];down=fall[rv[fall]==no]
                                for jmodel,model in enumerate(MODELS):
                                    event_pairs.append(dict(fold=fold,station=station,cohort=cohort,h=h,event_id=no,
                                        model=model,n_rise=len(up),n_fall=len(down),MAE_rise=ae[up,jmodel].mean(),
                                        MAE_fall=ae[down,jmodel].mean(),bias_rise=bias[up,jmodel].mean(),bias_fall=bias[down,jmodel].mean()))
                        select_groups=np.arange(len(labels)) if matched else main_ids
                        mask=flags[d][:,select_groups].T
                        weights=mask.astype(float)
                        n=mask.sum(axis=1)
                        aa=weights@np.abs(rr)
                        bb=weights@rr
                        rms=weights@(rr**2)
                        mu=(weights@yy)/np.where(n>0,n,np.nan)
                        rows=[]
                        for k,num in enumerate(select_groups):
                            scenario,group=labels[num]
                            counts=np.unique(identity[d[mask[k]],num]).size
                            labels_one=dict(fold=fold,station=station,cohort=cohort,
                                alignment='same_target' if matched else 'all_origins',h=h,scenario=scenario,group=group)
                            rows.append(dict(**labels_one,n_hours=n[k],n_runs_or_episodes=counts,obs_mean=mu[k]))
                        all_support.extend(rows)
                        group=pd.DataFrame(rows)
                        frame=mae_summary(group,n,yy,aa,bb,rms)
                        run_rows.append(frame)
                        if not matched:
                            check.append(frame[frame.scenario=='ALL'])
                assert (zdata[cohort+'_group'][:,:1]).all()
            zdata['main_scenario_group']=np.array(labels)[main_ids]
            zdata['model']=np.array(MODELS)
            np.savez_compressed(DATA_DIR/f'{fold}_{station}.npz',**zdata)
            result=pd.concat(run_rows,ignore_index=True)
            result.to_csv(DATA_DIR/f'{fold}_{station}.csv.gz',index=False,float_format='%.12g',compression={'method':'gzip','compresslevel':1})
            meta.append(dict(fold=fold,station=station,own_h=len(u),common_h=int(e.COMMON[u].sum()),
                        own_paired_h=len(zdata['station_target']),common_paired_h=len(zdata['common_target'])))
            timeline.append(info)
            print(fold,station,'seconds',round(time.time()-begin,1),flush=True)
    pd.DataFrame(meta).to_csv(D/'cohort_counts.csv',index=False)
    pd.DataFrame(events).to_csv(D/'Cl_episodes.csv',index=False)
    pd.DataFrame(event_pairs).to_csv(D/'Cl_event_pairs.csv.gz',index=False,float_format='%.12g')
    pd.DataFrame(all_support).to_csv(D/'support.csv',index=False,float_format='%.12g')
    pd.concat(timeline,ignore_index=True).to_csv(D/'hourly_classification.csv.gz',index=False,float_format='%.11g',compression={'method':'gzip','compresslevel':1})
    # Match every model/seed/lead to the existing all-origin scores.
    ref=[]
    for fold in FOLDS:
        for seed in [0,*e.SEEDS]:
            old=pd.read_csv(e.SC/f'{fold}_{seed}.csv')
            ref.append(old[(old.part=='test')&(old.subset=='all')&old.h.isin(HS)])
    index=['fold','station','cohort','model','seed','h']
    x=pd.concat(check).set_index(index).sort_index()
    y=pd.concat(ref).set_index(index).sort_index()
    assert x.index.equals(y.index) and len(x)==4*8*39*2*3
    qc={}
    for k,v in [('n_hours','n'),('MAE','MAE'),('bias','mean_bias'),('RMSE','RMSE'),('skill_vs_persistence','MAE_skill')]:
        np.testing.assert_allclose(x[k],y[v],atol=1e-8,rtol=1e-9)
        qc[k]=abs(x[k]-y[v]).max()
    print('Day3 verification',len(x),qc,flush=True)
    (D/'verified.json').write_text(json.dumps(dict(n_comparisons=len(x),n_verified_predictions=len(DIGEST),
        features_sha256=e.EXP['source_sha256'],max_diff={k:float(v) for k,v in qc.items()},
        environment=dict(numpy=np.__version__,pandas=pd.__version__,python=sys.version)),indent=2),encoding='utf8')
if __name__=='__main__':main()
