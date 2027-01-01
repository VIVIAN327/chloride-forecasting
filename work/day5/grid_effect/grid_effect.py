"""Does the MGCC weather caveat change the existing nine-seed error contrast?"""
from pathlib import Path
import sys,hashlib,json,numpy as np,pandas as pd
V=Path(__file__).resolve().parent
W=V.parents[1];D=W/'event_mechanisms'/'rainfall'
O=W.parent/'outputs'/'Day5_Supplementary'/'Grid_effect'
O.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(W/'day3'))
import evaluate as ev
assert ev.sha(ev.FEAT)==ev.FH and ev.SEEDS==[42,43,45,46,47,48,49,50,51]
s=pd.read_csv(W/'reextract'/'data'/'station_grid.csv',index_col='station')
w=pd.read_csv(D/'water_hourly_UTC.csv.gz',parse_dates=['hour_start_est','time_end_utc']).set_index('hour_start_est')
assert (w.time_end_utc.dt.tz_localize(None)==w.index+pd.Timedelta(hours=6)).all()
models=['CNN_GRU','AR48','Persistence']
modes=['L20','MGCC_north','omit_MGCC','MGCC_only','MGCC_only_north']
cats=['low','liquid_only','melt_only','mixed']
ref=pd.read_csv(D/'paired_intervals.csv').query('model in @models and cohort=="common" and metric=="MAE12"')
old=pd.read_csv(D/'network.csv').query('cohort=="common" and model in @models')
rows=[];bands=[];changes=[];transitions=[];sources={}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def summarize(x):
    z=x[1:][np.isfinite(x[1:])]
    lo,hi=np.quantile(z,[.025,.975]) if len(z)>=1900 else [np.nan,np.nan]
    return dict(estimate=x[0],lo=lo,hi=hi,valid_draws=len(z))
for days in [7,14]:
    rng=np.random.default_rng(246801+days)
    total=0; common_n=0
    n=364//days
    for fold in ev.FOLDS[1:]:
        u,z=ev.window(fold,'test')
        contributions=np.zeros((n,len(modes),4,1+len(models)))
        draw=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=2000)])
        origins=None
        for st in ev.SITES:
            file=D.parent/'computed'/f'{fold}_{st}.npz'
            sources[file.name]=sha(file)
            with np.load(file,allow_pickle=False) as ar:
                ix=ar['common_target'];site=ar['model'].tolist()
                errors=ar['common_AE12'][:,[site.index(x) for x in models]]
            assert ix.min()>=u and ix.max()<z and np.isfinite(errors).all()
            if origins is None:origins=ix
            assert np.array_equal(ix,origins)
            g=w.loc[ev.G[ix]]
            def label(key):
                assert g[[key+'_liquid',key+'_melt']].notna().all().all()
                return (g[key+'_liquid'].to_numpy()>=.2).astype('int32')+2*(g[key+'_melt'].to_numpy()>=.1)
            base=label(s.loc[st,'grid_id'])
            other=label(f"{s.loc['MGCC','grid_lat']+.1:.1f}N_{-s.loc['MGCC','grid_lon']:.1f}W") if st=='MGCC' else base
            if st=='MGCC' and days==7:
                for a in range(4):
                    for c in range(4):
                        transitions.append(dict(fold=fold,original=cats[a],north=cats[c],n=int(((base==a)&(other==c)).sum())))
            cells=np.c_[np.ones(len(ix)),errors]
            block=np.minimum((ix-u)//(days*24),n-1)
            for j,mode in enumerate(modes):
                if mode=='omit_MGCC' and st=='MGCC' or mode.startswith('MGCC_only') and st!='MGCC':continue
                code=other if mode.endswith('north') else base
                np.add.at(contributions[:,j],(block,code),cells)
        common_n+=len(origins)
        total=total+draw@contributions.reshape(n,-1)
    v=total.reshape(2001,len(modes),4,-1)
    assert list(v[0,:,:,0].sum(axis=-1))==[common_n*8,common_n*8,common_n*7,common_n,common_n]
    mae=v[:,:,:,1:]/np.where(v[:,:,:,0:1]>0,v[:,:,:,0:1],np.nan)
    for j,mode in enumerate(modes):
        for k,model in enumerate(models):
            for cat,group in enumerate(cats):
                y=mae[:,j,cat,k]
                count=int(v[0,j,cat,0])
                if j<2:
                    r=old[(old.scenario==mode)&(old.category==group)&(old.model==model)].iloc[0]
                    assert int(r.n)==count
                    np.testing.assert_allclose(y[0],r.MAE12,rtol=1e-8)
                for a in ([None] if cat<2 else [None,1]):
                    x=y if a is None else y-mae[:,j,a,k]
                    q=summarize(x);base='none' if a is None else cats[a]
                    if j==0:
                        r=ref[(ref.days==days)&(ref.category==group)&(ref.model==model)&(ref.reference==base)].iloc[0]
                        np.testing.assert_allclose([q['estimate'],q['lo'],q['hi']],[r.estimate,r.lower95,r.upper95],rtol=1e-7,atol=1e-7)
                    bands.append(dict(days=days,scenario=mode,model=model,category=group,reference=base,n=count,**q))
            d=mae[:,j,2,k]-mae[:,j,1,k]
            base=3 if j==4 else 0
            if j not in (0,3):
                diff=d-(mae[:,base,2,k]-mae[:,base,1,k])
                changes.append(dict(days=days,scenario=mode,reference=modes[base],model=model,**summarize(diff)))
for name,x in [('Grid_classes',bands),('Contrast_changes',changes),('MGCC_reclassification',transitions)]:
    pd.DataFrame(x).to_csv(O/(name+'.csv'),index=False,float_format='%.10g',encoding='utf-8-sig')
summary=pd.DataFrame(bands).query('days==7 and category=="melt_only" and reference=="liquid_only" and model=="CNN_GRU"')
print(summary.to_string(index=False));print(pd.DataFrame(changes).query('days==7 and model=="CNN_GRU"').to_string(index=False))
r=pd.DataFrame(transitions);print('changed',r[r.original!=r.north].n.sum(),'of',r.n.sum())
ev.put(O/'QA.json',dict(status='PASS',station_year_hashes=sources,hourly_sha256=sha(D/'water_hourly_UTC.csv.gz'),common_targets=common_n,seed_list=ev.SEEDS,script_sha256=sha(V/'grid_effect.py')))

