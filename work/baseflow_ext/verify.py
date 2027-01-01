"""Independently audit Day 2 and evaluate four annual hydrological windows.

Run python -B work/baseflow_ext/verify.py. Writes only next to this script.
Inputs are fixed local data and reference result tables. No prediction model
is imported, loaded or fit. The only dependencies are NumPy and pandas.
"""
from pathlib import Path
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import json, hashlib
from itertools import product
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
W = D.parent
R = W/"rebuild"
E = W/"reextract/data"
SITES = ["MGCC","Old Derry","Levi","Fletchers","Belfountain","Silver","Cataract","Hwy10"]
WSC = {"Silver":"02HB008","Cataract":"02HB001"}
MSET = {"shared_050":.5,"shared_065":.65,"shared_080":.8}
def inland_id(cell):
    # One grid cell north of the MGCC assignment, at the same longitude.
    lat,lon = cell.split('N_')
    return f'{float(lat)+.1:.1f}N_{lon}'
FOLDS = ["fixed","y2017","y2018","y2019","y2020"]
T = pd.date_range("2015-03-31 10:00","2021-04-07 23:00",freq="h")
H = pd.Timedelta(hours=1)
NBOOT = 2000
SEED = 61473
HASHES = {}
SAVED = {}
BASE = dict(main={},antecedent_24={"ante":24},antecedent_72={"ante":72},
            **{"threshold_0.03":{"threshold":.03},"threshold_0.10":{"threshold":.10}},
            hour_minus1={"shift":-1},hour_plus1={"shift":1},stricter_Q={"strict":True},
            no_block_monotonicity={"monotone":False},duration_48={"length":48})
EXTRA = {"antecedent_96":{"ante":96},"ante72_dur48":{"ante":72,"length":48},
         "hourly_nonincreasing":{"hourly":True},"low_cumulative":{"cum":True}}


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as fp:
        for block in iter(lambda:fp.read(524288),b""):
            h.update(block)
    return h.hexdigest()


def source(p):
    HASHES[p.relative_to(W).as_posix()] = digest(p)
    return p


def read(p, **kw):
    return pd.read_csv(source(p),float_precision="round_trip",**kw)


def save(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(D/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.13g")
    SAVED[name] = len(df)
    return df


def hourly(p):
    df = read(p,index_col=0,parse_dates=[0])
    check(df.index.is_unique and df.index.is_monotonic_increasing and T.isin(df.index).all(),p)
    return df.loc[T]


def folds():
    verified = json.loads(source(W/"day3/experiment.json").read_text(encoding="utf8"))["design"]
    for f in FOLDS:
        if f=="fixed":
            lo,mid,end = pd.Timestamp("2018-11-10 04:00"),pd.Timestamp("2019-06-18 03:00"),T[-1]+H
        else:
            year = int(f[1:])
            lo,mid,end = [pd.Timestamp(y,4,1) for y in (year-1,year,year+1)]
        spec = verified[f]
        check((str(lo),str(mid),str(end))==(spec["validation_start"],spec["test_start"],
                                            spec["test_stop_exclusive"]),f)
        yield f,int(T.searchsorted(lo)),int(T.searchsorted(mid)),int(T.searchsorted(end))


def load():
    x,q,n = [hourly(R/(v+".csv")) for v in ("features","budget_Q","counts")]
    check(HASHES["rebuild/features.csv"]==json.loads((W/"day3/experiment.json").read_text(encoding='utf8'))['source_sha256'],
          "Unexpected feature version")
    raw = read(E/"grid_hourly_signed.csv",index_col=0)
    raw.index=pd.to_datetime(raw.index,utc=True).tz_localize(None)
    check(raw.index.equals(T),"Unexpected UTC weather grid")
    grid = read(E/"station_grid.csv",index_col="station")
    for st in SITES:
        k=st+"_Q"
        assert (q[k].dropna()>0).all() and (x[st+"_Cl"].dropna()>0).all()
        if st in WSC:
            ws = hourly(W/"flow_fix"/f"hourly_{WSC[st]}.csv")
            np.testing.assert_allclose(ws.Q_m3s,q[k],rtol=1e-13,equal_nan=True)
            quality=ws.Q_strict_covered_m3s
        else:
            np.testing.assert_allclose(x[k],q[k],rtol=1e-13,equal_nan=True)
            quality=q[k].where(n[k]>=4)
        cell = grid.at[st,"grid_id"]
        weather={}
        for g in ([cell,inland_id(cell)] if st=="MGCC" else [cell]):
            p=raw[g+"_precip_signed_mm"].to_numpy().clip(min=0)
            sm=raw[g+"_snowmelt_mmwe"].to_numpy().clip(min=0)
            check(np.isfinite(p).all() and np.isfinite(sm).all(),g)
            weather[g]=(p,sm)
        yield st,x[st+"_Cl"].to_numpy(),q[k].to_numpy(),quality.to_numpy(),cell,weather


def windows(q,weather,start,stop,ante=48,threshold=.05,length=24,shift=0,monotone=True,
            hourly=False,cum=False):
    """Use a closed source interval at the left, open at the right.

    Local H denotes the hour beginning at H. With fixed EST, the weather
    increment has the UTC end label H + 6 hours. Reject missing values, and
    prohibit any shifted weather interval crossing the right boundary.
    """
    lo=max(start,start-shift)
    hi=min(stop,stop-shift,len(T)-6-shift)
    a,b=lo+6+shift,hi+6+shift
    p,sm=(arr[a:b] for arr in weather)
    dry=(p<threshold)&(sm+.02<threshold)
    edges=np.flatnonzero(np.r_[True,dry[1:]!=dry[:-1],True])
    rows=[]
    candidate=complete=0
    xx=np.arange(length,dtype=float)
    for left,right in zip(edges[:-1],edges[1:]):
        if not dry[left]:
            continue
        for j in range(left+ante,right-length+1,length):
            if cum and (sum(p[j-ante:j+length])>=.50 or sum(sm[j-ante:j+length])>=.50):
                continue
            candidate+=1
            i=lo+j
            y=q[i:i+length]
            if not (np.isfinite(y)&(y>0)).all():
                continue
            complete+=1
            z=np.median(y.reshape(4,-1),axis=1)
            slope=float(np.polyfit(xx,np.log(y),1)[0])
            accept=(slope<0 and z[-1]<z[0] and (not monotone or np.all(np.diff(z)<=1e-12))
                    and (not hourly or np.all(np.diff(y)<=1e-12)))
            last_end=T[i+length-1]+(6+shift)*H
            check(T[start]<=T[lo+left] and i+length<=stop and last_end<=T[stop-1]+6*H,
                  "Segment crosses boundary")
            rows.append(dict(spell_start=T[lo+left],first_hour=T[i],last_hour=T[i+length-1],
                             weather_end_utc=last_end,antecedent_h=j-left,n_hours=length,keep=bool(accept),
                             slope_h=slope,alpha_day=np.exp(24*slope),alpha_hour=np.exp(slope),
                             hourwise_decline=bool(np.all(np.diff(y)<=1e-12)),
                             first_block_median=z[0],last_block_median=z[-1],
                             max_p=p[left:j+length].max(),max_sm=sm[left:j+length].max(),
                             prior_and_window_P_mm=p[j-ante:j+length].sum(),
                             prior_and_window_SM_mm=sm[j-ante:j+length].sum()))
    return rows,candidate,complete


def summarize(rows,candidate,complete,rng=None):
    kept=[v for v in rows if v["keep"]]
    groups={}
    for r in kept:
        groups.setdefault(r["spell_start"],[]).append(r["slope_h"])
    slopes=np.array([np.median(v) for v in groups.values()])
    n=len(slopes)
    a=float(np.exp(np.median(slopes))) if n else np.nan
    stats=dict(candidates=candidate,complete_q=complete,retained_blocks=len(kept),dry_episodes=n,
               fewer_than_10=n<10,alpha_hour=a,alpha_day=a**24,
               episodes_Nov_Apr=sum(t.month<=4 or t.month>=11 for t in groups))
    if n>=10 and rng is not None:
        draws=np.median(rng.choice(slopes,size=(NBOOT,n),replace=True),axis=1)
        stats["episode_boot_low_d"],stats["episode_boot_high_d"]=np.exp(np.quantile(draws*24,[.025,.975]))
    return stats


def filter_q(q,a,M):
    """Independent flow recursion. Algebra uses two normalized coefficients."""
    check(0<a<1 and 0<M<1,"Invalid parameters")
    A=(1-M)*a/(1-M*a)
    B=M*(1-A)
    b=[]
    prev=None
    for v in q.tolist():
        if v!=v:
            prev=None
            b.append(np.nan)
        else:
            prev=M*v if prev is None else min(v,A*prev+B*v)
            b.append(prev)
    return np.array(b)


def measure(c,q,b):
    flow=np.isfinite(q)
    paired=flow&np.isfinite(c)
    check(np.array_equal(np.isfinite(b),flow),"Flow missingness differs")
    check(np.all(b[flow]>=0) and np.all(b[flow]<=q[flow]),"Nonphysical separated flow")
    # mg/L * m3/s = g/s. One hour at this rate contributes 3.6 kg.
    # Do not convert a mean hourly rate to a complete daily observation.
    y,u,v=c[paired],q[paired],b[paired]
    kg=y*u*3.6
    slow=y*v*3.6
    fast=y*(u-v)*3.6
    np.testing.assert_allclose(kg,slow+fast,atol=1e-9,rtol=1e-12)
    I=v.sum()/u.sum()
    F=slow.sum()/kg.sum()
    # Exact flow-weighted covariance identity on the paired support.
    r=v/u
    C=np.average(y,weights=u)
    corr=np.average((r-I)*(y-C),weights=u)/C
    check(abs(F-I-corr)<1e-12,"Covariance decomposition failed")
    return dict(n_Q=flow.sum(),n_Cl=np.isfinite(c).sum(),n_paired=len(y),n_hours=len(q),
                coverage=len(y)/len(q),BFI_all_Q=b[flow].sum()/q[flow].sum(),BFI_paired=I,
                base_fraction_flux=F,flux_minus_paired_BFI=F-I,covariance_over_mean=corr,
                mean_total_kg_day=kg.mean()*24,mean_base_kg_day=slow.mean()*24,
                mean_quick_kg_day=fast.mean()*24,paired_mass_kg=kg.sum(),
                max_mass_error_kg_h=np.abs(kg-slow-fast).max())


def held_out(rows,a,rng):
    """Flow-unselected weather windows. No decline screen in the test sample."""
    by_spell={}
    for r in rows:
        delta=np.log(r["last_block_median"]/r["first_block_median"])
        err=abs(delta-18*np.log(a))
        r.update(log_ratio=delta,estimated_log_ratio=18*np.log(a),flat_abs_log_error=abs(delta),
                 recession_abs_log_error=err,abs_log_error_difference=err-abs(delta))
        by_spell.setdefault(r["spell_start"],[]).append([abs(delta),err,delta])
    n=len(by_spell)
    item=dict(test_episodes=n,test_windows=len(rows),test_screened_declines=sum(v["keep"] for v in rows),
              below_10_test=n<10)
    if not n:
        return item
    x=np.array([np.mean(z,axis=0) for z in by_spell.values()])
    diff=x[:,1]-x[:,0]
    item.update(flat_mean_abs_log_err=x[:,0].mean(),decay_mean_abs_log_err=x[:,1].mean(),
                change_abs_log_err=diff.mean(),fraction_rising_windows=np.mean([r["log_ratio"]>0 for r in rows]),
                fraction_improved_spells=(diff<0).mean())
    if n>=10:
        boot=rng.choice(diff,size=(NBOOT,n),replace=True).mean(axis=1)
        item["change_boot_low"],item["change_boot_high"]=np.quantile(boot,[.025,.975])
    return item


def endmembers(y,u,b):
    out=[]
    z=np.isfinite(y*u)
    C,Q,B=y[z],u[z],b[z]
    for ratio in (.5,1.,2.):
        Cq=C*Q/(Q-B+ratio*B)
        Cb=Cq*ratio
        total=C*Q*3.6
        slow=Cb*B*3.6
        fast=Cq*(Q-B)*3.6
        residual=np.abs(slow+fast-total)
        check(residual.max()<1e-8,"Inconsistent endmember balance")
        out.append(dict(assumed_Cb_over_Cq=ratio,n_obs=len(C),fraction=slow.sum()/total.sum(),
                        mean_base_eq_kg_day=24*slow.mean(),mean_quick_eq_kg_day=24*fast.mean(),
                        mean_total_eq_kg_day=24*total.mean(),max_mass_residual_kg_h=residual.max()))
    return out


def blocks(c,q,b,bh):
    # Keep calendar blocks and gaps. Reuse the previous study's random
    # draw sequence to verify published conditional total-rate intervals.
    k=(len(c)+bh-1)//bh
    weights=np.random.default_rng(7737+bh).multinomial(k,np.full(k,1/k),size=NBOOT).astype(float)
    valid=np.isfinite(c*q)
    obs=np.column_stack([valid,c*q*86.4,c*b*86.4,q*valid,b*valid])
    sums=np.add.reduceat(np.nan_to_num(obs),np.arange(0,len(c),bh),axis=0)
    n,F,Fb,Q,B=(weights@sums).T
    check(np.all(n>0) and np.all(Q>0) and np.all(F>0),"Empty bootstrap")
    out=dict(block_h=bh,n_blocks=k,n_draws=NBOOT)
    for name,x in (("total_eq_kg_day",F/n),("base_eq_kg_day",Fb/n),("flux_share",Fb/F),
                   ("paired_BFI",B/Q),("flux_minus_paired_BFI",Fb/F-B/Q)):
        out[name+"_low"],out[name+"_high"]=np.quantile(x,[.025,.975])
    return out


def compare(reference, rows, index, columns, name):
    """Compare against saved tables only after completing the reanalysis."""
    a = read(R/reference).set_index(index).sort_index()
    b = pd.DataFrame(rows).set_index(index).sort_index()
    check(a.index.equals(b.index) and a.index.is_unique, f"{reference} support mismatch")
    result = []
    for col in columns:
        x,y = a[col].to_numpy(),b[col].to_numpy()
        np.testing.assert_allclose(x,y,rtol=6e-11,atol=2e-11,equal_nan=True,
                                   err_msg=f"{name}: {col}")
        result.append(dict(source=reference,field=col,n=len(a),max_abs_diff=np.nanmax(np.abs(x-y))))
    return result


def run():
    fits=[];parts=[];rates=[];held=[];held_windows=[];unc=[];mix=[];stress=[];cases=[]
    check_alpha=[];check_flux=[];check_ci=[]
    for i,(st,C,Q,qs,cell,weather) in enumerate(load()):
        print(st,flush=True)
        for j,(f,tr,te,end) in enumerate(folds()):
            key=dict(fold=f,station=st)
            q,c=Q[te:end],C[te:end]
            scenarios=dict(BASE if f=="fixed" else {v:BASE[v] for v in
                           ("main","antecedent_72","duration_48","stricter_Q")})
            if st=="MGCC":
                scenarios["MGCC_inland"]=dict(alt=inland_id(cell))
            scenarios.update(EXTRA)
            for name,kw0 in scenarios.items():
                kw=kw0.copy()
                g=kw.pop("alt",cell)
                strict=kw.pop("strict",False)
                rows,candidate,complete=windows(qs if strict else Q,weather[g],0,tr,**kw)
                rng=np.random.default_rng(SEED+100*i+j) if name=="main" else None
                stat=summarize(rows,candidate,complete,rng)
                if f=="fixed" and name not in EXTRA:
                    check_alpha.append(dict(station=st,scenario=name,**stat))
                fits.append(dict(**key,scenario=name,cell=g,train_stop_exclusive=T[tr],**stat))
                a=stat["alpha_hour"]
                if not np.isfinite(a):
                    continue
                if name=="main":
                    parts.extend(dict(**key,**r) for r in rows if r["keep"])
                    testrows=windows(Q,weather[g],te,end)[0]
                    test=held_out(testrows,a,np.random.default_rng(2*SEED+100*i+j))
                    held_windows.extend(dict(**key,**r) for r in testrows)
                    held.append(dict(**key,alpha_day=a**24,training_spells=stat["dry_episodes"],**test))
                pars=MSET if name=="main" else {"shared_065":.65}
                if f=="fixed" and name not in EXTRA:
                    pars=dict(MSET)
                for label,m in pars.items():
                    b=filter_q(Q[:end],a,m)
                    result=measure(c,q,b[te:end])
                    r=dict(**key,alpha_scenario=name,BFI_scenario=label,alpha_h=a,alpha_d=a**24,
                           BFImax=m,**result)
                    rates.append(r)
                    if f=="fixed" and name not in EXTRA:
                        check_flux.append(r)
                    if name=="main" and label=="shared_065":
                        # Truncation invariance for computed states, with a fixed
                        # alpha using only the outer training period.
                        for cut in (tr,te,te+24):
                            np.testing.assert_array_equal(b[:cut],filter_q(Q[:cut],a,m))
                        for bh in (168,336):
                            ci=blocks(c,q,b[te:end],bh)
                            unc.append(dict(**key,**ci))
                            if f=="fixed":
                                check_ci.append(dict(station=st,block_h=bh,flux_lb=ci["total_eq_kg_day_low"],
                                                     flux_ub=ci["total_eq_kg_day_high"]))
                    if name=="main" :
                        mix.extend(dict(**key,BFImax=m,**u) for u in endmembers(c,q,b[te:end]))
            if f=="fixed":
                for d,m in product([.93,.96,.98,.995],MSET.values()):
                    a=d**(1/24)
                    u=filter_q(Q[:end],a,m)[te:end]
                    stat=measure(c,q,u)
                    stress.append(dict(station=st,assumed_alpha_day=d,assumed_alpha_hour=a,BFImax=m,
                                      BFI=stat["BFI_all_Q"],base_allocation_fraction=stat["base_fraction_flux"],
                                      mean_base_equiv=stat["mean_base_kg_day"]))
    # No fitted result or selected window above uses the previous result files.
    checks=compare("alpha.csv",check_alpha,["station","scenario"],
                   ["candidates","complete_q","retained_blocks","dry_episodes","alpha_hour","alpha_day"],"fits")
    main=[dict(r,first_hour=str(r["first_hour"])) for r in parts if r["fold"]=="fixed"]
    checks+=compare("segments.csv",main,["station","first_hour"],
                    ["antecedent_h","n_hours","first_block_median","last_block_median",
                     "alpha_hour","alpha_day","max_p","max_sm"],"segments")
    checks+=compare("parameters.csv",check_flux,["station","alpha_scenario","BFI_scenario"],
                    ["alpha_h","alpha_d","BFImax","n_Q","n_paired","BFI_all_Q","BFI_paired",
                     "base_fraction_flux","mean_total_kg_day","mean_base_kg_day","mean_quick_kg_day"],"flux")
    checks+=compare("assumed_alpha.csv",stress,["station","assumed_alpha_day","BFImax"],
                    ["assumed_alpha_hour","BFI","base_allocation_fraction","mean_base_equiv"],"hypotheses")
    checks+=compare("flux_CI.csv",check_ci,["station","block_h"],["flux_lb","flux_ub"],"intervals")
    alpha=save(fits,"alpha_by_fold")
    save(parts,"selected_windows")
    alloc=save(rates,"allocations")
    save(stress,"fixed_alpha_grid")
    save(held,"dry_spell_transfer")
    save(held_windows,"dry_test_windows")
    save(unc,"sampling_intervals")
    mixes=save(mix,"concentration_examples")
    save(checks,"replay_checks")
    for f,st in product(FOLDS,SITES):
        x=alpha[(alpha.fold==f)&(alpha.station==st)].set_index("scenario")
        z=alloc[(alloc.fold==f)&(alloc.station==st)]
        main=z[(z.alpha_scenario=="main")].set_index("BFI_scenario")
        base=main.loc["shared_065"]
        e=mixes[(mixes.fold==f)&(mixes.station==st)&(mixes.BFImax==.65)].sort_values("assumed_Cb_over_Cq")
        check(len(e)==3 and np.isclose(e.fraction.iloc[1],base.base_fraction_flux),st)
        trial=z[z.BFI_scenario=="shared_065"]
        robust=trial[trial.alpha_scenario.isin(x[x.dry_episodes>=10].index)]
        s=x.loc["main"]
        cases.append(dict(fold=f,station=st,spells=s.dry_episodes,n_winter=s.episodes_Nov_Apr,
                    alpha_d=s.alpha_day,alpha_d_low=s.episode_boot_low_d,alpha_d_high=s.episode_boot_high_d,
                    n_Cl=base.n_Cl,n_Q=base.n_Q,n=base.n_paired,coverage=base.coverage,
                    rate_kg_d=base.mean_total_kg_day,mass_paired_kg=base.paired_mass_kg,
                    BFI_all=base.BFI_all_Q,BFI_same=base.BFI_paired,share=base.base_fraction_flux,
                    share_minus_BFI_pp=100*base.flux_minus_paired_BFI,
                    share_M050=main.loc["shared_050","base_fraction_flux"],
                    share_M080=main.loc["shared_080","base_fraction_flux"],
                    spread_M_pp=100*np.ptp(main.base_fraction_flux.to_numpy()),
                    spread_selection_pp=100*np.ptp(trial.base_fraction_flux.to_numpy()),
                    spread_selection_10plus_pp=(100*np.ptp(robust.base_fraction_flux.to_numpy())
                                               if len(robust)>=2 else np.nan),
                    ratio_half=e.fraction.iloc[0],ratio_double=e.fraction.iloc[2],
                    spread_ratio_pp=100*(e.fraction.iloc[2]-e.fraction.iloc[0])))
    save(cases,"summary")
    check(len(check_alpha)==81 and len(check_flux)==len(check_alpha)*len(MSET) and len(stress)==96 and
          len(check_ci)==16 and len(cases)==40,"Audit incomplete")
    summary=dict(method="Historical sensitivity and source identifiability, not groundwater tracer validation",
                 n_boot=NBOOT,seed=SEED,inputs=HASHES,files=SAVED,verified="PASS",
                 max_closure_error_kg_h=float(alloc.max_mass_error_kg_h.max()),
                 max_mixing_error_kg_h=float(mixes.max_mass_residual_kg_h.max()),
                 calendar_start=str(T[0]),calendar_end_exclusive=str(T[-1]+H),
                 script_sha256=digest(Path(__file__)))
    (D/"audit.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf8")
    print(SAVED)


if __name__=="__main__":
    run()
