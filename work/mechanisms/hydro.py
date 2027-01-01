"""Hourly hydrological signatures using strictly chronological test blocks. No fitting of forecast models."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
import hashlib,json,sys
import numpy as np,pandas as pd
from scipy.signal import find_peaks
from scipy.stats import rankdata
D=Path(__file__).resolve().parent
W=D.parent
E=W/'day3'
exp=json.loads((E/'experiment.json').read_text(encoding='utf-8-sig'))
S=exp['stations'];M=exp['models'];F=list(exp['design']);seeds=exp['seeds']
assert len(S)==8 and F==['fixed','y2017','y2018','y2019','y2020']
def write(obj,name):
    pd.DataFrame(obj).to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.11g')
def load(name):
    return pd.read_csv(D/(name+'.csv'))
def read(p):
    return pd.read_csv(p,index_col=0,parse_dates=True,float_precision='round_trip')
def sha(path):
    with open(path,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def med(a):
    return np.nanmedian(a) if np.isfinite(a).any() else np.nan
def mean(a):
    return np.nanmean(a) if np.isfinite(a).any() else np.nan
def cor(a,b):
    x=a-np.mean(a);y=b-np.mean(b);z=np.sqrt((x*x).sum()*(y*y).sum())
    return (x*y).sum()/z if z>0 else np.nan
def ranges(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
def validrun(z):
    i=np.arange(len(z));return i-np.maximum.accumulate(np.where(np.isfinite(z),-1,i))
def segment(f):
    p=exp['design'][f]
    i=p['train_hours']+p['validation_hours'];j=p['rows']
    return i,j
data=read(W/'rebuild/features.csv')
assert sha(W/'rebuild/features.csv')==exp['source_sha256']
clock=data.index
assert clock.equals(pd.date_range(clock.min(),clock.max(),freq='h'))
Qb=read(W/'rebuild/budget_Q.csv')
assert Qb.index.equals(clock)
def origins(f):
    a,b=segment(f);starts={}
    for s in S:
        path=(W/'rebuild/fit24' if f=='fixed' else E/'runs'/f/'42')/'predictions/test'/s/'CNN_GRU.npz'
        c=data[s+'_Cl'].to_numpy()
        with np.load(path,allow_pickle=False) as z:
            u=z['starts']
            indices=u[:,None]+np.arange(12)
            assert (z['issue_time']==clock[u].to_numpy()).all()
            np.testing.assert_allclose(z['actual'],c[indices],rtol=1e-10)
            np.testing.assert_allclose(z['last_chloride'],c[u-1],rtol=1e-10)
        ref=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(np.isfinite(c[a-1:b])&(c[a-1:b]>0),13).all(axis=1))+a
        np.testing.assert_array_equal(ref,u)
        starts[s]=u
    starts['common']=np.array(sorted(set.intersection(*(set(v) for v in starts.values()))))
    assert len(starts['common'])==exp['design'][f]['test_common']
    return starts
def acf(v,lags=336):
    # Include each lag only if the entire span has observations.
    run=validrun(v)
    result=[];n=[]
    for j in range(1,lags+1):
        ok=run[j:]>=j+1
        n.append(ok.sum())
        result.append(cor(v[:-j][ok],v[j:][ok]) if n[-1]>=100 else np.nan)
    return np.array(result),np.array(n)
def times(ac):
    q=np.flatnonzero(ac<=1/np.e)
    t=q[0]+1 if len(q) else np.nan
    out=dict(tau_e_h=t,tau_censored=int(not len(q)),rho_1=ac[0],rho_6=ac[5],rho_12=ac[11],rho_24=ac[23],rho_72=ac[71],rho_168=ac[167],
             area72_h=0.5+np.maximum(ac[:71],0).sum()+0.5*max(0,ac[71]))
    return out
def flash(v):
    m=np.isfinite(v[:-1])&np.isfinite(v[1:])
    return np.abs(np.diff(v)[m]).sum()/v[1:][m].sum() if np.any(m) else np.nan
def flash_daily(t,v):
    return flash(pd.Series(v,index=t).resample('D').sum(min_count=24).to_numpy()/24)
def high_events(c,p,d):
    thresh=np.nanquantile(c,p)
    ev=[];risk=0;raw=0;pruned=0;edge=0
    for lo,hi in ranges(np.isfinite(c)):
        risk+=max(hi-lo-2*d,0)
        groups=[]
        for aa,bb in ranges(c[lo:hi]>thresh):
            a,b=aa+lo,bb+lo
            if groups and a-groups[-1][1]<d:
                groups[-1][1]=b;groups[-1][2]=max(b-a,groups[-1][2])
            else:groups.append([a,b,b-a])
        for a,b,L in groups:
            raw+=1
            if L<2:
                pruned+=1;continue
            if a-lo<d or hi-b<d:
                edge+=1;continue
            peak=a+c[a:b].argmax()
            ev.append((a,b-1,peak,thresh))
    assert raw==len(ev)+edge+pruned
    return ev,dict(threshold_mgL=thresh,raw_clusters=raw,isolated_singletons=pruned,censored=edge,eligible_hours=risk,n_events=len(ev),events_per_1000h=len(ev)*1000/risk)
def hysteresis(q,c,window):
    # Nonoverlapping bounded hydrograph events, requiring two complete observed limbs.
    hi=np.nanquantile(q,.80);iqr=np.subtract(*np.nanquantile(q,[.75,.25]))
    events=[];peaklist=[]
    for lo,stop in ranges(np.isfinite(q)):
        zz=q[lo:stop]
        ids,_=find_peaks(zz,height=hi,prominence=np.maximum(iqr*.25,zz*.10),wlen=2*window+1)
        for peak in ids+lo:peaklist.append((peak,lo,stop))
    used=np.zeros(len(q),bool)
    for peak,lo,stop in sorted(peaklist,key=lambda z:(-q[z[0]],z[0])):
        row=dict(Q_p80=hi,peak=peak,Q_peak=q[peak],window=window)
        events.append(row)
        if peak-lo<window or stop-peak<=window:
            row.update(reason='edge_or_Q_gap');continue
        a=peak-np.argmin(q[peak-window:peak+1][::-1]);b=peak+np.argmin(q[peak:peak+window+1])
        row.update(start=a,end=b)
        if min(peak-a,b-peak)<3:
            row.update(reason='short_limb');continue
        base=max(q[a],q[b]);amp=q[peak]-base
        if amp<max(.25*iqr,.10*q[peak]) or q[peak]<q[a:b+1].max():
            row.update(reason='insufficient_or_secondary');continue
        mono=min((q[peak]-q[a])/np.abs(np.diff(q[a:peak+1])).sum(),(q[peak]-q[b])/np.abs(np.diff(q[peak:b+1])).sum())
        row.update(min_net_over_total_variation=mono)
        if mono<.60:
            row.update(reason='multi_peak');continue
        if used[a:b+1].any():
            row.update(reason='overlap');continue
        used[a:b+1]=True
        if not np.isfinite(c[a:b+1]).all():
            row.update(reason='Cl_gap');continue
        scale=np.ptp(c[a:b+1])
        if scale<1e-10:
            row.update(reason='constant_Cl');continue
        # First upward crossing from each outer endpoint, interpolating only between adjacent observations.
        qs=base+amp*np.arange(1,20)/20
        def cross(Q,C):
            ids=np.argmax(Q[:,None]>=qs,axis=0)
            assert (ids>0).all() and np.all(Q[ids]>Q[ids-1])
            return C[ids-1]+(C[ids]-C[ids-1])*(qs-Q[ids-1])/(Q[ids]-Q[ids-1])
        up=cross(q[a:peak+1],c[a:peak+1])
        down=cross(q[peak:b+1][::-1],c[peak:b+1][::-1])
        gaps=(up-down)/scale
        row.update(reason='used',HI=np.mean(gaps),absolute_HI=abs(np.mean(gaps)),mean_absolute_gap=np.abs(gaps).mean(),median_delta_C_mg_L=med(up-down),
                   Q_base=base,C_range=scale,C_peak_offset_h=int(c[a:b+1].argmax()+a-peak))
        assert abs(row['HI'])<=1.00001
    return events
def run():
    metrics=[];acrows=[];summary=[];events=[];hydro=[];hstats=[];auto=[];elig=[]
    for f in F:
        a,b=segment(f);t=clock[a:b];starts=origins(f)
        cold=np.asarray((t.month>=11)|(t.month<=4))
        for s in S:
            meta=dict(fold=f,station=s)
            c=data[s+'_Cl'].values[a:b];q=data[s+'_Q'].values[a:b];qb=Qb[s+'_Q'].values[a:b]
            row=dict(**meta,observed_C=np.isfinite(c).sum(),observed_Q=np.isfinite(q).sum(),hours=len(c),
                     flash_Cl=flash(c),flash_Q=flash(q),flash_Q_budget=flash(qb),flash_daily_Cl=flash_daily(t,c),
                     flash_daily_Q=flash_daily(t,q),Cl_sd=np.nanstd(c),Cl_CV=np.nanstd(c)/np.nanmean(c))
            anomaly=c-pd.Series(c,index=t).groupby(t.to_period('M')).transform('mean').to_numpy()
            change=np.diff(c,prepend=np.nan)
            series={'raw':c,'anomaly':anomaly,'change':change,'Nov_Apr':np.where(cold,c,np.nan),'May_Oct':np.where(~cold,c,np.nan)}
            for kind,z in series.items():
                ac,nn=acf(z)
                acrows.append(pd.DataFrame(dict(**meta,series=kind,lag_h=np.arange(1,len(ac)+1),pairs=nn,r=ac)))
                fields=times(ac)
                auto.append(dict(**meta,series=kind,**fields))
                if kind in ('raw','anomaly','change'):
                    for key in ('rho_12','area72_h','tau_e_h','rho_1'):
                        row[kind+'_'+key]=fields[key]
                else:row[kind+'_rho_12']=ac[11]
            for co in ('station','common'):
                u=starts[s if co=='station' else 'common']
                cs=data[s+'_Cl'].values;qs=data[s+'_Q'].values
                c0=cs[u-1];c12=cs[u+11]
                def FI(v):
                    z=v[u-1];y=v[u];m=np.isfinite(z)&np.isfinite(y)
                    return np.abs(z[m]-y[m]).sum()/y[m].sum()
                row[co+'_rho_12']=cor(c0,c12)
                row[co+'_flash_Cl']=FI(cs)
                row[co+'_flash_Q']=FI(qs)
                row[co+'_n']=len(u)
                elig.append(dict(**meta,cohort=co,n=len(u),first_origin=clock[u[0]],last_origin=clock[u[-1]],rho12=cor(c0,c12),
                                 Cl_sd12=np.std(c12),mean12=np.mean(c12),checksum=hashlib.sha256(np.asarray(u,'<i8').tobytes()).hexdigest()))
            for p,d in ((.90,12),(.90,6),(.90,24),(.95,12)):
                ev,stats=high_events(c,p,d)
                summary.append(dict(**meta,q=p,dry_separation_h=d,**stats))
                row[f'event_{int(p*100)}_{d}']=stats['events_per_1000h']
                for i,j,k,th in ev:
                    events.append(dict(**meta,q=p,separation_h=d,start=t[i],end=t[j],peak=t[k],threshold_mgL=th,
                        C_peak=c[k],duration_h=j-i+1,above_h=(c[i:j+1]>th).sum(),rise_h=k-i+1,fall_h=j-k+1,
                        rise_avg_mgL_h=(c[k]-c[i-1])/(k-i+1),fall_avg_mgL_h=(c[k]-c[j+1])/(j-k+1)))
            for tag,Q,win in [('raw24',q,24),('raw12',q,12),('raw36',q,36),('budget24',qb,24)]:
                tmp=hysteresis(Q,c,win)
                keep=[z for z in tmp if z['reason']=='used']
                h=np.array([z['HI'] for z in keep])
                hstats.append(dict(**meta,setting=tag,candidates=len(tmp),n=len(h),median_HI=med(h),median_abs_HI=med(np.abs(h)),positive=(h>0).sum(),
                    median_area=med(np.array([z['mean_absolute_gap'] for z in keep])),median_Q_to_Cl_peak_h=med(np.array([z['C_peak_offset_h'] for z in keep]))))
                row['absHI_'+tag]=med(np.abs(h))
                if tag=='raw24':
                    row['signed_HI']=med(h);row['n_hydro']=len(h)
                used=np.zeros(len(t),bool)
                for z in tmp:
                    if z['reason']=='used':
                        sl=slice(z['start'],z['end']+1);assert not used[sl].any();used[sl]=True
                    for key in ['start','peak','end']:
                        if key in z:z[key]=t[z[key]]
                    hydro.append(dict(**meta,setting=tag,**z))
            metrics.append(row)
        print('finished',f,flush=True)
    write(pd.concat(acrows),'acf');write(auto,'memory');write(metrics,'annual_features');write(elig,'origins')
    write(summary,'event_summary');write(events,'events');write(hydro,'hydrographs');write(hstats,'hysteresis')
    m=pd.DataFrame(metrics)
    print(m.query("fold!='fixed'").groupby('station')[['raw_rho_12','anomaly_rho_12','raw_tau_e_h','anomaly_tau_e_h','raw_area72_h','flash_Q','flash_Cl','event_90_12','absHI_raw24','signed_HI','n_hydro']].mean().round(4).to_string(),flush=True)
if __name__=='__main__':run()
