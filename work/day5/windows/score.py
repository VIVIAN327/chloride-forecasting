"""Re-score the archived controls independently, then compare locked historical widths."""
from spec5 import *
import evaluate as ev
import numpy as np
import pandas as pd
from functools import lru_cache
from datetime import datetime
stats=['MAE','nMAE','NSE']
cohorts=['common','station']
H=np.arange(12)
R=2000
intervals=[168,336]
@lru_cache(None)
def weights(f,h):
    a,z=ev.window(f,'test')
    n=(z-a+h-1)//h
    seed=7737+h+b.FOLDS.index(f)*701
    return np.vstack([np.ones(n),np.random.default_rng(seed).multinomial(n,np.ones(n)/n,size=R)])
def summarize(bl,ori,y,pr,f):
    # pr shape = width x seed x issue x lead
    group=(ori-ev.window(f,'test')[0])//bl
    a=np.flatnonzero(np.r_[True,group[1:]!=group[:-1]])
    wt=weights(f,bl)
    def accum(x):
        tmp=np.zeros((wt.shape[1],x.shape[1]))
        tmp[group[a]]=np.add.reduceat(x,a,axis=0)
        return wt@tmp
    n=accum(np.ones((len(group),1)))
    sy=accum(y*y)-accum(y)**2/n
    assert (n>0).all() and (sy>0).all()
    rows=[]
    for preds in pr:
        e=preds-y[None]
        mae=accum(np.abs(e).mean(0))/n
        nse=1-accum((e**2).mean(0))/sy
        rows.append(np.stack([mae,mae/np.sqrt(sy/n),nse]))
    return np.stack(rows)
def exact(y,p):
    e=p-y
    sd=y.std(axis=0)
    return np.stack([np.abs(e).mean(0),np.abs(e).mean(0)/sd,1-(e**2).mean(0)/sd**2])
def read(f,i,s,w,ori):
    st=b.SITES[i];r=root(f,s,w)
    rec=check(f,s,w,st,'test')
    file=r/rec['predictions'];idx=ori[:,None]+H
    with np.load(file,allow_pickle=False) as z:
        assert np.array_equal(z['starts'],ori) and np.array_equal(z['issue_time'],ev.G[ori])
        assert np.array_equal(z['target_start'],ev.G[idx]) and np.array_equal(z['target_times'],ev.G[idx]+np.timedelta64(1,'h'))
        np.testing.assert_allclose(z['last_chloride'],ev.C[ori-1,i],rtol=1e-12,atol=1e-9)
        np.testing.assert_allclose(z['actual'],ev.C[idx,i],rtol=1e-12,atol=1e-9)
        p=z['prediction']
        assert p.shape==idx.shape and np.isfinite(p).all()
        np.testing.assert_allclose(np.abs(p-z['actual']).mean(),rec['mae'])
        return p
def limits(y):
    assert np.isfinite(y).all() and len(y)==R+1
    return [y[0],*np.percentile(y[1:],[2.5,97.5],axis=0)]
def collect(tables,arr,co,st,bl,widths):
    for j,w in enumerate(widths):
        for kind in (['level'] if j==0 else ['level','difference_from_1h']):
            val=arr[j] if kind=='level' else arr[j]-arr[0]
            ids=[co,st,bl//24,w,kind]
            v=np.concatenate([val.mean(2,keepdims=True),val],axis=2)
            bounds=np.concatenate([np.stack(limits(x)).T for x in v],1)
            for lead,row in enumerate(bounds):
                tables[0].append(ids+[lead]+list(row))
            curve=val[2]
            for h in [3,4,5,6,7]:
                early=(curve[:,0]-curve[:,h-1])/(h-1)
                late=(curve[:,h-1]-curve[:,-1])/(12-h)
                drop=curve[:,0]-curve[:,-1]
                vals=[early,late,early-late,drop]
                tables[1].append(ids+[h]+sum([limits(v) for v in vals],[]))
def write(df,dst):
    tmp=dst.with_suffix('.partial')
    df.to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.11g')
    tmp.replace(dst)
def main(baseline=False):
    widths=[1] if baseline else [1,3,5]
    dst=O/'Baseline' if baseline else O
    dst.mkdir(exist_ok=True,parents=True)
    assert b.sha(b.FEAT)==b.FH and b.sha(V/'frozen.json')==b.rd(O/'Protocol.json')['plan_digest']
    ct=b.rd(V/'frozen.json')
    for code,sha in ct['original_receipts'].items():
        f,s,st,phase=code.split('/')
        assert b.sha(b.rc(root(f,int(s),1),phase,M,st))==sha
    for f in F:
        for s in S:
            assert b.sha(root(f,s,1)/'plan.json')==ev.EXP['hashes'][f'{f}/{s}']
            for w in widths[1:]:
                r=root(f,s,w);verify_plan(r)
                assert (r/'checkpoints_locked.json').is_file()
                locked(f,s,w)
    tables=[[],[]];points=[];counts=[]
    totals={};control={}
    for f in F:
        for s in S:
            c=pd.read_csv(D/'scores'/f'{f}_{s}.csv')
            c=c[(c['model']==M)&(c.part=='test')&(c.subset=='all')][['station','cohort','h']+stats]
            assert len(c)==192
            control[f,s]=c
    for i,st in enumerate(b.SITES):
        local={}
        for f in F:
            u=ev.origins(f,'test',i)
            observed=ev.C[u[:,None]+H,i]
            preds=np.array([[read(f,i,s,w,u) for s in S] for w in widths])
            assert ev.COMMON[u].sum()==ev.EXP['design'][f]['test_common']
            counts.append([f,st,len(u),int(ev.COMMON[u].sum())])
            for co in cohorts:
                mask=ev.COMMON[u] if co=='common' else np.ones(len(u),bool)
                y=observed[mask];p=preds[:,:,mask,:]
                raw=[]
                for j,w in enumerate(widths):
                    row=[]
                    for k,s in enumerate(S):
                        single=exact(y,p[j,k])
                        row.append(single)
                        if j==0:
                            c=control[f,s];ref=c[(c.station==st)&(c.cohort==co)].sort_values('h')[stats].values.T
                            np.testing.assert_allclose(single,ref,rtol=1e-8,atol=1e-9)
                        for lead,x in enumerate(single.T,1):
                            points.append([co,st,f,s,w,len(y),lead]+list(x))
                    raw.append(np.mean(row,axis=0))
                for bl in intervals:
                    scores=summarize(bl,u[mask],y,p,f)
                    np.testing.assert_allclose(scores[:,:,0,:],raw,rtol=1e-8,atol=1e-9)
                    if (co,bl) not in local:local[co,bl]=np.zeros_like(scores)
                    local[co,bl]+=scores/len(F)
        for k,values in local.items():
            co,bl=k
            collect(tables,values,co,st,bl,widths)
            if k not in totals:totals[k]=np.zeros_like(values)
            totals[k]+=values/len(b.SITES)
            if st=='MGCC':totals[co,bl,'MGCC']=values
            if st=='Silver':
                collect(tables,values-totals.pop((co,bl,'MGCC')),co,'Silver_minus_MGCC',bl,widths)
        print(st,'paired and checked',flush=True)
        del local
    for (co,bl),vals in totals.items():collect(tables,vals,co,'network',bl,widths)
    first=['cohort','station','block_days','window_h','comparison']
    def fields(keys):return [k+suffix for k in keys for suffix in ('','_lo','_hi')]
    lead=pd.DataFrame(tables[0],columns=first+['h']+fields(stats))
    rates=pd.DataFrame(tables[1],columns=first+['boundary_h']+fields(['early_loss_per_hour','late_loss_per_hour','early_minus_late','loss_1_to_12']))
    detailed=pd.DataFrame(points,columns=['cohort','station','fold','seed','window_h','n','h']+stats)
    n=pd.DataFrame(counts,columns=['fold','station','station_n','common_n'])
    common_count=sum(ev.EXP['design'][f]['test_common'] for f in F)
    assert n.common_n.sum()==common_count*len(b.SITES) and (n.station_n>=n.common_n).all()
    assert len(detailed)==8*4*2*3*len(widths)*12
    assert len(lead)==10*2*2*(2*len(widths)-1)*13 and len(rates)==len(lead)//13*5
    for df,name in zip((lead,rates,detailed,n),('Lead_metrics','NSE_rates','Seed_year','Origins')):
        write(df,dst/(name+'.csv'))
    p=detailed.copy()
    pivot=p.pivot(index=['cohort','station','fold','seed','window_h'],columns='h',values='NSE').reset_index()
    pivot['early']=(pivot[1]-pivot[5])/4
    pivot['late']=(pivot[5]-pivot[12])/7
    pivot['early_minus_late']=pivot.early-pivot.late
    write(pivot,dst/'Seed_year_rates.csv')
    b.put(dst/'Verified.json',dict(status='PASS',updated=datetime.now().astimezone().isoformat(timespec='seconds'),
        widths=widths,station_year_seed_width=96*len(widths),origins_common=int(common_count),station_origins=int(n.station_n.sum()),bootstrap_draws=R,
        control_checks=8*4*2*3*12*3,score_sha256=b.sha(Path(__file__)),files={p.name:b.sha(p) for p in list(dst.glob('*.csv'))}))
if __name__=='__main__':main('--baseline' in sys.argv)
