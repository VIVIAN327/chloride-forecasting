from selection import *
from functools import lru_cache
def save(rows,name):
    pd.DataFrame(rows).to_csv(O/name,index=False,encoding='utf-8-sig',float_format='%.10g')
@lru_cache(None)
def boot(f,days):
    a,z=ev.window(f,'test');h=24*days
    k=(z-a+h-1)//h
    rng=np.random.default_rng(7737+h+b.FOLDS.index(f)*701)
    return np.vstack([np.ones(k),rng.multinomial(k,np.ones(k)/k,size=2000)])
subsets=['anchor_and_h12','all_12_local','common_8','common_complete']
def main():
    m=b.rd(V/'Ready.json')
    assert m['source']==b.sha(V/'selection.py') and len(m['files'])==96
    for key,val in m['files'].items():assert b.sha(V/key)==val
    detail=[];audit=[];B={}
    complete=np.isfinite(ev.DATA.to_numpy()).all(1)
    hist=np.r_[0,(~complete).cumsum()]
    for f in F:
        a,z=ev.window(f,'test');k=np.arange(a,z-11)
        for i,st in enumerate(b.SITES):
            y=ev.C[k+11,i];last=ev.C[k-1,i]
            has=(y>0)&np.isfinite(y)
            okay=has&(last>0)&np.isfinite(last)
            local=ev.VALID[k,i]
            common=ev.COMMON[k]
            full=common&(hist[k]==hist[k-48])
            masks=[okay,local,common,full]
            for left,right in zip(masks,masks[1:]):assert np.all(~right|left)
            preds=[]
            for s in S:
                arr=np.full(len(k),np.nan)
                r=b.run(f,s);rec=b.verify_receipt(r,'test',M,st,s)
                with np.load(r/rec['predictions'],allow_pickle=False) as saved:
                    assert np.array_equal(saved['starts'],k[local])
                    arr[local]=saved['prediction'][:,11]
                    np.testing.assert_allclose(saved['actual'][:,11],y[local],atol=1e-9)
                with np.load(V/f'{f}_{s}_{i}.npz',allow_pickle=False) as added:
                    ext=okay&~local
                    assert np.array_equal(added['extra'],k[ext])
                    assert str(added['weights'])==next(iter(rec['weights'].values()))
                    np.testing.assert_array_equal(added['observed'],y[ext])
                    arr[ext]=added['pred12']
                    audit.append(dict(fold=f,seed=s,station=st,extra=ext.sum(),control_origins=48,abs_max_mgL=float(added['delta'])))
                assert np.array_equal(np.isfinite(arr),okay)
                preds.append(arr)
            e=np.array(preds)-y
            mae=np.abs(e).mean(0);bias=e.mean(0)
            cold=(ev.SEAS[k+11]>=11)|(ev.SEAS[k+11]<=4)
            for season,season_mask in [('all',np.ones(len(k),bool)),('Nov-Apr',cold),('May-Oct',~cold)]:
                for tag,mask in zip(subsets+['intermediate_gaps','local_only','incomplete_common','no_anchor','no_h12_label'],masks+[okay&~local,local&~common,common&~full,has&~okay,~has]):
                    take=season_mask&mask
                    n=take.sum()
                    measurable=tag not in ('no_anchor','no_h12_label')
                    detail.append(dict(fold=f,station=st,season=season,group=tag,n=n,
                    observed_high=int((y[take]>640).sum()) if tag!='no_h12_label' else np.nan,
                    absolute_error_sum=mae[take].sum() if measurable else np.nan,
                    signed_error_sum=bias[take].sum() if measurable else np.nan,
                    MAE=mae[take].mean() if measurable and n else np.nan,
                    bias=bias[take].mean() if measurable and n else np.nan))
            for days in (7,14):
                w=boot(f,days)
                ids=(k-a)//(days*24)
                for j,mask in enumerate(masks):
                    counts=w@np.bincount(ids[mask],minlength=w.shape[1])
                    errors=w@np.bincount(ids[mask],weights=mae[mask],minlength=w.shape[1])
                    assert min(counts)>0
                    stat=errors/counts
                    for name,weight in [(st,1/4),('network',1/32)]:
                        B[name,days,j]=B.get((name,days,j),0)+stat*weight
    save(audit,'Replay_control.csv');save(detail,'Station_year.csv')
    raw=pd.DataFrame(detail);summary=[];tab=raw.query('season=="all"')
    for scope in ['network']+b.SITES:
        d=raw if scope=='network' else raw[raw.station==scope]
        for (season,group),frame in d.groupby(['season','group']):
            n=frame.n.sum()
            summary.append(dict(station=scope,season=season,group=group,n=n,observed_high=frame.observed_high.sum(min_count=1),MAE_pooled=frame.absolute_error_sum.sum(min_count=1)/n if n else np.nan,bias_pooled=frame.signed_error_sum.sum(min_count=1)/n if n else np.nan))
    save(summary,'Counts.csv')
    changes=[]
    for scope in ['network']+b.SITES:
        for days in (7,14):
            for j in range(4):
                val=B[scope,days,j]
                for k in ([j] if j==0 else sorted(set([j,0,j-1]))):
                    v=val if j==k else val-B[scope,days,k]
                    lo,hi=np.percentile(v[1:],[2.5,97.5])
                    changes.append(dict(station=scope,block_days=days,group=subsets[j],subtract='none' if k==j else subsets[k],MAE_or_delta_mg_L=v[0],lo=lo,hi=hi))
    save(changes,'MAE_contrasts.csv')
    c=pd.DataFrame(summary).query('station=="network" and season=="all"').set_index('group')
    assert np.all(np.diff(c.loc[subsets,'n'])<=0)
    extra=int(c.loc['intermediate_gaps','n'])
    assert m['total']==extra*len(S)
    assert int(c.loc['anchor_and_h12','n']-c.loc['all_12_local','n'])==extra
    assert c.loc['common_8','n']==len(b.SITES)*sum(ev.EXP['design'][f]['test_common'] for f in F)
    assert c.loc['anchor_and_h12','n']+c.loc['no_anchor','n']+c.loc['no_h12_label','n']==sum(z-a-11 for a,z in (ev.window(f,'test') for f in F))*len(b.SITES)
    for j,tag in enumerate(subsets):
        np.testing.assert_allclose(B['network',7,j][0],tab[tab.group==tag]['MAE'].mean())
    b.put(O/'QA.json',dict(status='PASS',replay_models=len(audit),replay_control_values=48*96*12,max_delta=max(x['abs_max_mgL'] for x in audit),extra=extra,extra_predictions=m['total'],source=b.sha(V/'selection.py'),measure=b.sha(V/'measure.py')))
if __name__=='__main__':main()
