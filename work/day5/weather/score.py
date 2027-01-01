"""Recompute all daily comparisons, including paired block resampling, offline.
Run this script next to ECCC_daily.csv and ERA5_daily.csv.gz in reproduce/.
It reads Pairs.csv from the parent directory and puts copies in reproduce/recalculated/.
"""
from pathlib import Path
import os,sys
os.environ.update({k:'1' for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']})
import pandas as pd,numpy as np
HERE=Path(__file__).resolve().parent
if HERE.name=='reproduce':
    DATA=HERE
    OUT=HERE/'recalculated'
else:
    DATA=HERE.parents[2]/'outputs/Day5_Supplementary/Weather/reproduce'
    OUT=DATA.parent
OUT.mkdir(exist_ok=True)
def save(tab,name):tab.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')
dates=pd.date_range('2017-04-01','2021-03-31')
n=len(dates)
water_year=np.asarray(dates.year-(dates.month<4))
weekend=np.asarray(dates.dayofweek>=5)
cold=np.asarray((dates.month>=11)|(dates.month<=4))
periods={'all':np.ones(n,bool),'Nov_Apr':cold,'May_Oct':~cold,**{f'{y}_Apr_Mar':water_year==y for y in np.unique(water_year)}}
pairs=pd.read_csv(DATA.parent/'Pairs.csv',dtype={'code':str})
obs=pd.read_csv(DATA/'ECCC_daily.csv',parse_dates=['date'],dtype={'code':str},keep_default_na=False,na_values=[''])
era=pd.read_csv(DATA/'ERA5_daily.csv.gz',parse_dates=['date'],float_precision='round_trip')
assert len(obs)==4*n and not obs.duplicated(['date','code']).any() and len(era)==8*3*(n+2)
assert not era.duplicated(['grid_id','date','end_utc_next_day']).any()
assert np.isfinite(era[['tp_mm','liquid_mm','melt_mm','sf_mm']]).all().all()
assert len(pairs)==13 and pairs.nearest_in_range.sum()==4
og={k:t.set_index('date').loc[dates] for k,t in obs.groupby('code')}
eg={(g,h):t.set_index('date').sort_index() for (g,h),t in era.groupby(['grid_id','end_utc_next_day'])}
# Non-overlapping 7/14 d blocks, restarted each April, terminal fragments retained.
# All gauges and grid-station pairs share draws. Apply masks after blocking.
B=2000
rng=np.random.default_rng(20261229)
boot={}
for span in [7,14]:
    starts=[]; weights=[]
    for y in np.unique(water_year):
        s=np.flatnonzero(water_year==y)[::span]
        starts.extend(s)
        weights.append(rng.multinomial(len(s),np.full(len(s),1/len(s)),size=B))
    boot[span]=(starts,np.hstack(weights).astype(float))
def div(p,q):
    return np.divide(p,q,out=np.full(np.broadcast(p,q).shape,np.nan),where=q>0)
def cont(v):
    N,X,Y,XX,YY,XY,AE,SE=v.T
    rs=div(N*XY-X*Y,np.sqrt(np.maximum(0,N*XX-X**2)*np.maximum(0,N*YY-Y**2)))
    return dict(r=rs,MAE_mm=div(AE,N),RMSE_mm=np.sqrt(div(SE,N)),bias_mm=div(Y-X,N))
def cls(v):
    a,b,c,d=v.T
    return dict(POD=div(a,a+c),FAR=div(b,a+b),CSI=div(a,a+b+c),positive_rate_non_event=div(b,b+d),rate_difference=div(a,a+c)-div(b,b+d))
def score(v,calc,ci=()):
    a=calc(v.sum(axis=0,keepdims=True))
    row={k:float(z[0]) for k,z in a.items()}
    for span in ci:
        starts,draws=boot[span]
        totals=np.add.reduceat(v,starts,axis=0)
        if np.sum(totals.sum(axis=1)>0)<10:continue
        result=calc(draws@totals)
        for k,z in result.items():
            ok=z[np.isfinite(z)]
            row[f'{k}_B{span}_valid']=len(ok)
            if len(ok)>=.95*B and np.isfinite(row[k]):
                row[f'{k}_B{span}_lo'],row[f'{k}_B{span}_hi']=np.quantile(ok,[.025,.975])
    return row
def read(t,k,trace=False):
    good=t[k+'_flag'].fillna('').isin(['','T'] if trace else [''])
    return t[k].astype(float).where(good).to_numpy()
def nxt(x):return np.r_[x[1:],np.nan]
def mean(x):return np.mean(x) if len(x) else np.nan
def cov(x,m):
    return dict(n_total=int(m.sum()),n=int(x.sum()),coverage_pct=100*x.sum()/m.sum(),weekend_n=int((x&weekend).sum()),weekend_total=int((m&weekend).sum()),weekday_n=int((x&~weekend).sum()),weekday_total=int((m&~weekend).sum()))
def scalar(x,y,m,ci):
    ok=m&np.isfinite(x)&np.isfinite(y)
    r=cov(ok,m)
    if not ok.any():return r
    assert np.isfinite(y).all()
    a=np.where(ok,x,0.)
    b=np.where(ok,y,0.)
    values=np.column_stack([ok,a,b,a*a,b*b,a*b,abs(a-b),(a-b)**2])
    r.update(obs_mean_mm=mean(x[ok]),grid_mean_mm=mean(y[ok]),obs_ge1=int((x[ok]>=1).sum()),grid_ge1=int((y[ok]>=1).sum()),joint_ge1=int(((y[ok]>=1)&(x[ok]>=1)).sum()))
    r.update(score(values,cont,ci))
    return r
def binary(ok,event,model,ci):
    v=np.column_stack([ok&event&model,ok&~event&model,ok&event&~model,ok&~event&~model]).astype(float)
    a,b,c,d=list(map(int,v.sum(axis=0)))
    assert a+b+c+d==ok.sum()
    r=dict(n=int(ok.sum()),obs_event=a+c,grid_event=a+b,hits=a,false_alarms=b,misses=c,correct_negatives=d)
    if ok.any():r.update(score(v,cls,ci))
    return r
def paired_contrasts():
    output=[]
    def vcon(o,y):
        ok=np.isfinite(o)
        a=np.where(ok,o,0.)
        b=np.where(ok,y,0.)
        return np.column_stack([ok,a,b,a*a,b*b,a*b,abs(a-b),(a-b)**2])
    def vevt(valid,ob,y):
        return np.column_stack([valid&ob&y,valid&~ob&y,valid&ob&~y,valid&~ob&~y]).astype(float)
    def calc(v,is_amt):
        a,b=np.split(v,2,axis=1)
        c=cont if is_amt else cls
        qa=c(a)
        qb=c(b)
        return {'delta_'+k:qb[k]-qa[k] for k in qa}
    for p in pairs[pairs.selection.isin(['nearby','same_cell'])].itertuples():
        ctr=pairs[(pairs.code==p.code)&(~pairs.pair.eq(p.pair))&(pairs.same_grid|((pairs.selection=='MGCC_north')&(p.sites=='MGCC')))]
        o=og[p.code]
        d=read(o,'depth_cm')
        s=read(o,'snow_cm')
        valid=(d>0)&np.isfinite(nxt(d))&(s==0)&(nxt(s)==0)
        for c in ctr.itertuples():
            for h in [5,6,12]:
                u,v=[eg[g,h].loc[dates] for g in [p.grid_id,c.grid_id]]
                for k,f in [('tp_mm','tp_mm'),('rain_mm','liquid_mm'),('depth_cm','melt_mm')]:
                    header=dict(target=p.pair,control=c.pair,code=p.code,control_type=('MGCC_north' if c.selection=='MGCC_north' else 'gauge_own_cell'),field=k,end_utc_next_day=h)
                    if k=='depth_cm':
                        val=np.hstack([vevt(valid,d-nxt(d)>=1,z[f].to_numpy()>=1) for z in [u,v]])
                        header.update(n=int(valid.sum()),n_loss=int(((d-nxt(d)>=1)&valid).sum()))
                    else:
                        x=read(o,k,True)
                        val=np.hstack([vcon(x,z[f].to_numpy()) for z in [u,v]])
                        header.update(n=int(np.isfinite(x).sum()))
                    if header['n']:
                        output.append({**header,**score(val,lambda x:calc(x,k!='depth_cm'),[7,14])})
    save(pd.DataFrame(output),'Matched_controls')
def qa():
    rows=[]
    for code,o in og.items():
        for k in ('tp_mm','rain_mm','snow_cm','depth_cm'):
            for per,m in periods.items():
                x=read(o,k,k in ('tp_mm','rain_mm'))
                f=o[k+'_flag'].fillna('').to_numpy()
                valid=m&np.isfinite(x)
                rows.append(dict(code=code,field=k,period=per,**cov(valid,m),valid_zero=int((valid&(x==0)).sum()),trace=int(((f=='T')&m).sum()),missing_flag=int(((f=='M')&m).sum()),missing_no_flag=int((m&o[k].isna()&(f=='')).sum()),estimated=int((m&(f=='E')).sum())))
    save(pd.DataFrame(rows),'Observation_QA')
def main():
    qa()
    paired_contrasts()
    rain=[];snow=[];fall=[];avail=[];cal=[];robust=[];packing=[]
    for p in pairs.itertuples():
        o=og[p.code]
        d=read(o,'depth_cm')
        new=read(o,'snow_cm')
        total=read(o,'tp_mm')
        loss=d-nxt(d)
        depths=np.isfinite(loss)&(d>0)
        dry=depths&(new==0)&(nxt(new)==0)
        cases={'zero_snow_both':dry,'zero_snow_D':depths&(new==0),'zero_snow_D1':depths&(nxt(new)==0),'zero_total_both':depths&(total==0)&(nxt(total)==0)}
        cross=dates.month==3
        cross=cross&(dates.day==31)
        info=dict(pair=p.pair,code=p.code,grid_id=p.grid_id,selection=p.selection)
        if p.pair==pairs.loc[pairs.code.eq(p.code),'pair'].iloc[0]:
            for per,m in periods.items():
                avail.append(dict(code=p.code,period=per,days=int(m.sum()),valid_depth=int((m&np.isfinite(d)).sum()),valid_depth_pair=int((m&np.isfinite(loss)).sum()),positive_start_valid_pair=int((m&depths).sum()),two_snowfall_values=int((m&depths&np.isfinite(new)&np.isfinite(nxt(new))).sum()),no_snow_both=int((m&dry).sum()),positive_loss=int((m&dry&(loss>=1)).sum()),no_precip_both=int((m&cases['zero_total_both']).sum()),cross_april=int((m&dry&cross).sum())))
        for h in [5,6,12]:
            grid=eg[p.grid_id,h]
            values=grid.loc[dates]
            base=dict(**info,end_utc_next_day=h)
            r_obs=read(o,'rain_mm',True)
            raw=(values.tp_mm-values.sf_mm).to_numpy()
            for variant,y in [('hourly_nonnegative',values.liquid_mm.to_numpy()),('daily_nonnegative',np.maximum(0,raw)),('signed_diagnostic',raw)]:
                packing.append(dict(**base,processing=variant,**scalar(r_obs,y,periods['all'],[])))
            # Only the second reading varies. An observed trace is in (0, 0.5) cm.
            # For integer initial depths the lower-loss case treats D=1 cm to trace as <1 cm.
            end_trace=nxt(o.depth_cm_flag.eq('T').astype(float).to_numpy())==1
            extra=(d>0)&(new==0)&(nxt(new)==0)&end_trace
            for case in ('exclude','trace_lt_0.5cm','as_zero_upper_loss'):
                good=dry if case=='exclude' else dry|extra
                event=(loss>=1)&dry
                if case!='exclude':
                    event=event|(extra&(d>1 if case=='trace_lt_0.5cm' else d>=1))
                robust.append(dict(**base,trace_at_endpoint=case,**binary(good,event,values.melt_mm.to_numpy()>=1,[])))
            for k,var in [('tp_mm','tp_mm'),('rain_mm','liquid_mm')]:
                y=values[var].to_numpy()
                for trace in [True,False]:
                    x=read(o,k,trace)
                    for per,m in periods.items():
                        if not trace and per!='all':continue
                        ci=([7,14] if per=='all' else [7] if per in ('Nov_Apr','May_Oct') else []) if trace else []
                        rain.append(dict(**base,field=k,period=per,trace_included=trace,**scalar(x,y,m,ci)))
            for sth in [.5,1,2]:
                for per,m in periods.items():
                    if sth!=1 and per!='all':continue
                    ok=np.isfinite(new)&m
                    fall.append(dict(**base,period=per,sf_mm_threshold=sth,**binary(ok,new>0,values.sf_mm.to_numpy()>=sth,[7] if sth==1 and per=='all' else [])))
            for scheme,valid in cases.items():
                primary=scheme=='zero_snow_both'
                for shift in ([-1,0,1] if primary else [0]):
                    melt=grid.loc[dates+pd.Timedelta(days=shift),'melt_mm'].to_numpy()
                    if shift==0 and primary:
                        for i in np.flatnonzero(valid):
                            cal.append(dict(**base,date=dates[i].strftime('%Y-%m-%d'),depth_D_cm=d[i],depth_D1_cm=d[i+1],loss_cm=loss[i],melt_mm=melt[i]))
                    for cm,mm in ([(1,1),(1,.5),(1,2),(2,1),(2,.5),(2,2)] if primary and not shift else [(1,1)]):
                        obs_event=loss>=cm
                        mdl=melt>=mm
                        maincombo=primary and not shift and cm==mm==1
                        for per,m in periods.items():
                            if not maincombo and per!='all':continue
                            ok=m&valid
                            ci=[7,14] if maincombo and per=='all' else [7] if maincombo and per=='Nov_Apr' else []
                            row=binary(ok,obs_event,mdl,ci)
                            row.update(mean_drop_cm=mean(loss[ok]),mean_melt_mm=mean(melt[ok]),mean_melt_if_loss_mm=mean(melt[ok&obs_event]),mean_melt_no_loss_mm=mean(melt[ok&~obs_event]))
                            snow.append(dict(**base,period=per,scheme=scheme,offset_days=shift,loss_threshold_cm=cm,melt_threshold_mm=mm,**row))
    rain=pd.DataFrame(rain);snow=pd.DataFrame(snow)
    save(rain,'Precipitation')
    save(pd.DataFrame(fall),'Snowfall_occurrence')
    save(snow,'Snow_depth')
    save(pd.DataFrame(avail),'Snow_eligibility')
    save(pd.DataFrame(cal),'Snow_pairs_daily')
    save(pd.DataFrame(robust),'Snow_trace_sensitivity')
    save(pd.DataFrame(packing),'Rain_processing_sensitivity')
    sel=rain[(rain.period=='all')&rain.trace_included]
    save(sel[['pair','code','grid_id','selection','field','end_utc_next_day','n','coverage_pct','weekend_n','r','r_B7_lo','r_B7_hi','MAE_mm','RMSE_mm','bias_mm']],'Precipitation_overview')
    sel=snow[(snow.scheme=='zero_snow_both')&snow.period.eq('all')&snow.offset_days.eq(0)&snow.melt_threshold_mm.eq(1)&snow.loss_threshold_cm.eq(1)]
    save(sel[['pair','code','grid_id','selection','end_utc_next_day','n','obs_event','grid_event','hits','false_alarms','misses','correct_negatives','POD','FAR','CSI','positive_rate_non_event','rate_difference','rate_difference_B7_lo','rate_difference_B7_hi','mean_melt_if_loss_mm','mean_melt_no_loss_mm']],'Snow_overview')
    print('Rows by comparison',len(rain),len(snow),len(fall),len(cal))
if __name__=='__main__':main()

