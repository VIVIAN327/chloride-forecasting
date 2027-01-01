"""Recalculate the fixed-test urban-cover contrasts using the rounded percentages in the station table."""
import numpy as np,pandas as pd,sys,json
from pathlib import Path
from scipy.stats import t as tdist,rankdata
root=Path(__file__).resolve().parents[2]
cfg=json.loads((root/'work/day3/experiment.json').read_text(encoding='utf8'))
S=cfg['stations']
def cor(x,y):
    return np.corrcoef(x,y)[0,1]
def block(y,period):
    # Each replicate resamples the same calendar blocks at all 8 sites.
    starts=np.arange(0,len(y),period);k=len(starts)
    w=np.vstack([np.ones(k),np.random.default_rng(98760+period+len(y)).multinomial(k,np.ones(k)/k,size=3000)])
    def total(a):return w@np.add.reduceat(a,starts,axis=0)
    n=total(np.isfinite(y).astype('float64'));a=np.nan_to_num(y)
    u=total(a);v=total(a**2)
    with np.errstate(invalid='ignore',divide='ignore'):
        res=np.sqrt(np.maximum(0,v-u**2/n)/(n-1))
        if period==1:res[(w>0).sum(axis=1)<2]=np.nan
        return u/n,res
def fit(ur,x,ids):
    u=ur[ids];X=x[:,ids];n=len(ids)
    a=u-u.mean();b=X-X.mean(axis=1,keepdims=True)
    ss=a@a;bt=b@a/ss
    with np.errstate(invalid="ignore",divide="ignore"):
        r=(b@a)/np.sqrt(ss*(b*b).sum(axis=1))
    intercept=X[0].mean()-bt[0]*u.mean()
    res=b[0]-bt[0]*a
    lev=1/n+a*a/ss
    mse=(res@res)/(n-2)
    cooks=res**2*lev/((1-lev)**2*2*mse)
    margins=tdist.ppf(.975,n-2)*np.sqrt(mse/ss)
    out=dict(n_sites=n,bootstrap_valid_r=np.isfinite(r[1:]).sum(),intercept=intercept,spearman=cor(rankdata(u),rankdata(X[0])),
             slope_independent_t_lo=bt[0]-margins,slope_independent_t_hi=bt[0]+margins,
             largest_cook=S[ids[np.argmax(cooks)]],max_cook=max(cooks))
    for key,v in [('slope',bt),('r',r),('r2',r**2)]:
        out[key]=v[0];out[key+'_lo'],out[key+'_hi']=np.nanpercentile(v[1:],[2.5,97.5])
    return out

if __name__=='__main__':
    x=pd.read_csv(sys.argv[1],index_col=0,parse_dates=[0],float_precision='round_trip')
    c=x.loc['2019-06-18 03:00:00':'2021-04-07 23:00:00',[s+'_Cl' for s in S]]
    assert len(c)==15837 and np.all(np.diff(c.index.values)==np.timedelta64(1,'h'))
    m=c.where(c>0).rolling(96,min_periods=96).mean().to_numpy()
    urban=pd.read_csv(root/'work/mechanisms/urban_provenance.csv').set_index('station').loc[S,'manuscript_pct'].to_numpy(dtype=float)
    rows=[]
    for bh in [168,336]:
        for stat,v in zip(['mean','sd'],block(m,bh)):
            for label,ids in [('all',list(range(8))),('without_Fletchers',[j for j in range(8) if S[j]!='Fletchers'])]:
                rows.append(dict(block=bh,stat=stat,subset=label,**fit(urban,v,ids)))
    pd.DataFrame(rows).to_csv('urban_contrast.csv',index=False)
