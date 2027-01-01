from recession import *
def draws(hours):
 k=(len(grid)-te+hours-1)//hours
 return np.random.default_rng(7737+hours).multinomial(k,np.ones(k)/k,size=2000).astype(float)
def compute():
 rows=[];limits=[];stress=[];gauges=[];heavy=[];unc=[]
 summary=pd.read_csv(base/'flux_summary.csv').set_index('station')

 for i,s in enumerate(stations):
  sc=summary.loc[s]
  q=Q[s+'_Q'];c=X[s+'_Cl'];f=86.4*q*c;z=f.iloc[te:];ct=c.iloc[te:];qt=q.iloc[te:]
  tr={}
  assert len(z)==15837 and z.count()==sc.n_paired and abs(z.mean()-sc.mean_total_kg_day)<1e-5
  for bh in (168,336):
   W=draws(bh);n=np.arange(len(z))//bh
   def ratio(v):
    A=W@np.bincount(n,weights=v.fillna(0).values)
    B=W@np.bincount(n,weights=v.notna().astype(float).values)
    return np.quantile(A/B,[.025,.975])
   fl,fh=ratio(z);tl,th=ratio(ct)
   unc.append(dict(station=s,block_h=bh,flux_lb=fl,flux_ub=fh,Cl_lb=tl,Cl_ub=th))
   if bh==168:tr.update(mean_equiv_lb=fl,mean_equiv_ub=fh)
  rows.append(dict(station=s,test_hours=len(ct),n_Cl=ct.count(),n_Q=qt.count(),n_paired=z.count(),n_missing_paired=z.isna().sum(),mean_Cl_mg_L=ct.mean(),sd_Cl=ct.std(),mean_equiv_kg_day=z.mean(),sd_equiv_kg_day=z.std(),**tr,observed_hours_only_kg=z.sum()/24,n_complete_calendar_days=(z.resample('D').count()==24).sum(),alpha_h=sc.alpha_h,alpha_d=sc.alpha_d,n_low_input_spells=int(sc.alpha_episodes),n_24h_intervals=int(sc.alpha_windows)))
  for win,limit in [(1,640),(24,640),(48,640),(96,640),(96,120),(168,120)]:
   vals=ct.rolling(win,min_periods=win).mean()
   high=vals.gt(limit).values;breaks=np.diff(np.r_[0,high.astype(int),0])
   left=np.where(breaks==1)[0];right=np.where(breaks==-1)[0];length=right-left
   limits.append(dict(station=s,window_hours=win,threshold_mg_L=limit,n=vals.count(),mean=vals.mean(),sd=vals.std(),n_above=high.sum(),pct_above=100*high.sum()/vals.count(),runs=len(left),median_run_h=np.median(length) if len(length) else np.nan,max_run_h=max(length,default=0),left_censored_runs=sum(a==0 or pd.isna(vals.iloc[a-1]) for a in left),right_censored_runs=sum(a==len(vals) or pd.isna(vals.iloc[a]) for a in right)))
   if win==1:
    for a,b in zip(left,right):
     heavy.append(dict(station=s,start=ct.index[a],end_exclusive=ct.index[b-1]+pd.Timedelta(hours=1),hours=b-a,peak=ct.iloc[a:b].max(),when_peak=ct.iloc[a:b].idxmax(),left_censored=a==0 or pd.isna(ct.iloc[a-1]),right_censored=b==len(vals) or pd.isna(ct.iloc[b])))
  for daily in (.93,.96,.98,.995):
   for m in (.50,.65,.80):
    a=daily**(1/24);b=separate(q.values,a,m)
    u=b[te:];v=ct.values;fz=u*v*86.4
    stress.append(dict(station=s,assumed_alpha_day=daily,assumed_alpha_hour=a,BFImax=m,BFI=np.nansum(u)/qt.sum(),base_allocation_fraction=np.nansum(fz)/z.sum(),mean_base_equiv=np.nanmean(fz)))
 for name,tab in [('paired_flux',rows),('assumed_alpha',stress),('screening',limits),('observed_640',heavy),('flux_CI',unc)]:save(pd.DataFrame(tab),name+'.csv')
 print(pd.DataFrame(limits).query('window_hours==1')[['station','n_above','runs','median_run_h','max_run_h']].to_string(index=False))
if __name__=='__main__':compute()
