from prepare import *
X=read(base/'features.csv')
Q=read(base/'budget_Q.csv')
N=read(base/'counts.csv')
met=pd.read_csv(root/'reextract/data/grid_hourly_signed.csv',parse_dates=['time_end_utc']).set_index('time_end_utc')
met.index=met.index.tz_localize(None)
gid=pd.read_csv(root/'reextract/data/station_grid.csv',index_col='station')
scenarios={
 'main':{},'antecedent_24':{'ante':24},'antecedent_72':{'ante':72},
 'threshold_0.03':{'thr':.03},'threshold_0.10':{'thr':.10},
 'hour_minus1':{'shift':-1},'hour_plus1':{'shift':1},
 'stricter_Q':{'strict':True},'no_block_monotonicity':{'monotone':False},
 'duration_48':{'dur':48},'MGCC_inland':{'cell':f"{gid.loc['MGCC','grid_lat']+.1:.1f}N_{-gid.loc['MGCC','grid_lon']:.1f}W"}}
def fit(s,ante=48,thr=.05,shift=0,dur=24,strict=False,monotone=True,cell=None):
 k=s+'_Q'
 q=Q[k].iloc[:va]
 if strict:
  if s in WSC:q=read(root/f'flow_fix/hourly_{WSC[s]}.csv').Q_strict_covered_m3s.iloc[:va]
  else:q=q.where(N[k].iloc[:va]>=4)
 # Only the training time span is used. A +1 h offset is censored at the last training end.
 end=q.index+pd.Timedelta(hours=6+shift)
 cell=cell or gid.loc[s,'grid_id']
 w=met.loc[:grid[va]+pd.Timedelta(hours=5)].reindex(end)
 P=w[cell+'_precip_signed_mm'].clip(lower=0)
 M=w[cell+'_snowmelt_mmwe'].clip(lower=0)
 dry=((P<thr)&(M+.02<thr)).values
 a=np.diff(np.r_[0,dry.astype(int),0]);beg=np.where(a==1)[0];fin=np.where(a==-1)[0]
 t=np.arange(dur)-(dur-1)/2
 den=t@t
 obs=[];episodes=[];candidate=0;usable=0
 vals=q.to_numpy()
 for left,right in zip(beg,fin):
  sl=[]
  for j in range(left+ante,right-dur+1,dur):
   candidate+=1
   ar=vals[j:j+dur]
   if not (np.isfinite(ar)&(ar>0)).all():continue
   usable+=1
   block=np.median(ar.reshape(4,-1),axis=1)
   if block[0]<=block[-1] or (monotone and (np.diff(block)>1e-12).any()):continue
   slope=(t@np.log(ar))/den
   if not slope<0:continue
   sl.append(slope)
   obs.append(dict(station=s,episode_start=grid[left],first_hour=grid[j],last_hour=grid[j+dur-1],weather_end_utc=end[j+dur-1],antecedent_h=j-left,n_hours=dur,first_block_median=block[0],last_block_median=block[-1],alpha_hour=np.exp(slope),alpha_day=np.exp(24*slope),max_p=P.iloc[left:j+dur].max(),max_sm=M.iloc[left:j+dur].max()))
  if sl:episodes.append(np.median(sl))
 if episodes:
  med=np.median(episodes);aa=np.exp(med);q25,q75=np.exp(np.quantile(episodes,[.25,.75])*24)
 else:aa=q25=q75=np.nan
 return dict(station=s,grid_cell=cell,prior_h=ante,threshold_mm_h=thr,utc_shift_h=shift,duration_h=dur,strict_q=strict,monotone=monotone,candidates=candidate,complete_q=usable,retained_blocks=len(obs),dry_episodes=len(episodes),alpha_hour=aa,alpha_day=aa**24,episode_day_p25=q25,episode_day_p75=q75,last_included=max([r['last_hour'] for r in obs],default=None)),obs

def separate(q,a,bm):
 y=np.empty_like(q);z=np.nan
 b1=(1-bm)*a/(1-a*bm); b2=(1-a)*bm/(1-a*bm)
 for i,v in enumerate(q):
  if v!=v:z=np.nan
  elif z!=z:z=bm*v
  else:z=min(v,max(0,b1*z+b2*v))
  y[i]=z
 return y
def analysis():
 fits=[];details=[];sensitivity=[];outcomes=[];timing=[];full=pd.DataFrame(index=grid)
 for i,s in enumerate(stations):
  q=Q[s+'_Q'].to_numpy();c=X[s+'_Cl'].to_numpy();qc=np.isfinite(q)&np.isfinite(c)
  sub=np.arange(len(grid))>=te; paired=sub&qc;flow=sub&np.isfinite(q)
  assert (q[flow]>=0).all()
  total=c*q*86.4
  for scen,kw in scenarios.items():
   if scen=='MGCC_inland' and s!='MGCC':continue
   stat,parts=fit(s,**kw)
   stat.update(scenario=scen)
   fits.append(stat)
   if scen=='main':
    details.extend(parts);assert stat['dry_episodes']>=1
   a=stat['alpha_hour']
   if not np.isfinite(a):continue
   for key,m in [('shared_050',.50),('shared_065',.65),('shared_080',.80)]:
    b=separate(q,a,m);quick=q-b; fb=c*b*86.4;fq=c*quick*86.4
    assert np.array_equal(np.isfinite(fb),qc) and np.array_equal(np.isfinite(fq),qc)
    assert np.nanmin(quick)>=0 and np.nanmin(b)>=0
    np.testing.assert_allclose(fb+fq,total,equal_nan=True,atol=1e-9)
    row=dict(station=s,alpha_scenario=scen,BFI_scenario=key,alpha_h=a,alpha_d=a**24,BFImax=m,n_Q=flow.sum(),n_paired=paired.sum(),BFI_all_Q=b[flow].sum()/q[flow].sum(),BFI_paired=b[paired].sum()/q[paired].sum(),base_fraction_flux=fb[paired].sum()/total[paired].sum(),mean_total_kg_day=total[paired].mean(),mean_base_kg_day=fb[paired].mean(),mean_quick_kg_day=fq[paired].mean(),sd_base=fb[paired].std(ddof=1),sd_quick=fq[paired].std(ddof=1),max_mass_error_kg_day=np.nanmax(abs(fb+fq-total)))
    sensitivity.append(row)
    if scen=='main' and key=='shared_065':
     for name,vec in [('Q_m3s',q),('Cl_mg_L',c),('base_m3s',b),('quick_m3s',quick),('total_kg_day',total),('base_alloc_kg_day',fb),('quick_alloc_kg_day',fq)]:
      full[s+'_'+name]=vec
     # Confirm the forward recursion is invariant to truncation at three boundaries.
     for cut in [va,te,te+1000]:
      np.testing.assert_array_equal(b[:cut],separate(q[:cut],a,m))
     row=row.copy()
     row.update(sd_total=total[paired].std(ddof=1),n_cl=np.sum(sub&np.isfinite(c)),n_test=sub.sum(),n_resets_test=np.sum(flow&~np.isfinite(np.roll(q,1))),hourly_q_coverage_pct=100*flow.sum()/sub.sum(),alpha_episodes=stat['dry_episodes'],alpha_windows=stat['retained_blocks'])
     outcomes.append(row)
  # Retrospective sensitivity only, common pairs under each independent perturbation.
  alts={f'Q_at_t{j:+d}h':Q[s+'_Q'].shift(-j).to_numpy() for j in [-6,-3,-1,1,3,6]}
  alts['at_least_4_cl_and_q']=np.where((N[s+'_Q']>=4)&(N[s+'_Cl']>=4),q,np.nan)
  if s in WSC:
   df=read(root/f'flow_fix/hourly_{WSC[s]}.csv')
   for name in ['Q_strict_m3s','Q_raw_m3s','Q_raw_strict_m3s']:
    alts[name]=df[name].to_numpy()
  for name,qx in alts.items():
   z=paired&np.isfinite(qx);fx=c[z]*qx[z]*86.4;fo=total[z]
   timing.append(dict(station=s,alt=name,n=z.sum(),n_removed=paired.sum()-z.sum(),original_mean_common=fo.mean(),alt_mean_common=fx.mean(),change_pct=(fx.mean()/fo.mean()-1)*100,common_mae=np.mean(abs(fx-fo)),full_original_mean=total[paired].mean(),selection_pct=(fo.mean()/total[paired].mean()-1)*100))
 fitdf=pd.DataFrame(fits);save(fitdf,'alpha.csv')
 dd=pd.DataFrame(details);assert (dd.last_hour<grid[va]).all() and (dd.weather_end_utc<=grid[va]+pd.Timedelta(hours=5)).all()
 save(dd,'segments.csv')
 sensitivity=pd.DataFrame(sensitivity);save(sensitivity,'parameters.csv')
 save(pd.DataFrame(timing),'Q_sensitivity.csv')
 summary=pd.DataFrame(outcomes)
 for name,u in [('shared_BFI',sensitivity.query("alpha_scenario=='main'")),('alpha',sensitivity.query("BFI_scenario=='shared_065'")),('combined',sensitivity)]:
  for col in ['BFI_all_Q','base_fraction_flux']:
   for func in ['min','max']:summary[name+'_'+col+'_'+func]=summary.station.map(u.groupby('station')[col].agg(func))
 save(summary,'flux_summary.csv')
 full.to_csv(base/'hourly_budget.csv',index_label='hour_start_est',float_format='%.14g')
 print(summary[['station','alpha_episodes','alpha_windows','alpha_h','alpha_d','BFI_all_Q','base_fraction_flux','mean_total_kg_day','combined_base_fraction_flux_min','combined_base_fraction_flux_max']].round(6).to_string(index=False))
if __name__=='__main__':analysis()
