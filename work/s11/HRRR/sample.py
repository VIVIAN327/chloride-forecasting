"""Lock support and time alignment before estimating any scores."""
from pathlib import Path
import numpy as np, pandas as pd, hashlib,os,json
root=Path(__file__).resolve().parent
work=root.parent.parent
sites=['MGCC','Old Derry','Levi','Fletchers','Belfountain','Silver','Cataract','Hwy10']
seeds=[42,43,45,46,47,48,49,50,51]
limits=['2018-07-14','2019-10-01','2020-04-01','2021-04-01']
def align():
 z=np.load(root/'weather.npz');assert sites==z['sites'].tolist()
 vals=z['values'];yc=z['cycles'].astype('datetime64[h]').astype('int64')
 fp=work/'rebuild/features.csv'
 expected=json.loads((work/'day3/experiment.json').read_text(encoding='utf-8-sig'))['source_sha256']
 if hashlib.sha256(fp.read_bytes()).hexdigest()!=expected:raise ValueError('Features differ from this run')
 frame=pd.read_csv(fp,index_col=0,parse_dates=[0])
 assert list(frame)==[s+'_'+v for s in sites for v in ['Cl','Ta','Q']]
 t=frame.index; assert (t==pd.date_range(t[0],t[-1],freq='h')).all()
 assert t.equals(pd.date_range('2015-03-31 10:00','2021-04-08',inclusive='left',freq='h'))
 x=frame.to_numpy(dtype=np.float64,copy=True);assert x.shape==(len(t),24)
 x[:,::3]=np.where(x[:,::3]>0,x[:,::3],np.nan)
 pos=t.searchsorted(pd.to_datetime(limits))
 tr=x[pos[0]:pos[1]]; mu=np.nanmean(tr,0);sd=np.nanstd(tr,0);med=np.nanmedian(tr,0)
 xx=((np.where(np.isfinite(x),x,med)-mu)/sd).astype('float32')
 # s is index of first hourly target, never part of the predictor history.
 issue=t.to_numpy().astype('datetime64[h]').astype('int64')+5
 gr=pd.read_csv(root/'GRIB_clock.csv')
 gr['cyc']=pd.to_datetime(gr.cycle_utc).to_numpy().astype('datetime64[h]').astype('int64')
 gr['ready']=pd.to_datetime(gr.object_modified_utc,utc=True).dt.tz_localize(None).to_numpy().astype('datetime64[s]').astype('int64')+900
 avail=gr.pivot(index='cyc',columns='lead_h',values='ready').reindex(index=yc,columns=range(1,36)).fillna(1e14).to_numpy()
 n=len(t);weather={};has={};result={'X':xx,'raw':x[:,::3],'time':t.to_numpy(),'mu':mu,'sd':sd}
 details=pd.DataFrame({'issue_local':t})
 for age in [6,12]:
  cyc=((issue-age)//12)*12
  delta=issue-cyc
  assert delta.min()==age and delta.max()==age+11
  idx=pd.Index(yc).get_indexer(cyc);has[age]=(idx>=0)
  leads=delta[:,None]+np.arange(12)
  # Entry 0 is F01. At lead h, forecast end is issue + h.
  assert (cyc[:,None]+leads+1==issue[:,None]+np.arange(1,13)).all()
  mask=(idx>=0)
  wx=np.full((n,12,8,2),np.nan,dtype='float32')
  wx[mask]=vals[idx[mask,None],leads[mask]]
  ready=avail[idx[:,None],leads].max(1)
  ok=mask & (ready<=issue*3600)
  details['cycle'+str(age)+'_utc']=cyc.astype('datetime64[h]')
  details['age'+str(age)]=delta
  details['valid'+str(age)]=mask
  details['source'+str(age)]=ok
  result['W'+str(age)]=wx; result['ok'+str(age)]=ok
 joint=has[6]&has[12];summary=[]
 for part,lo,hi in zip(['fit','val','test'],pos,pos[1:]):
  start=np.arange(lo,hi-11); curr=start[:,None]+np.arange(-1,12)
  station=np.isfinite(x[:,::3][curr]).all(1)
  common=station.all(1)
  use=joint[start]
  for j,name in enumerate(sites+['all']):
   valid=common if name=='all' else station[:,j]
   s=start[valid & use]
   assert len(s)>10 and s.min()>=lo and s.max()+11<hi
   summary.append(dict(part=part,station=name,candidate=len(start),eligible=valid.sum(),met6=(valid&has[6][start]).sum(),met12=(valid&has[12][start]).sum(),paired=len(s),source6=int(result['ok6'][s].sum()) if part=='test' else '',source12=int(result['ok12'][s].sum()) if part=='test' else ''))
   result[part+str(j)]=s
   if j==8:details.loc[s,'common']=part
 # All test predictions and all early stopping decisions under both weather rules have identical support per site.
 assert np.all(np.isfinite(result['W6'][result['test8']]))
 pd.DataFrame(summary).to_csv('support.csv',index=False)
 details.iloc[pos[0]:pos[-1]].to_csv('hour_audit_local.csv',index=False)
 np.savez('locked.npz',**result)
 print(pd.DataFrame(summary).query("station=='all'").to_string(index=False))
 print('test sites',[(s,len(result['test'+str(j)])) for j,s in enumerate(sites)])
if __name__=='__main__':align()
