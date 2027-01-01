from pathlib import Path
import os,hashlib,json
import pandas as pd,numpy as np
base=Path(__file__).resolve().parent
root=base.parent
stations=['MGCC','Old Derry','Levi','Fletchers','Belfountain','Silver','Cataract','Hwy10']
WSC={'Silver':'02HB008','Cataract':'02HB001'}
grid=pd.date_range('2015-03-31 10:00','2021-04-07 23:00',freq='h',name='hour_start_est')
va=grid.get_loc('2018-11-10 04:00');te=grid.get_loc('2019-06-18 03:00')
splits={'train':(0,va),'validation':(va,te),'test':(te,len(grid))}
def read(path):
 return pd.read_csv(path,index_col='hour_start_est',parse_dates=['hour_start_est'],float_precision='round_trip').reindex(grid)
def save(d,path):
 d.to_csv(base/path,index=False,encoding='utf-8-sig',float_format='%.12g')
def main():
 aq=read(root/'time_fix/rtwq.csv')
 six=read(base/'six.csv')
 X=pd.DataFrame(index=grid); H=X.copy(); ns=X.copy()
 pairs=[];missing=[]
 for i,s in enumerate(stations):
  for v in ('Cl','Ta'):
   k=s+'_'+v; X[k]=aq[k];ns[k]=aq[k+'_n']
  k=s+'_Q'
  if s in WSC:
   f=read(root/f'flow_fix/hourly_{WSC[s]}.csv')
   H[k]=f.Q_m3s;X[k]=f.Q_raw_strict_m3s;ns[k]=f.corrected_n_used
  else:
   H[k]=six[k];X[k]=six[k];ns[k]=six[s+'_n']
  c=X[s+'_Cl'];q=H[k];f=c*q*86.4
  assert ((f.notna())==(c.notna()&q.notna())).all()
  for split,(lo,hi) in splits.items():
   ix=grid[lo:hi]
   pairs.append(dict(station=s,split=split,n_hours=len(ix),n_Cl=c[ix].count(),n_Q=q[ix].count(),n_Q_input=X[k][ix].count(),n_flux=f[ix].count(),n_Cl_without_Q=(c[ix].notna()&q[ix].isna()).sum(),n_Q_without_Cl=(c[ix].isna()&q[ix].notna()).sum(),n_neither=(q[ix].isna()&c[ix].isna()).sum()))
   for seas,months in {'all':range(1,13),'Nov_Apr':[11,12,1,2,3,4],'May_Oct':[5,6,7,8,9,10],'DJF':[12,1,2],'MAM':[3,4,5],'JJA':[6,7,8],'SON':[9,10,11]}.items():
    idx=ix[ix.month.isin(months)]
    for name,ser in [('Cl',c),('Ta',X[s+'_Ta']),('Q_input',X[k]),('Q_budget',q),('Cl_flux',f)]:
     n=ser[idx].isna().sum()
     missing.append(dict(station=s,split=split,season=seas,variable=name,n_total=len(idx),n_missing=n,missing_pct=n*100/len(idx) if len(idx) else np.nan))
 assert (X.filter(like='_Cl')>0).where(X.filter(like='_Cl').notna(),True).all().all()
 assert not np.isinf(X).any().any() and len(X)==52790 and X.shape[1]==24
 for data,key in [(X,'features'),(H,'budget_Q'),(ns,'counts')]:
  data.to_csv(base/f'{key}.csv',index_label='hour_start_est',lineterminator='\r\n')
 save(pd.DataFrame(pairs),'pairs.csv');save(pd.DataFrame(missing),'missing.csv')
 print('sha256',hashlib.sha256((base/'features.csv').read_bytes()).hexdigest())
 print(pd.DataFrame(pairs).query("split=='test'").to_string(index=False))
if __name__=='__main__':main()
