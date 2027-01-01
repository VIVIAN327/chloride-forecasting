"""Rebuild RTWQ hourly chloride and air temperature with no infill. Python 3.12+, pandas, numpy.
hour_start_est = unshifted source Excel label. Fixed EST is a working assumption, not proof of a logger timezone.
Run with: python rebuild_rtwq.py [path-to-RTWQ-xlsx] [output-folder]
"""
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import re,sys,json,hashlib
from collections import Counter
import pandas as pd
import numpy as np
source=Path(sys.argv[1]) if len(sys.argv)>1 else Path('inputs/RTWQ.xlsx')
root=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parent
root.mkdir(exist_ok=True,parents=True)
first,end=pd.Timestamp('2015-03-31 10:00'),pd.Timestamp('2021-04-08')
hours=pd.date_range(first,end,freq='h',inclusive='left',name='hour_start_est')
assert len(hours)==52790
ALL={'MGCC':'Credit MGCC','Old Derry':'Credit Old Derry','Levi':'Levi','Fletchers':'Fletchers','Belfountain':'Belfountain','Silver':'Silver','Cataract':'Credit Cataract','Hwy10':'Credit Hwy 10'}
out=pd.DataFrame(index=hours); checks=[]; dup=[]; nonpos=[];changes=[];hourcounts=[];dst=[];miss=[]
def sheet_path(s):
 return s.lstrip('/') if s.startswith(('/xl/','xl/')) else 'xl/'+s

def resolve(z):
 rel={x.attrib['Id']:x.attrib['Target'] for x in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
 wb=ET.fromstring(z.read('xl/workbook.xml'));assert (wb.find('{*}workbookPr') is None or wb.find('{*}workbookPr').get('date1904','0') in ['false','0'])
 tabs={x.get('name'):sheet_path(rel[next(v for k,v in x.attrib.items() if k.endswith('}id'))]) for x in wb.findall('{*}sheets/{*}sheet')}
 strings=[''.join(t.text or '' for t in i.iter() if t.tag.endswith('}t')) for i in ET.fromstring(z.read('xl/sharedStrings.xml'))]
 return tabs,strings
def rows(inp):
 rem=b''
 while True:
  buf=inp.read(2**20)
  if not buf:break
  seg=(rem+buf).split(b'</row>');rem=seg.pop()
  yield from seg
rx=re.compile(rb'<c r="([A-Z]+)\d+"([^>]*?)(?:/>|>(.*?)</c>)',re.S)
rrow=re.compile(rb'<row r="(\d+)"')
rval=re.compile(rb'<v>([^<]*)</v>')
def scan(z,member,sst):
 with z.open(member) as inp:
  parts=rows(inp)
  header={sst[int(rval.search(v).group(1))].strip():k for k,t,v in rx.findall(next(parts))}
  want=[header[k] for k in ['date','time','Chloride (mg/L)','Air Temp (deg C)']]
  assert not len(set(want))<4
  print(station,member, want,flush=True)
  buf=[];markers=Counter()
  for row in parts:
   n=int(rrow.search(row).group(1));values={}
   for key,typ,nested in rx.findall(row):
    if key not in want:continue
    assert b'<f' not in nested
    g=rval.search(nested)
    if not g:continue
    v=g.group(1)
    if b't="s"' in typ:
     token=sst[int(v)].strip();assert token in ('','---','.'),token
     if values.get(b'A',0)>=42000:markers[token]+=1
    else:values[key]=float(v)
   day,fract,cl,ta=(values.get(k,np.nan) for k in want)
   if not np.isfinite(day+fract):
    assert not (np.isfinite(cl) or np.isfinite(ta)),n
    continue
   if day>44300:break
   if day<42000:continue
   buf.append((n,day+fract,cl,ta))
  raw=pd.DataFrame(buf,columns=['row','timestamp','Cl','Ta'])
  raw.index=pd.to_datetime(raw.pop('timestamp'),origin='1899-12-30',unit='D').dt.round('s')
  raw=raw.loc[(raw.index>=first)&(raw.index<end)]
  assert raw.index.is_monotonic_increasing
  return raw
with ZipFile(source) as z:
 tabs,sst=resolve(z)
 for station,sname in ALL.items():
  raw=scan(z,tabs[sname],sst)
  if raw.empty or not raw.Cl.notna().any() or not raw.Ta.notna().any():
   raise ValueError(f'{station}: no usable study rows. Check cached numeric cells, headers and dates.')
  rep=raw[raw.index.duplicated(keep=False)]
  bad=raw[raw.Cl<=0].copy()
  if len(bad):nonpos.append(bad.assign(station=station))
  cleaned=raw[['Cl','Ta']].copy()
  bytime=cleaned.groupby(level=0,sort=True)
  for col in ['Cl','Ta']:
   group=rep.groupby(level=0)[col]
   conflicts=group.nunique().gt(1)
   if conflicts.any():raise ValueError(f'Conflicting {station} {col} at {conflicts[conflicts].index.tolist()[:3]}')
  if len(rep):dup.append(rep.assign(station=station))
  cleaned.loc[cleaned.Cl<=0,'Cl']=np.nan
  # Per-column first non-null. Each timestamp contributes once, after conflict check.
  unique=bytime.first()
  assert not unique.Cl.le(0).any() and not (unique.Ta.lt(-50)|unique.Ta.gt(55)).any()
  assert not unique.index.duplicated().any()
  groups=unique.groupby(unique.index.floor('h'))
  avg=groups.mean().reindex(hours);num=groups.count().reindex(hours,fill_value=0)
  for col in ['Cl','Ta']:
   key=station+'_'+col;out[key]=avg[col];out[key+'_n']=num[col].astype(int)
   assert np.array_equal(out[key].isna(),out[key+'_n']==0)
   counts=rep.groupby(level=0)[col].count()
   missing=out[key].isna();allmissing=missing.groupby(missing.ne(missing.shift()).cumsum()).sum()
   for yr in sorted(hours.year.unique()):
    idx=hours.year==yr
    hourcounts.append(dict(station=station,variable=col,year=yr,hours=sum(idx),zero=(num.loc[idx,col]==0).sum(),one=(num.loc[idx,col]==1).sum(),two=(num.loc[idx,col]==2).sum(),three=(num.loc[idx,col]==3).sum(),four=(num.loc[idx,col]==4).sum(),more_than_four=(num.loc[idx,col]>4).sum()))
   checks.append(dict(station=station,sheet=sname,variable=col,units=('mg/L' if col=='Cl' else 'deg C'),source_rows=len(raw),raw_missing=raw[col].isna().sum(),nonpositive_removed=(len(bad) if col=='Cl' else 0),unique_times=len(unique),dup_groups=len(counts),dup_extra=len(raw)-len(unique),dup_all_missing=counts.eq(0).sum(),dup_one_numeric=counts.eq(1).sum(),dup_repeated_same=counts.gt(1).sum(),conflict=0,valid_samples=unique[col].count(),valid_hours=avg[col].count(),missing_hours=missing.sum(),longest_missing_h=allmissing.max(),one_sample_hours=(num[col]==1).sum(),under_four_valid_hours=num[col].between(1,3).sum(),more_than_four_hours=(num[col]>4).sum(),raw_min=raw[col].min(),raw_max=raw[col].max(),hourly_min=avg[col].min(),hourly_max=avg[col].max(),first_valid=avg[col].first_valid_index(),last_valid=avg[col].last_valid_index()))
   misses=avg[col].isna(); spans=misses.ne(misses.shift()).cumsum()
   for _,g in avg[misses].groupby(spans[misses]):miss.append(dict(station=station,variable=col,start=g.index[0],end=g.index[-1],missing_hours=len(g)))
  for dt in ['2016-03-13','2017-03-12','2018-03-11','2019-03-10','2020-03-08','2021-03-14','2015-11-01','2016-11-06','2017-11-05','2018-11-04','2019-11-03','2020-11-01']:
   t=pd.Timestamp(dt)+pd.Timedelta(hours=2 if '-03-' in dt else 1)
   dst.append(dict(station=station,label=t,rows=int(((raw.index>=t)&(raw.index<t+pd.Timedelta(hours=1))).sum()),unique_times=int(((unique.index>=t)&(unique.index<t+pd.Timedelta(hours=1))).sum()),Ta_n=num.loc[t,'Ta'],Cl_n=num.loc[t,'Cl']))
pd.DataFrame(checks).to_csv(root/'sample_audit.csv',index=False)
pd.DataFrame(hourcounts).to_csv(root/'annual_counts.csv',index=False)
pd.DataFrame(dst).to_csv(root/'dst.csv',index=False)
pd.DataFrame(miss).to_csv(root/'gaps.csv',index=False)
if dup:pd.concat(dup).to_csv(root/'duplicate_samples.csv')
if nonpos:pd.concat(nonpos).to_csv(root/'nonpositive_samples.csv')
out.to_csv(root/'rtwq.csv',float_format='%.15g')
print('COMPLETE',out.shape,flush=True)
