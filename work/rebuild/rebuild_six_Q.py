from pathlib import Path
import numpy as np,pandas as pd,json,zipfile,xml.etree.ElementTree as et,re,os
base=Path(__file__).resolve().parent
root=Path(os.environ.get('Q_BOOKS','inputs/discharge'))
g=pd.date_range('2015-03-31 10:00','2021-04-07 23:00',freq='h')
def sheet_path(s):
 return s.lstrip('/') if s.startswith(('/xl/','xl/')) else 'xl/'+s

audit=[];wide=pd.DataFrame(index=g)
for short in ['MGCC','Old Derry','Levi','Fletchers','Belfountain','Hwy10']:
 st='Credit Old Derry' if short=='Old Derry' else short
 file=root/(short+'.xlsx')
 with zipfile.ZipFile(file) as z:
  book=et.fromstring(z.read('xl/workbook.xml'));rel={r.attrib['Id']:r.attrib['Target'] for r in et.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
  prop=book.find('{*}workbookPr')
  assert prop is None or prop.get('date1904','0') in ('false','0')
  sheets={i.attrib['name']:sheet_path(rel[i.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']]) for i in book.findall('{*}sheets/{*}sheet')}
  tab='Credit Old Derry' if st=='Credit Old Derry' else 'Sheet1'
  d,t,h,q={'MGCC':'MN'+'PQ','Old Derry':'JKWX'}.get(short,'KLMN')
  pattern=re.compile(rb'<c r="(['+(d+t+h+q).encode()+rb'])([0-9]+)"([^>]*)>(?:(?:<f[^>]*?/>|<f[^>]*>[^<]*</f>))?<v>([0-9.E+e-]+)</v>')
  v={k:{} for k in (d,t,h,q)}
  with z.open(sheets[tab]) as raw:
   tail=b''
   while buf:=raw.read(4*1024*1024):
    chunk=tail+buf;cut=chunk.rfind(b'</row>')+6
    if cut<6:tail=chunk;continue
    for col,i,attrs,x in pattern.findall(chunk[:cut]):
     if b't="' in attrs and b't="n"' not in attrs:continue
     if int(i)>1:v[col.decode()][int(i)]=float(x)
    tail=chunk[cut:]
  data=pd.DataFrame(v); r=data[data[d].between(40000,50000)&data[t].notna()].copy()
  r.index=pd.to_datetime(r[d]+r[t],origin='1899-12-30',unit='D').dt.round('s')
  r=r[(r.index>=g[0])&(r.index<g[-1]+pd.Timedelta(hours=1))]
  shift=(r.index.floor('h')!=pd.to_datetime(r[h],origin='1899-12-30',unit='D').dt.round('s')).sum()
  x=r[q].where(r[q].ge(0)); rep=x.groupby(level=0);conf=(rep.nunique()>1).sum()
  by_ts=rep.mean().where(rep.nunique()<=1); b=by_ts.groupby(by_ts.index.floor('h'))
  y=b.mean().reindex(g); n=b.count().reindex(g,fill_value=0)
  if not y.notna().any():
   raise ValueError(f'{short}: no usable discharge. Check workbook columns and cached numeric values.')
  audit.append(dict(station=short,book=file.name,sheet=tab,columns=d+t+h+q,records=len(x),time_disagrees_floor=shift,duplicate_records=len(x)-x.index.nunique(),conflicting_times_excluded=conf,negative=int((r[q]<0).sum()),valid_hours=y.count(),test_hours=y.loc['2019-06-18 03:00':].count()))
  wide[short+'_Q']=y;wide[short+'_n']=n
  print(audit[-1],flush=True)
pd.DataFrame(audit).to_csv(base/'six_checks.csv',index=False,encoding='utf-8-sig')
wide.to_csv(base/'six.csv',index_label='hour_start_est')
