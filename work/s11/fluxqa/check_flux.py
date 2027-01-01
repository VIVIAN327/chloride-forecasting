"""Check availability and flux counts. Requires Python 3.10+, numpy and pandas.
Run with RTWQ workbook, revised hourly_budget.csv, and optionally --legacy ORIGINAL.csv
for comparison to the earlier matrix. The last positional argument is
the destination directory. Both hourly files contain study-specific observations and are not distributed.
All rates are the arithmetic mean of 86.4 * C (mg/L) * Q (m3/s) over paired hours, in kg/day.
No missing hours are extrapolated. The intermediate calculation retains the legacy preprocessing,
changing only the requirement for a strictly positive reported chloride value. It is diagnostic.
Raw data, times of individual readings and absolute paths are never exported.

The subhourly audit measures co-availability of numeric fields. A positive chloride reading with
no numeric SC (specific conductivity) does not establish the original measurement procedure.
The RTWQ export may have been screened after calculation, may use different instruments or
may not contain the source series. SC values are checked for presence, not validity or accuracy.
"""
import argparse
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import numpy as np
import pandas as pd

SITES = {'MGCC':'Credit MGCC','Old Derry':'Credit Old Derry','Levi':'Levi','Fletchers':'Fletchers',
         'Belfountain':'Belfountain','Silver':'Silver','Cataract':'Credit Cataract','Hwy10':'Credit Hwy 10'}
START = pd.Timestamp('2015-03-31 10:00')
TEST = pd.Timestamp('2019-06-18 03:00')
END = pd.Timestamp('2021-04-08 00:00')
EXCEL = pd.Timestamp('1899-12-30')
HR = pd.date_range(START,END,freq='h',inclusive='left')
X = HR[HR>=TEST]
assert len(X)==15837 and len(HR)==52790

def parse_index(book):
    rel={i.attrib['Id']:i.attrib['Target'] for i in ET.fromstring(book.read('xl/_rels/workbook.xml.rels'))}
    wb=ET.fromstring(book.read('xl/workbook.xml'))
    assert wb.find('{*}workbookPr').get('date1904','0') in ['false','0']
    tabs={i.get('name'):'xl/'+rel[next(v for k,v in i.attrib.items() if k.endswith('}id'))]
          for i in wb.findall('{*}sheets/{*}sheet')}
    sst=[''.join(t.text or '' for t in i.iter() if t.tag.endswith('}t')).strip()
         for i in ET.fromstring(book.read('xl/sharedStrings.xml'))]
    return tabs,sst

def rows(worksheet):
    leftover=b''
    while True:
        buf=worksheet.read(1024*1024)
        if not buf:break
        seg=(leftover+buf).split(b'</row>')
        leftover=seg.pop()
        yield from seg

def parse_fields(worksheet,sst):
    # This parser applies to the plain numeric cells and shared strings in the supplied RTWQ export.
    fields=['date','time','Chloride (mg/L)','Specific Conductivity (uS/cm)']
    header=re.compile(rb'<c r="([A-Z]+)\d+"([^>]*?)(?:/>|>(.*?)</c>)',re.S)
    val=re.compile(rb'<v>([^<]*)</v>')
    source=rows(worksheet)
    positions={sst[int(val.search(x).group(1))]:k for k,t,x in header.findall(next(source))}
    cols=[positions[n] for n in fields]
    assert len(set(cols))==4 and all(len(k)==1 for k in cols)
    regex=re.compile(rb'<c r="(['+b''.join(cols)+rb'])\d+"([^>]*?)(?:/>|>(.*?)</c>)',re.S)
    series=[]
    lo=(START-EXCEL).total_seconds()
    hi=(END-EXCEL).total_seconds()
    for row in source:
        vals={}
        for col,typ,elem in regex.findall(row):
            assert b'<f' not in elem, 'An Excel formula requires a new provenance check.'
            m=val.search(elem)
            if not m:continue
            if b't="s"' in typ:
                assert sst[int(m[1])] in ('','---','.')
            else:
                vals[col]=float(m[1])
        date,time,c,sc=[vals.get(k,np.nan) for k in cols]
        if not np.isfinite(date+time):
            assert not np.isfinite(c) and not np.isfinite(sc)
            continue
        ts=round((date+time)*86400)
        if lo<=ts<hi:
            series.append((ts,c,sc))
    s=pd.DataFrame(series,columns=['seconds','C','SC'])
    s.index=EXCEL+pd.to_timedelta(s.pop('seconds'),unit='s')
    s.loc[s.C<=0,'C']=np.nan
    dup=s.loc[s.index.duplicated(keep=False)]
    assert not dup.groupby(level=0).C.nunique().gt(1).any()
    # First non-null per variable. Only numeric co-availability is used for SC.
    return s.groupby(level=0).first()

def run(args):
    budget=pd.read_csv(args.hourly,index_col=0,parse_dates=True)
    assert budget.index.equals(HR)
    old=pd.read_csv(args.legacy,low_memory=False) if args.legacy else None
    if old is not None:
        old.index=pd.to_datetime(old.pop('DateTime'),format='%m/%d/%Y %H:%M')
        old=old.loc[TEST:END-pd.Timedelta(hours=1)]
        assert old.index.equals(X)
    supply=[]
    flux=[]
    with ZipFile(args.workbook) as book:
        tabs,sst=parse_index(book)
        for name,sheet in SITES.items():
            with book.open(tabs[sheet]) as f:
                s=parse_fields(f,sst)
            h=s.resample('h').mean().reindex(HR)
            np.testing.assert_allclose(h.C,budget[name+'_Cl_mg_L'],atol=1e-8,rtol=1e-8,equal_nan=True)
            for label,t0 in [('study',START),('fixed',TEST)]:
                z=s.loc[t0:]
                u=h.loc[t0:]
                cp=z.C.notna()
                ep=z.SC.notna()
                supply.append(dict(station=name,period=label,unique_subhourly_times=len(z),
                                   positive_C_and_numeric_SC=int((cp&ep).sum()),
                                   positive_C_without_numeric_SC=int((cp&~ep).sum()),
                                   numeric_SC_without_positive_C=int((~cp&ep).sum()),
                                   neither=int((~cp&~ep).sum()),
                                   hours_with_positive_C=int(u.C.notna().sum()),
                                   hours_with_C_but_no_numeric_SC=int((u.C.notna()&u.SC.isna()).sum())))
            if old is None:continue
            suffix=' - '+{'Fletchers':'Fletcher','Hwy10':'Credit Hwy10'}.get(name,sheet)
            co=old['Chloride Concentration'+suffix]
            qo=pd.to_numeric(old['Streamflow'+suffix],errors='coerce')
            fo=86.4*pd.to_numeric(old['Salt Flux'+suffix],errors='coerce')
            np.testing.assert_allclose(fo,86.4*co*qo,atol=1e-7,rtol=1e-10,equal_nan=True)
            assert co.notna().all() and (co>=0).all() and (qo.dropna()>=0).all()
            c=h.C.loc[X]
            q=budget.loc[X,name+'_Q_m3s']
            assert q.dropna().ge(0).all()
            new=86.4*c*q
            np.testing.assert_allclose(new,budget.loc[X,name+'_total_kg_day'],atol=1e-6,rtol=1e-8,equal_nan=True)
            retained=fo.where(co.gt(0))
            if name=='Fletchers':
                rebuilt=h.C.fillna(0).rolling(5,min_periods=1,center=True).mean().loc[X]
                np.testing.assert_allclose(rebuilt,co,rtol=1e-7,atol=1e-6)
                # The maximum hourly value is supported by four available quarter-hour readings.
                peak=h.C.idxmax()
                select=s.loc[peak:peak+pd.Timedelta(minutes=59)]
                assert len(select)==4 and select.notna().all().all() and np.isclose(select.C.mean(),h.C.max())
            flux.append(dict(station=name,fixed_hours=len(X),legacy_positive_C=int(co.gt(0).sum()),
                             legacy_valid_flux=int(fo.count()),legacy_C_zero_flux_zero=int((co.eq(0)&fo.eq(0)).sum()),
                             legacy_positive_C_missing_revised_C=int((co.gt(0)&c.isna()).sum()),
                             legacy_C_positive_Q_available=int(retained.count()),
                             revised_valid_C=int(c.count()),revised_valid_Q=int(q.count()),revised_pairs=int(new.count()),
                             legacy_rate_kg_day=fo.mean(),legacy_positive_C_rate_kg_day=retained.mean(),
                             revised_rate_kg_day=new.mean(),revised_vs_legacy_percent=100*(new.mean()/fo.mean()-1)))
            print('Checked',name,flush=True)
    args.dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(supply).to_csv(args.dest/'C_SC_availability.csv',index=False,lineterminator='\n')
    if not flux:
        print('Authorized legacy series not supplied. Historical comparison omitted.')
        return
    pd.DataFrame(flux).to_csv(args.dest/'Flux_reconciliation.csv',index=False,lineterminator='\n',float_format='%.8f')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy',type=Path)
    for label in ['workbook','hourly','dest']:p.add_argument(label,type=Path)
    run(p.parse_args())

