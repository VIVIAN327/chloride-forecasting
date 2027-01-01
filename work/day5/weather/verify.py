"""Verify score tables independently from daily records using Python's standard library."""
from pathlib import Path
import csv,gzip,math,statistics as st,json,hashlib
from datetime import date,timedelta
D=Path(__file__).resolve().parent
P=D if D.name=='reproduce' else D.parents[2]/'outputs/Day5_Supplementary/Weather/reproduce'
O=P.parent
def rows(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
e={(v['grid_id'],v['end_utc_next_day'],v['date']):v for v in rows(P/'ERA5_daily.csv.gz')}
o={(v['code'],v['date']):v for v in rows(P/'ECCC_daily.csv')}
assert len(e)==1463*8*3 and len(o)==1461*4
ds=[(date(2017,4,1)+timedelta(days=i)).isoformat() for i in range(1461)]
def good(r,k):
    if k not in ('tp_mm','rain_mm'):
        return r[k]!='' and r[k+'_flag']==''
    return r[k]!='' and r[k+'_flag'] in ('','T')
errors=[]
for rec in rows(O/'Precipitation_overview.csv'):
    k=rec['field']
    values=[]
    for d in ds:
        g=o[rec['code'],d]
        if good(g,k):
            a=e[rec['grid_id'],rec['end_utc_next_day'],d]
            values.append((float(g[k]),float(a['liquid_mm' if k=='rain_mm' else k])))
    assert len(values)==int(rec['n'])
    if not values:
        assert rec['r']=='' and rec['MAE_mm']==''
        continue
    x,y=zip(*values)
    err=[b-a for a,b in values]
    stats=[st.correlation(x,y),st.mean(abs(z) for z in err),math.sqrt(st.mean(z*z for z in err)),st.mean(err)]
    errors.extend(abs(s-float(rec[c])) for s,c in zip(stats,['r','MAE_mm','RMSE_mm','bias_mm']))
assert len(errors)==300 and max(errors)<1e-9
t=rows(O/'Snow_overview.csv')
for rec in t:
    n=[0,0,0,0]
    for d,f in zip(ds,ds[1:]):
        a,b=o[rec['code'],d],o[rec['code'],f]
        if all(good(r,'snow_cm') and float(r['snow_cm'])==0 and good(r,'depth_cm') for r in [a,b]) and float(a['depth_cm'])>0:
            drop=float(a['depth_cm'])-float(b['depth_cm'])>=1
            melt=float(e[rec['grid_id'],rec['end_utc_next_day'],d]['melt_mm'])>=1
            n[(0 if melt else 2)+(0 if drop else 1)]+=1
    assert n==[int(rec[c]) for c in ['hits','false_alarms','misses','correct_negatives']]
assert len(t)==39
base=rows(O/'Precipitation_overview.csv')
from earlier import generate
generate(P)
prior=rows(P/'Earlier_Georgetown.csv')
old=[]
for ref in prior:
    row=next(r for r in base if r['code']=='6152695' and r['grid_id']==ref['grid_id'] and r['selection']=='same_cell' and r['field']==ref['field'] and r['end_utc_next_day']==ref['end_utc_next_day'])
    for k in ['n','weekend_n','r','MAE_mm','RMSE_mm','bias_mm']:
        old.append(abs(float(row[k])-float(ref[k])))
assert len(old)==24 and max(old)<1e-9
assert all(0<=float(r['coverage_pct'])<=100 for r in rows(O/'Observation_QA.csv'))
if D==P:
    for f in (P/'recalculated').glob('*.csv'):
        assert f.read_bytes()==(O/f.name).read_bytes(),f.name
    print('Recalculation files checked',len(list((P/'recalculated').glob('*.csv'))))
summary=dict(precipitation_values_verified=len(errors),max_absolute_difference=max(errors),snow_confusion_tables_verified=len(t),prior_georgetown_entries_verified=len(old),prior_georgetown_max_absolute_difference=max(old),result='PASS')
print(summary)
if D!=P:
    (O/'Verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

