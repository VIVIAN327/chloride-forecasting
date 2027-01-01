"""Offline input smoke. All records and mock coordinates are invented at runtime."""
from datetime import datetime, timedelta
import csv
import hashlib
import json
import lzma
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SHEETS = {'MGCC':'Credit MGCC','Old Derry':'Credit Old Derry','Levi':'Levi',
          'Fletchers':'Fletchers','Belfountain':'Belfountain','Silver':'Silver',
          'Cataract':'Credit Cataract','Hwy10':'Credit Hwy 10'}
START = datetime(2015,3,31,10)

def write_mock_workbook(path, tabs, cols, headers, rows):
    # Minimal workbook parts for the XML extractors, never reused as input.
    ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    rn='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    parts = [f'<row r="1">'+''.join(f'<c r="{k}1" t="s"><v>{j}</v></c>' for j,k in enumerate(cols))+'</row>']
    for n,row in enumerate(rows,2):
        parts.append(f'<row r="{n}">'+''.join(
            f'<c r="{k}{n}"><v>{value}</v></c>' for k,value in zip(cols,row))+'</row>')
    with zipfile.ZipFile(path,'w') as wb:
        sheets=[]; rels=[]
        for i,t in enumerate(tabs):
            sheets.append(f'<sheet name="{t}" r:id="r{i}"/>')
            rels.append(f'<Relationship Id="r{i}" Target="worksheets/sheet{i}.xml"/>')
            wb.writestr(f'xl/worksheets/sheet{i}.xml',f'<worksheet xmlns="{ns}"><sheetData>'+
                        ''.join(parts)+'</sheetData></worksheet>')
        wb.writestr('xl/workbook.xml',f'<workbook xmlns="{ns}" xmlns:r="{rn}"><workbookPr/><sheets>'+
                    ''.join(sheets)+'</sheets></workbook>')
        wb.writestr('xl/_rels/workbook.xml.rels','<Relationships>'+''.join(rels)+'</Relationships>')
        wb.writestr('xl/sharedStrings.xml',f'<sst xmlns="{ns}">'+
                    ''.join(f'<si><t>{v}</t></si>' for v in headers)+'</sst>')

def fake_inputs(d):
    inp=d/'inputs'
    (inp/'discharge').mkdir(parents=True)
    with (inp/'coordinates.csv').open('w',newline='',encoding='utf8') as fp:
        wr=csv.writer(fp)
        wr.writerow(['station','latitude','longitude'])
        wr.writerows((s,20+i,-30-i) for i,s in enumerate(SHEETS))
    day=(START-datetime(1899,12,30)).days
    write_mock_workbook(inp/'RTWQ.xlsx',SHEETS.values(),'ABCD',
                        ['date','time','Chloride (mg/L)','Air Temp (deg C)'],
                        [(day,(10+k/4)/24,y,a) for k,y,a in [(0,1,2),(0,1,2),(1,7,8),(4,0,3)]])
    for s in SHEETS:
        if s in ('Silver','Cataract'):
            continue
        cols={'MGCC':'MNPQ','Old Derry':'JKWX'}.get(s,'KLMN')
        write_mock_workbook(inp/'discharge'/(s+'.xlsx'),
                            ['Credit Old Derry' if s=='Old Derry' else 'Sheet1'],cols,
                            ['date','time','floor','Discharge (m3/s)'],
                            [(day,(10+k/4)/24,day+(10+k//4)/24,v) for k,v in [(0,2),(1,6),(4,-5),(5,3),(5,7)]])
    wsc=d/'work/flow_fix'
    data=wsc/'source'
    data.mkdir()
    for st in ['02HB001','02HB008']:
        met={'features':[{'properties':{'STATION_NAME':'Generated','STATION_NUMBER':st},
                          'geometry':{'coordinates':[-30,20]}}]}
        dt={'features':[{'properties':{'DATE':(START+timedelta(days=j)).date().isoformat(),'DISCHARGE':1+j,'DISCHARGE_SYMBOL_EN':''}} for j in (0,1)]}
        (data/f'{st}_station.json').write_text(json.dumps(met),encoding='utf8')
        (data/f'{st}_Hydat_daily.json').write_text(json.dumps(dt),encoding='utf8')
        for series in ['corrected','raw']:
            with lzma.open(data/f'Discharge.Working@{st}.20110101_{series}.csv.xz','wt',encoding='utf8',newline='') as out:
                out.write('# Location: Generated\n# UTC-05:00\n# Instantaneous Values\n# Value units: m^3/s\n'+'# mock\n'*10)
                w=csv.writer(out)
                w.writerow(['Timestamp (UTC-05:00)','ISO 8601 UTC','Approval Level','Grade','Value','Qualifiers'])
                for i in range(4*24*2):
                    t=START.replace(hour=0)+timedelta(minutes=15*i)
                    grade=10 if i==44 else -1
                    w.writerow([str(t),(t+timedelta(hours=5)).isoformat()+'Z','Approved',grade,(1 if series=='raw' else 2)+i//96,''])
    files=[dict(path=p.relative_to(wsc).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in data.iterdir()]
    (wsc/'sources.json').write_text(json.dumps(files),encoding='utf8')

def test():
    with tempfile.TemporaryDirectory(prefix='synthetic_inputs_') as folder:
        d=Path(folder)
        for rel in ('input_step.py','work/time_fix/rebuild_rtwq.py','work/rebuild/rebuild_six_Q.py',
                    'work/rebuild/prepare.py','work/flow_fix/build_hourly.py','work/flow_fix/fetch_wsc.py'):
            (d/rel).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(ROOT/rel,d/rel)
        (d/'work/reextract').mkdir()
        (d/'PRIVATE_RUN').write_text('Generated test only.',encoding='utf8')
        fake_inputs(d)
        for action in ('stations','features'):
            result=subprocess.run([sys.executable,'-B','input_step.py',action],cwd=d,stdout=subprocess.PIPE)
            if result.returncode:
                print(result.stdout.decode('utf8',errors='replace'))
                result.check_returncode()
        def data(name):
            return pd.read_csv(d/'work/rebuild'/(name+'.csv'),index_col=0,parse_dates=True)
        x,q,counts=data('features'),data('budget_Q'),data('counts')
        assert x.shape==(52790,24) and x.index[0]==START
        assert x.index.is_unique and (x.index[1:]-x.index[:-1]==pd.Timedelta('1h')).all()
        for s in SHEETS:
            assert counts[s+'_Cl'].iloc[0]==2 and x[s+'_Cl'].iloc[0]==4
            assert x[s+'_Ta'].iloc[0]==5 and x[s+'_Ta'].iloc[1]==3
            assert np.isnan(x[s+'_Cl'].iloc[1]) and np.isnan(x[s+'_Q'].iloc[1])
            if s in ('Silver','Cataract'):
                assert q[s+'_Q'].iloc[1]==2 and x[s+'_Q'].iloc[0]==1
            else:
                assert x[s+'_Q'].iloc[0]==4 and np.isnan(q[s+'_Q'].iloc[1])
        print('PASS synthetic inputs: 8 sheet mappings, 6 private-format discharge sheets, '
              '2 mock gauge products, duplicate/conflict handling, nonpositive chloride, '
              'grade masking, distinct budget flow, 52790 x 24 feature clock. No downloads.')

if __name__=='__main__':
    test()
