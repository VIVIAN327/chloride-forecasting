"""Fetch public ECCC Water Survey of Canada archives, retaining untouched originals and provenance."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, urllib.request, time, lzma

BASE=Path(__file__).resolve().parent
SRC=BASE/'source'
ARCHIVE='https://collaboration.cmc.ec.gc.ca/cmc/hydrometrics/www/UnitValueData/'
API='https://api.weather.gc.ca/collections/'
STATIONS={'02HB001':'Credit Cataract', '02HB008':'Silver'}

def fetch(name,url):
    p=SRC/name
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url,timeout=50) as res:
                payload=res.read()
                if name.endswith('.xz'):
                    assert payload.startswith(b'\xfd7zXZ')
                    with lzma.LZMAFile(__import__('io').BytesIO(payload)) as f:
                        assert 'Discharge' in f.read(500).decode('utf8',errors='replace')
                elif name.endswith('.pdf'): assert payload.startswith(b'%PDF')
                elif name.endswith('.json'):
                    record=json.loads(payload)
                    assert record['numberMatched']==record['numberReturned']>0
                rec={'path':str(p.relative_to(BASE).as_posix()),'url':url,
                     'retrieved_utc':datetime.now(timezone.utc).isoformat(),
                     'last_modified':res.headers.get('Last-Modified'),
                     'size_bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}
            p.write_bytes(payload)
            print(name,len(payload),flush=True)
            return rec
        except Exception:
            if attempt==3: raise
            time.sleep(1+attempt)

def main():
    SRC.mkdir(exist_ok=True)
    records=[]
    for st in STATIONS:
        for product in ['corrected','raw']:
            name=f'Discharge.Working@{st}.20110101_{product}.csv.xz'
            records.append(fetch(name,ARCHIVE+f'Discharge/{product}/02/'+name))
        records.append(fetch(f'{st}_station.json',API+f'hydrometric-stations/items?STATION_NUMBER={st}&limit=1&f=json'))
        records.append(fetch(f'{st}_Hydat_daily.json',API+f'hydrometric-daily-mean/items?STATION_NUMBER={st}&datetime=2015-03-01/2021-04-30&limit=5000&f=json'))
    records.append(fetch('UnitValueData_Disclaimer.pdf',ARCHIVE+'UnitValueData_Disclaimer.pdf'))
    (BASE/'sources.json').write_text(json.dumps(records,indent=2),encoding='utf8')

if __name__=='__main__':
    main()
