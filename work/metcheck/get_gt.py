import urllib.request as ur, json,pandas as pd
from pathlib import Path
url='https://api.weather.gc.ca/collections/climate-daily/items?CLIMATE_IDENTIFIER=6152695&datetime=2015-04-01/2021-03-31&limit=2500&f=json'
p=Path(__file__).resolve().parent/'gt_6152695.json'
if not p.exists():p.write_bytes(ur.urlopen(url,timeout=40).read())
d=pd.DataFrame(x['properties'] for x in json.loads(p.read_bytes())['features'])
print(len(d),d.iloc[0].to_dict(),flush=True)
print(d[['TOTAL_PRECIPITATION','TOTAL_PRECIPITATION_FLAG']].isna().sum(),d.TOTAL_PRECIPITATION_FLAG.value_counts(dropna=False))
