"""Retrieve the invariant fields and metadata from the same GDEX subset as TP."""
from pathlib import Path
from urllib.request import urlopen
import hashlib, csv
from fetch_tp import blocks, here, base

def obtain(name, source):
    with urlopen(source,timeout=60) as response:
        b=response.read()
    if name.endswith('.das'):
        assert b'GRIB_stepType "accum"' in b and b'GRIB_units "m"' in b
    else:
        assert b'latitude' in b and b'longitude' in b and b'[0][' in b
    (here/name).write_bytes(b)
    return (name,source,hashlib.sha256(b).hexdigest())

def main():
    rows=[]
    for field,code in [('cl','000026'),('lsm','000172')]:
        stem=f'{field}_{code}'
        url=base+'files/d633008/e5land.oper.invariant/202601/'
        url+=f'e5land.oper.invariant.{stem}.2026010101-2026010101.nc.ascii?{field}%5B0%5D%5B461:1:467%5D%5B2799:1:2806%5D'
        rows.append(obtain(stem+'.ascii',url))
    first=next(blocks())[0].split('.dods?',1)[0]+'.das'
    rows.append(obtain('tp_228.das',first))
    with (here/'static_sources.csv').open('w',encoding='utf-8',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(('file','url','sha256'))
        w.writerows(rows)

if __name__=='__main__':
    main()
