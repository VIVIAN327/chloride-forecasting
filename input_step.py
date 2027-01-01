"""Rebuild the study's inputs in an isolated, writable, untracked worktree."""
import argparse
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'work'
INPUT = ROOT / 'inputs'
SITES = ('MGCC','Old Derry','Levi','Fletchers','Belfountain','Silver','Cataract','Hwy10')
ERA = WORK / 'reextract'
RAIN = WORK / 'event_mechanisms' / 'rainfall'
COORD = ERA / 'confirmed_coordinates.csv'

def need(*paths):
    bad = [str(f.relative_to(ROOT)) for f in paths if not f.is_file()]
    if bad:
        raise SystemExit("Required local inputs missing: " + ', '.join(bad) + ". See docs/INPUTS.md.")

def stations():
    source = INPUT / 'coordinates.csv'
    need(source)
    fields = ['station','latitude','longitude','streamflow_latitude','streamflow_longitude']
    with source.open(encoding='utf-8-sig',newline='') as fp:
        data=list(csv.DictReader(fp))
    if len(data)!=len(SITES) or {x.get('station') for x in data}!=set(SITES):
        raise ValueError('Provide exactly one row for each name in docs/INPUTS.md.')
    rows={x['station']:x for x in data}
    for key in SITES:
        row=rows[key]
        for lat,lon in [fields[1:3], fields[3:5]]:
            if lat==fields[3] and not row.get(lat) and not row.get(lon):
                continue
            if not (row.get(lat) and row.get(lon)):
                raise ValueError(f'Missing coordinate pair {key}: {lat}, {lon}')
            y, x=float(row[lat]),float(row[lon])
            if not (math.isfinite(x) and math.isfinite(y) and -180<x<0 and 0<y<90):
                raise ValueError('Expected decimal degrees with north positive and west negative.')
    with COORD.open('w',encoding='utf-8',newline='') as fp:
        writer=csv.DictWriter(fp,fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows[s] for s in SITES)
    print('Validated and staged station file locally.')

def run(*scripts):
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH='',PYTHONIOENCODING='utf-8',
             Q_BOOKS=str(INPUT/'discharge'), OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    for spec in scripts:
        name,*args=spec.split()
        p=WORK/name
        need(p)
        print('Running',spec,flush=True)
        subprocess.run([sys.executable,'-B','-X','utf8',str(p),*args],env=env,cwd=ROOT,check=True)

def main(argv=None):
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        raise SystemExit('Use Python with assertions enabled.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('stations','fetch-wsc','features','fetch-era','era',
        'fetch-eccc','weather','recession','fetch-flow','flow','fetch-gfs','gfs','rainfall','grid-effect','smoke'))
    action=parser.parse_args(argv).action
    if action!='smoke' and ((ROOT/'.git').exists() or not (ROOT/'PRIVATE_RUN').is_file()):
        raise SystemExit('Run study.py stage first. Execute input steps from the private copy.')
    if action=='smoke':
        run('rebuild/input_smoke.py')
        return
    if action=='stations':
        stations()
        return
    need(COORD)
    if action=='fetch-wsc':
        run('flow_fix/fetch_wsc.py')
    elif action=='features':
        need(INPUT/'RTWQ.xlsx', WORK/'flow_fix/sources.json',
             *(INPUT/'discharge'/(s+'.xlsx') for s in SITES if s not in ('Silver','Cataract')))
        run('time_fix/rebuild_rtwq.py','rebuild/rebuild_six_Q.py',
            'flow_fix/build_hourly.py','rebuild/prepare.py')
    elif action=='fetch-era':
        run('reextract/metadata.py','reextract/fetch_tp.py','reextract/extract_smlt.py',
            'event_mechanisms/rainfall/fetch_sf.py')
    elif action=='era':
        need(ERA/'precip_sources.csv',ERA/'cl_000026.ascii',ERA/'lsm_000172.ascii')
        run('reextract/assemble.py','reextract/verify.py')
    elif action=='fetch-eccc':
        need(ERA/'data/station_grid.csv')
        run('metcheck/get_gt.py','day5/weather/fetch.py')
    elif action=='weather':
        need(WORK/'rebuild/features.csv',WORK/'metcheck/gt_6152695.json',
             ERA/'data/station_grid.csv',RAIN/'months/sf_2015-03.npz')
        run('event_mechanisms/rainfall/water.py','day5/weather/stage.py',
            'day5/weather/score.py','day5/weather/verify.py')
    elif action=='recession':
        need(WORK/'rebuild/features.csv', ERA/'data/grid_hourly_signed.csv')
        run('rebuild/recession.py','rebuild/fixed_checks.py')
    elif action=='fetch-flow':
        run('day5/availability/evidence.py flow')
    elif action=='flow':
        need(WORK/'rebuild/flux_CI.csv', WORK/'day5/availability/cache/WSC_bbox',
             INPUT/'cvc_map/official_CVC_map_points.json',INPUT/'cvc_map/cvc_monitoring_map_page.html')
        if not (WORK/'mechanisms/catchments.csv').exists():
            need(INPUT/'flow_areas.csv')
        with COORD.open(encoding='utf8') as fp:
            for x in csv.DictReader(fp):
                if x['station'] not in ('MGCC','Old Derry') and not x['streamflow_latitude']:
                    raise ValueError('Flow pairing needs the six supplied flow locations. See docs/INPUTS.md.')
        run('day5/availability/flow.py')
    elif action=='fetch-gfs':
        need(*(WORK/'day3/runs/y2020/42/predictions/test'/s/'CNN_GRU.npz' for s in SITES))
        run('day5/availability/evidence.py','day5/nwp_pilot/timestamps.py')
    elif action=='gfs':
        need(ROOT/'outputs/Day5_Supplementary/NWP_pilot/Pilot_origins.csv')
        if not os.environ.get('QGIS_HOME'):
            raise SystemExit('Set QGIS_HOME and GDAL_BIN as in docs/INPUTS.md.')
        run('day5/availability/gfs.py','day5/nwp_pilot/fields.py','day5/nwp_pilot/check.py')
    elif action=='rainfall':
        need(RAIN/'water_hourly_UTC.csv.gz', RAIN.parent/'network_matched.csv')
        run('event_mechanisms/rainfall/liquid_scores.py','event_mechanisms/rainfall/blocks.py',
            'event_mechanisms/rainfall/crosswalk.py')
    elif action=='grid-effect':
        need(RAIN/'paired_intervals.csv')
        run('day5/grid_effect/grid_effect.py')

if __name__=='__main__':
    main()
