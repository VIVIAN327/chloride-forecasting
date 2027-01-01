"""Recreate the derived checks from authorized local runs. Never reads a published result archive."""
import argparse, io, json, subprocess, sys, tempfile
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import paired_skill as skill
import rankings, profiles

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'work'
OUT=ROOT/'outputs'/'Day3_Seeds_Rolling'
DEST=ROOT/'outputs'/'Checks'
PRED=OUT/'Predictions.zip'

def load(name):
    # Original analysis labels map to locally generated outputs.
    if name=='S05/Site_scores.csv':
        return pd.concat([pd.read_csv(WORK/'day3/scores'/f'{f}_station_summary.csv')
                          for f in ['fixed']+skill.YEARS],ignore_index=True)
    path={'S05/Station_rolling.csv':OUT/'Station_rolling.csv',
          'S05/Rolling_paired.csv':WORK/'day3/intervals/rolling_paired.csv',
          'S08/Station_features.csv':WORK/'mechanisms/station_features.csv',
          'S08/Associations.csv':WORK/'mechanisms/associations.csv'}[name]
    return pd.read_csv(path)

def write(name,table):
    DEST.mkdir(parents=True,exist_ok=True)
    table.to_csv(DEST/(name+'.csv'),index=False,float_format='%.15g')

def verify_core():
    if not PRED.is_file():
        subprocess.run([sys.executable,'-B','-X','utf8',str(WORK/'day3/export_pred.py')],cwd=ROOT,check=True)
    table,_,_,_=profiles.rebuild(load)
    write('Lead_profiles',table)
    write('Site_scores',load('S05/Site_scores.csv'))
    annual, draws = skill.regenerate(PRED)
    skill.compare(annual,skill.from_annual_tables(load))
    paired=skill.paired(annual,draws)
    skill.check_pairs(load,paired)
    write('Annual_skill',annual); write('Skill_blocks',draws); write('Paired_skill',paired)
    with ZipFile(PRED) as z:
        cfg=json.loads(z.read('Experiment.json'))
        assert cfg==json.loads((WORK/'day3/experiment.json').read_text(encoding='utf8'))
        v=rankings.validation_only(z,cfg)
        year,ranks,silver=rankings.test_scores(z,cfg)
    key=['fold','model']
    compare=v.merge(pd.read_csv(OUT/'Selection.csv'),on=key,validate='one_to_one')
    assert len(compare)==len(v)
    np.testing.assert_allclose(compare.validation_MAE,compare.validation_MAE_h0,rtol=1e-8)
    write('Validation_ranking',v);write('Annual_ranks_input',year);write('Station_ranks',ranks)
    write('Silver_threshold_by_seed',pd.DataFrame(silver))
    print('PASS lead profiles, skill, block intervals, selection and station ranks.')

def shap_archive():
    import itertools
    raw=WORK/'day4/shap'
    target=ROOT/'outputs/Day4_Interpretation/SHAP_raw.zip'
    with ZipFile(target,'x',allowZip64=True) as z:
        for f,s,st in itertools.product(['fixed']+skill.YEARS,skill.SEEDS,skill.SITES):
            for ext in ['json','npz']:
                p=raw/f/str(s)/(st+'.'+ext)
                z.write(p,p.relative_to(raw).as_posix())
    subprocess.run([sys.executable,'-B',str(WORK/'day4/raw_check.py'),str(target)],check=True)

def synthetic():
    """Use procedural series and fictitious predictors to test calendar and paired summaries only."""
    gen=np.random.default_rng(42)
    cfg=json.loads((ROOT/'config/study.json').read_text(encoding='utf8'))
    rows=[]
    with tempfile.TemporaryDirectory() as path:
        file=Path(path)/'artificial.zip'
        with ZipFile(file,'w') as z:
            for f,spec in cfg['design'].items():
                for part in ['validation','test']:
                    start=np.datetime64(spec['validation_start' if part=='validation' else 'test_start'])
                    hours=spec[part+'_hours']
                    u=np.arange(0,hours-11,48)
                    spec[part+'_common']=len(u)
                    for i,st in enumerate(cfg['stations']):
                        y=gen.normal(45+i*2,5,size=(len(u),12))
                        last=gen.normal(45+i*2,6,size=len(u))
                        d=dict(issue_time=start+u.astype('timedelta64[h]'),common=np.ones(len(u),dtype=bool),
                               actual=y,last_chloride=last,Persistence_0=np.repeat(last[:,None],12,axis=1))
                        for j,m in enumerate(rankings.methods):
                            for seed in cfg['seeds']:
                                d[m+'_'+str(seed)]=gen.normal(45+i*2,j+1,size=y.shape)
                        if f!='fixed' and part=='test':
                            for m in profiles.METHODS:
                                vals=[v for k,v in d.items() if k.startswith(m+'_')]
                                if not vals:vals=[gen.normal(40,5,size=y.shape)]
                                e=np.array(vals)-y
                                mse=(e**2).mean(axis=1)
                                rmse=np.sqrt(mse)
                                mae=np.abs(e).mean(axis=1)
                                ref=d['Persistence_0']-y
                                row=pd.DataFrame(dict(fold=f,station=st,model=m,part=part,subset='all',n=len(u),n_runs=len(vals),
                                      obs_sd=y.std(0),NSE=1-mse.mean(0)/y.var(0),MAE=mae.mean(0),RMSE=rmse.mean(0),
                                      RMSE_seed_sd=rmse.std(0,ddof=1) if len(vals)>1 else np.nan,
                                      MAE_skill=1-mae.mean(0)/np.abs(ref).mean(0),MSE_skill=1-mse.mean(0)/(ref**2).mean(0),
                                      h=np.arange(1,13)))
                                for co in skill.COHORTS:rows.append(row.assign(cohort=co))
                        b=io.BytesIO();np.savez(b,**d);z.writestr(f'{f}/{part}/{st}.npz',b.getvalue())
            z.writestr('Experiment.json',json.dumps(cfg))
        full=pd.concat(rows,ignore_index=True)
        def data_for(key):
            if key.endswith('Site_scores.csv'):return full
            assert key.endswith('Station_rolling.csv')
            return full.groupby(['cohort','model','h','subset','station'],as_index=False)[profiles.METRICS].mean()
        profile=profiles.rebuild(data_for)[0]
        annual,draws=skill.regenerate(file)
        skill.compare(annual,skill.from_annual_tables(data_for))
        results=skill.paired(annual,draws)
        with ZipFile(file) as z:
            v=rankings.validation_only(z,cfg)
            _,ranks,silver=rankings.test_scores(z,cfg)
        assert len(profile)==108 and len(results)==36 and len(v)==20 and len(ranks)==64 and len(silver)==8
        print('PASS synthetic lead reconstruction, paired intervals, rankings and Silver screening logic.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=['core','associations','shap','smoke'])
    args=parser.parse_args()
    if not __debug__:raise SystemExit('Enable assertions.')
    if args.step=='smoke':synthetic()
    elif not (ROOT/'PRIVATE_RUN').is_file():raise SystemExit('Stage a scratch tree before processing study inputs.')
    elif args.step=='core':verify_core()
    elif args.step=='associations':write('Persistence_check',skill.station_contrasts(load))
    elif args.step=='shap':shap_archive()
