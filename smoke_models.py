"""Exercise the actual fit, validation, lock, reload, prediction and score paths on one fictional target."""
import argparse, json, sys, subprocess, hashlib
import numpy as np
from pathlib import Path
from demo import artificial, SITES, TRAIN, TEST, STOP, scores
ROOT=Path(__file__).resolve().parent

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--tree',action='store_true')
    parser.add_argument('--tf',type=Path)
    parser.add_argument('--external-root',type=Path)
    args=parser.parse_args()
    d=args.destination.resolve()
    d.mkdir(parents=True,exist_ok=False)
    df=artificial()
    matrix=d/'generated.csv'
    df.to_csv(matrix,float_format='%.10f')
    if args.external_root:
        for rel,h in json.loads((ROOT/'config/external_modules.json').read_text(encoding='utf8')).items():
            assert digest(args.external_root/rel)==h,rel
    jobs=[]
    if args.tree: jobs.append(('XGBoost',sys.executable))
    if args.tf: jobs.append(('CNN_GRU',args.tf))
    if args.external_root: jobs.extend((m,sys.executable) for m in ['Pretrain','iDiffTransformer','WaterQualityDL'])
    target=SITES[0]
    design=json.loads((ROOT/'config/model.json').read_text(encoding='utf8'))
    for name,exe in jobs:
        plan=design.copy()
        plan.update(reference=str(args.external_root if name in ('Pretrain','iDiffTransformer','WaterQualityDL')
                                  else ROOT/'reference'),station_names=SITES,stations=SITES,device='cpu',
                    features=str(matrix),feature_hash=digest(matrix),smoke=True,rows=STOP,prefix_rows=TEST,
                    validation_start=str(df.index[TRAIN]),test_start=str(df.index[TEST]))
        # Keep the same local folder for the pretrained encoder and supervised transfer.
        loc=d/('transfer' if name in ('Pretrain','WaterQualityDL') else name)
        loc.mkdir(exist_ok=True)
        planfile=loc/'plan.json'
        planfile.write_text(json.dumps(plan),encoding='utf8')
        for phase in ('fit','test'):
            if name=='Pretrain' and phase=='test':continue
            key=target+'__'+name
            if phase=='test':
                record={r.stem:digest(r) for r in (loc/'receipts/fit').glob('*.json')}
                (loc/'checkpoints_locked.json').write_text(json.dumps(dict(receipts=record,plan_hash=digest(planfile),smoke=True)),encoding='utf8')
            log=loc/(name+'-'+phase+'.log')
            with log.open('wb') as stream:
                proc=subprocess.run([str(exe),'-B','-X','utf8',str(ROOT/'work/causal_model/benchmark.py'),str(loc),name,target,phase],
                                    stdout=stream,stderr=subprocess.STDOUT)
            if proc.returncode:
                raise RuntimeError(str(log)+'\n'+log.read_text(encoding='utf8',errors='replace')[-1400:])
            receipt=json.loads((loc/'receipts'/phase/(key+'.json')).read_text(encoding='utf8'))
            assert receipt['smoke'] and receipt['weights']
            for path,h in receipt['weights'].items(): assert digest(loc/path)==h
            if name=='Pretrain':
                print('PASS synthetic masked pretraining and checkpoint.')
                continue
            with np.load(loc/receipt['predictions'],allow_pickle=False) as pack:
                obs=pack['actual'];pred=pack['prediction'];orig=pack['starts']
                assert len(orig)>0 and obs.shape==(len(orig),12)
                assert np.array_equal(pack['issue_time'],df.index[orig].to_numpy())
                assert np.array_equal(pack['target_times'],pack['issue_time'][:,None]+np.arange(1,13)*np.timedelta64(1,'h'))
                np.testing.assert_allclose(obs,df[target+'_Cl'].to_numpy()[orig[:,None]+np.arange(12)],atol=1e-8)
                metrics=scores(name,target,obs,pred)
                np.testing.assert_allclose(receipt['mae'],np.mean([row[4] for row in metrics]),rtol=1e-9)
                (loc/(phase+'_metrics.json')).write_text(json.dumps(metrics),encoding='utf8')
                print('PASS',name,phase,len(orig),'origins and 12 lead scores.')
if __name__=='__main__':main()
