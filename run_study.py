"""Sequential re-run driver. Execute from a clean extraction, with authorized study inputs."""
import argparse,os,sys,copy,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'work'/'day3'))
from design import (D,W,O,CODE,FEAT,FH,FOLDS,MODELS,SEEDS,SITES,run,jobs,key,
                    sha,rd,save_once,guard,verify_receipt,rc)
CONFIG=ROOT/'config'
REF=ROOT/'reference'
def required(modelset):
    files=[CODE/name for name in ['causal_data.py','benchmark.py','model_adapters.py']]
    if 'CNN_GRU' in modelset:files.append(REF/'references/Original_CNN_GRU_Graph.py')
    for name,expected in rd(CONFIG/'external_modules.json').items():
        needed=('idiff/' in name and 'iDiffTransformer' in modelset) or (
            ('wqdl/' in name or 'src/' in name) and 'WaterQualityDL' in modelset) or (
            name=='vendor/__init__.py' and any(m in modelset for m in ['iDiffTransformer','WaterQualityDL']))
        if needed:
            loc=REF/name
            if not loc.is_file() or sha(loc)!=expected:
                raise RuntimeError('Supply the separately obtained, matching module at reference/'+name)
            files.append(loc)
    return {str(x):sha(x) for x in files}
def initialize(mode,device):
    import numpy as np,pandas as pd
    sys.path.insert(0,str(CODE))
    from benchmark import timeline
    if not FEAT.is_file() or sha(FEAT)!=FH:
        raise RuntimeError('Supply the authorized matrix or use a fresh run directory if it changed.')
    from verify_input import verify
    verify(FEAT)
    x=pd.read_csv(FEAT,index_col=0,parse_dates=[0],float_precision='round_trip')
    assert len(x)==52790 and list(x)==[s+'_'+v for s in SITES for v in ('Cl','Ta','Q')]
    assert (np.diff(x.index.values)==np.timedelta64(1,'h')).all()
    meta=rd(CONFIG/'study.json')
    chosen={'cnn':['CNN_GRU'],'xgb':['XGBoost'],'full':MODELS}[mode]
    assert meta['seeds']==SEEDS and meta['stations']==SITES
    meta.update(source_sha256=FH,models=chosen,hashes={},release_mode=mode)
    template=rd(CONFIG/'model.json')
    template.update(models=chosen,reference=str(REF),features=str(FEAT),feature_hash=FH,
                    code_hashes=required(chosen),device=device)
    for f in FOLDS:
        spec=meta['design'][f]
        base=copy.deepcopy(template)
        base.update(rows=spec['rows'],prefix_rows=spec['train_hours']+spec['validation_hours'],
                    validation_start=spec['validation_start'],test_start=spec['test_start'])
        prefix=timeline(base,SITES[0])
        spec['prefix_hash']=prefix.training_hash
        full=timeline(base,SITES[0],True,expected=prefix.training_hash)
        assert np.array_equal(prefix.cnn,full.cnn[:base['prefix_rows']])
        for part in ['train','validation','test']:
            spec[part+'_common']=len(full.common_starts(part))
            if spec[part+'_common']<=0: raise ValueError('Empty common cohort '+f+'/'+part)
        for seed in SEEDS:
            plan=copy.deepcopy(base)
            plan['seed']=plan['hyperparameters']['seed']=seed
            path=run(f,seed)/'plan.json'
            save_once(path,plan)
            meta['hashes'][f'{f}/{seed}']=sha(path)
    save_once(D/'experiment.json',meta)
    print('Initialized',len(meta['hashes']),'cells.',chosen)
def call(py,script,*args,env=None):
    subprocess.run([str(py),'-B','-X','utf8',str(script),*(str(q) for q in args)],
                   cwd=ROOT,env=env,check=True)
def fit(f,s,tf,variant=None):
    cfg=rd(D/'experiment.json')
    if variant:
        sys.path.insert(0,str(W/'day4'))
        from spec import foldpath,VAR
        assert variant in VAR and f!='fixed' and 'CNN_GRU' in cfg['models']
        folder=foldpath(f,s,variant)
        digest=rd(W/'day4/protocol.json')['hashes'][f'{f}/{s}/{variant}']
        script=W/'day4/masked.py'
    else:
        folder=run(f,s)
        digest=cfg['hashes'][f'{f}/{s}']
        script=CODE/'benchmark.py'
    assert sha(folder/'plan.json')==digest
    plan=rd(folder/'plan.json')
    guard(plan)
    train=[(m,st) for m in plan['models'] for st in SITES]
    if 'WaterQualityDL' in plan['models']:train.insert(0,('Pretrain',SITES[0]))
    for phase in ['fit','test']:
        if phase=='test':
            records={key(m,st):sha(rc(folder,'fit',m,st)) for m,st in train}
            save_once(folder/'checkpoints_locked.json',dict(receipts=records,plan_hash=digest,smoke=False))
        for m,st in train:
            if phase=='test' and m=='Pretrain':continue
            if not rc(folder,phase,m,st).exists():
                if phase=='fit' and (folder/'checkpoints_locked.json').exists():
                    raise RuntimeError('Missing training receipt after freeze. Use a clean extraction.')
                cuda=m!='CNN_GRU' and plan['device']=='cuda'
                env=os.environ.copy()
                env.update(PYTHONHASHSEED=str(s),PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf8',
                           PYTHONPATH='',CAUSAL_DEVICE='cuda' if cuda else 'cpu',
                           CUBLAS_WORKSPACE_CONFIG=':4096:8',TF_CPP_MIN_LOG_LEVEL='2',
                           OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                if cuda:env.pop('CUDA_VISIBLE_DEVICES',None)
                else:env['CUDA_VISIBLE_DEVICES']='-1'
                call(tf if m=='CNN_GRU' else sys.executable,script,folder,m,st,phase,env=env)
            receipt=verify_receipt(folder,phase,m,st,s)
            assert receipt['prefix_hash']==cfg['design'][f]['prefix_hash']
    print('Complete',f,s,variant or cfg['release_mode'])
def evaluate():
    if not FEAT.is_file() or sha(FEAT)!=FH:
        raise RuntimeError('Missing or changed features.csv')
    cfg=rd(D/'experiment.json')
    if cfg['models']!=MODELS:raise RuntimeError('Full cross-model evaluation requires --mode full.')
    for f,s in jobs():
        for m in MODELS:
            for st in SITES:verify_receipt(run(f,s),'test',m,st,s)
    py=sys.executable
    call(py,D/'evaluate.py')
    for f in FOLDS:
        call(py,D/'evaluate.py','fold',f)
        call(py,D/'blocks.py',f)
    call(py,D/'blocks.py','annual')
    call(py,D/'annual_detail.py','--recomputed')
    call(py,W/'seed_dynamics/dynamics.py','--all')
    call(py,D/'details.py')
    call(py,W/'claims/recheck.py')
def main():
    if not (ROOT/'PRIVATE_RUN').exists() and not any(k in __import__('sys').argv for k in ('-h','--help')):
        raise SystemExit('Use study.py stage first. Never run on real data in the release tree.')
    if not __debug__:raise RuntimeError('Run with assertions enabled.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['init','baselines','fit','score-cell','evaluate','explain','ablation-plans','ablate','ablation-score'])
    p.add_argument('--mode',choices=['cnn','xgb','full'],default='cnn')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--tf',default=sys.executable,help='Path to the TensorFlow Python interpreter')
    p.add_argument('--fold',choices=FOLDS)
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--variant',choices=rd(CONFIG/'ablation.json')['variants'])
    p.add_argument('--all',action='store_true',help='Run all fold/seed combinations, including all six variants if ablating')
    a=p.parse_args()
    if a.action=='init':return initialize(a.mode,a.device)
    if a.action=='score-cell':
        if not a.fold or not a.seed:p.error('Specify a fold and a seed')
        import evaluate as scoring
        scoring.MODELS=rd(D/'experiment.json')['models']
        table=scoring.evaluate(a.fold,a.seed)
        print(scoring.macros(table).query("part=='test' and cohort=='common' and h==12")[['model','MAE','NSE']].to_string(index=False))
        return
    if a.action=='baselines':
        if not (D/'experiment.json').is_file():p.error('Run init before baselines')
        if not FEAT.is_file() or sha(FEAT)!=FH:raise RuntimeError('Missing or changed features.csv')
        call(sys.executable,W/'seed_baselines/baselines.py')
        if (D/'experiment.json').is_file():call(sys.executable,D/'evaluate.py')
        return
    if a.action in ['fit','ablate']:
        ab=a.action=='ablate'
        if a.all and (a.fold or a.seed or a.variant):p.error('--all cannot be combined with a cell selector')
        if not a.all and (not a.fold or not a.seed or (ab and not a.variant)):
            p.error('Specify --fold and --seed, plus --variant for ablate, or --all')
        if not ab and a.variant:p.error('Use ablate with --variant')
        if ab and a.fold=='fixed':p.error('Ablations use only rolling folds')
        variants=rd(CONFIG/'ablation.json')['variants'] if ab else [None]
        for f,s in (jobs() if a.all else [(a.fold,a.seed)]):
            if ab and f=='fixed':continue
            for v in (variants if a.all else [a.variant]):fit(f,s,a.tf,v)
        return
    if a.action=='evaluate':return evaluate()
    if a.action=='explain':
        call(a.tf,W/'day4/explain.py')
        call(sys.executable,W/'day4/shap_summary.py')
    if a.action=='ablation-plans':call(sys.executable,W/'day4/spec.py')
    if a.action=='ablation-score':
        if not (O/'Performance.csv').exists():raise RuntimeError('Complete full-model evaluation first.')
        for q in ['checks','abscore','raw','followcheck','threshold_table']:call(sys.executable,W/'day4'/f'{q}.py')
if __name__=='__main__':main()
