"""Nested sample restrictions with fitted models and target hours held fixed."""
import sys,os,time,json,datetime
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',CUDA_VISIBLE_DEVICES='-1',TF_CPP_MIN_LOG_LEVEL='2')
V=Path(__file__).resolve().parent
W=V.parents[1]
O=W.parent/'outputs'/'Day5_Supplementary'/'Selection'
O.mkdir(exist_ok=True,parents=True)
sys.path[:0]=[str(W/'day3'),str(W/'causal_model')]
import design as b
import evaluate as ev
import benchmark
import numpy as np
import pandas as pd
M='CNN_GRU'
S=[42,43,45]
F=b.FOLDS[1:]
assert b.sha(b.FEAT)==b.FH
def initialize():
    setting=dict(question='Does requiring all 12 local future observations, all eight stations, or complete histories change who is evaluated?',
        method='At h=12, allow an observed local issue anchor and a valid observed 12 h target with gaps in intervening labels. Keep the same 48 h histories and 12 h output model. Reuse original predictions for existing samples. Predict only missing-support extensions with locked models, checking original examples on every load. No target imputation or fit. Require valid times within the original 12 h test boundaries.',
        subsets=['valid anchor and h12 label','all 12 local labels','eligible across all 8 stations','also all 24 channels complete for 48 h'],
        inference='Track all candidate hours, observed >640 mg/L and target season. Compare equal-weight single-seed MAEs averaged within station-year then across 8 stations and 4 years. Bootstrap differences on synchronized 7/14-day test calendars, 2000 draws. These are selection contrasts, not causal effects. Excluded missing outcomes cannot be recovered.',
        seeds=S,folds=F,model=M,feature_hash=b.FH)
    b.save_once(O/'Protocol.json',setting)
def replay():
    import tensorflow as tf,model_adapters
    tf.config.set_visible_devices([],'GPU')
    tf.config.threading.set_inter_op_parallelism_threads(1);tf.config.threading.set_intra_op_parallelism_threads(1)
    cfg=b.rd(b.run(F[0],42)/'plan.json')
    b.guard(cfg)
    model=model_adapters.cnn(Path(cfg['reference']),24,seed=42,equal_loss=True)
    assert model.count_params()==113478
    @tf.function(input_signature=[tf.TensorSpec([None,48,24],tf.float32),tf.TensorSpec([None,1],tf.float32)])
    def predict(x,last):
        return model(dict(sequence=x,last_scaled=last,future_weather=tf.zeros([tf.shape(x)[0],12,24],tf.float32)),training=False)
    total=0
    for f in F:
        p=b.rd(b.run(f,42)/'plan.json')
        d=benchmark.timeline(p,'MGCC',True,ev.EXP['design'][f]['prefix_hash'])
        a,z=ev.window(f,'test')
        k=np.arange(a,z-11)
        for s in S:
            r=b.run(f,s)
            assert b.sha(r/'plan.json')==ev.EXP['hashes'][f'{f}/{s}']
            for i,st in enumerate(b.SITES):
                rec=b.verify_receipt(r,'test',M,st,s)
                assert rec['prefix_hash']==d.training_hash
                model.load_weights(str(r/'models'/st/M/'cnn.weights.h5'))
                j=d.targets[st]
                assert j==3*i
                with np.load(r/rec['predictions'],allow_pickle=False) as src:
                    u=src['starts']
                    assert np.array_equal(u,ev.origins(f,'test',i))
                    sample=np.linspace(0,len(u)-1,num=48,dtype=int)
                    orig=src['prediction'][sample]
                extra=k[(~ev.VALID[k,i])&(ev.C[k-1,i]>0)&(ev.C[k+11,i]>0)]
                ids=np.r_[u[sample],extra]
                assert (ids+11<z).all() and np.isfinite(d.raw[ids-1,j]).all() and np.isfinite(d.raw[ids+11,j]).all()
                X=d.cnn[ids[:,None]+np.arange(-48,0)]
                last=X[:,-1,j,None]
                assert np.array_equal(last,d.cnn[ids-1,j,None])
                vals=d.transforms.decode(predict(X,last).numpy(),j,last_scaled=last)
                assert np.isfinite(vals).all()
                np.testing.assert_allclose(vals[:48],orig,atol=.0005,rtol=2e-5)
                path=V/f'{f}_{s}_{i}.npz'
                np.savez_compressed(path,extra=extra,pred12=vals[48:,11],observed=ev.C[extra+11,i],delta=np.max(abs(vals[:48]-orig)),weights=next(iter(rec['weights'].values())))
                total+=len(extra)
            print(datetime.datetime.now().isoformat(),f,s,total,flush=True)
    assert total%len(S)==0
    b.put(V/'Ready.json',dict(total=total,files={x.name:b.sha(x) for x in V.glob('y*.npz')},source=b.sha(V/'selection.py')))
if __name__=='__main__':
    initialize()
    replay()
