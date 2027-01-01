"""Data-free implementation checks. No observational archive or network access."""
import argparse,sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
for folder in ('causal_model','day3','day4','seed_baselines'):
    sys.path.insert(0,str(root/'work'/folder))
from causal_data import Timeline
from baselines import fit,ar_design,diffs
from spec import mask,VAR
from explain import shapley,verify
def synthetic():
    # Artificial station labels and all synthetic observations, in memory.
    g=np.random.default_rng(137)
    index=pd.date_range('2000-01-01',periods=800,freq='h')
    targets={f'S{i}':f'S{i}_Cl' for i in range(8)}
    columns=[s+'_'+v for s in targets for v in ('Cl','Ta','Q')]
    x=pd.DataFrame(g.uniform(2,50,(800,24)),index=index,columns=columns)
    x.iloc[57,2]=np.nan
    x.iloc[677,0]=np.nan
    opts=dict(validation_start=index[450],test_start=index[650],label_to_end_h=1)
    a=Timeline(x,targets,**opts)
    assert len(a.t)==650
    b=Timeline(x,targets,**opts,with_test=True,expected_training_hash=a.training_hash)
    assert np.array_equal(a.cnn,b.cnn[:650]) and np.array_equal(a.standard,b.standard[:650])
    u=b.common_starts('test')
    assert np.all((u+11<677)|(u-1>677)) and u[-1]==788
    batch=b.batch('S0','test',[0])
    assert batch['issue_time'][0]==index[650] and batch['target_times'][0,11]==index[662]
    assert not batch['cnn_inputs']['future_weather'].any()
    assert batch['cnn_inputs']['sequence'].shape==(1,48,24)
    for v,channels in zip(VAR,[16,16,17,None,8,1]):
        z=mask(np.ones((3,48,24)),0,v)
        assert np.all(z[:,-1,0]==1)
        assert np.all(z==mask(z.copy(),0,v))
        assert z.sum()==3*(24*48-47 if channels is None else 48*channels)
    y=b.raw[:,0]
    models=fit(y[:450])
    assert models['train_starts'].max()+11<450
    ar=ar_design(y,u,models['ar_training_median'])@models['ar_coefficients']
    ridge=y[u-1,None]+diffs(y,u)@models['ridge_coefficients']
    assert ar.shape==ridge.shape==(len(u),12) and np.isfinite(ar+ridge).all()
    true=g.normal(size=(9,12,4))
    flags=np.array([[bool(q&(1<<j)) for j in range(4)] for q in range(16)])
    values=np.einsum('nhg,kg->nkh',true,flags)
    phi=shapley(values)
    np.testing.assert_allclose(phi,true,atol=1e-12)
    assert verify(values,phi)<1e-11
    print('PASS synthetic clock, sample eligibility, transforms, AR and Ridge, six masks and four-group Shapley values.')
    return batch
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cnn',action='store_true')
    opts=ap.parse_args()
    for line in (root/'MANIFEST.txt').read_text(encoding='utf8').splitlines():
        digest,name=line.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest, name
        if name.endswith('.py'):compile((root/name).read_bytes(),name,'exec')
    print('PASS source manifest and syntax.')
    b=synthetic()
    if opts.cnn:
        import model_adapters
        model=model_adapters.cnn(root/'reference',24,seed=42,equal_loss=True)
        assert model.count_params()==113478
        inp=b['cnn_inputs']
        pred=model(inp,training=False).numpy()
        assert pred.shape==(1,12) and np.isfinite(pred).all()
        loss=model.train_on_batch(inp,b['cnn_y'])
        assert np.isfinite(loss).all()
        print('PASS synthetic CNN-GRU construction, 113478 parameters, forward pass and one training batch.')
