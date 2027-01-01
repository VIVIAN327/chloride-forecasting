"""Causal trailing means on 8 chloride channels only, within each 48 h sequence."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def build(d,width):
    assert width in (1,3,5)
    indices=[i for i,c in enumerate(d.columns) if c.endswith('_Cl')]
    assert indices==list(range(0,24,3))
    x=sliding_window_view(d.cnn,48,axis=0).transpose(0,2,1)
    if width==1:
        return x
    t=d.transforms
    logs=t.logged[::3]
    med=t.ml_median[::3].copy()
    med[logs]=np.expm1(med[logs])
    raw=d.raw[:,::3]
    a=np.where(np.isfinite(raw),raw,med)
    out=x.copy(order='C')
    for n in range(1,width+1):
        z=sliding_window_view(a,n,axis=0).mean(axis=-1)
        z[:,logs]=np.log1p(z[:,logs])
        val=(z*t.scale[::3]+t.offset[::3]).astype('float32')
        if n<width:
            out[:,n-1,::3]=val[:len(out)]
        else:
            out[:,n-1:,::3]=sliding_window_view(val,49-n,axis=0).transpose(0,2,1)
    assert out.shape==x.shape and np.isfinite(out).all()
    return out
