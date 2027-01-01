"""Sequential launcher for the 192 paired window fits in a fresh authorized study workspace."""
from spec5 import *
import subprocess
def main():
    for f,s,w in groups:
        r=root(f,s,w)
        verify_plan(r)
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED=str(s), PYTHONIOENCODING='utf-8',
                 PYTHONPATH='', CAUSAL_DEVICE='cpu', TF_CPP_MIN_LOG_LEVEL='2',
                 OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='-1')
        for phase in ('fit','test'):
            if phase=='test':
                locked(f,s,w)
            for st in A:
                if not b.rc(r,phase,M,st).exists():
                    subprocess.run([sys.executable,'-X','utf8','-B','-u',str(V/'job.py'),str(r),st,phase],
                                   env=env,cwd=r,check=True)
                check(f,s,w,st,phase)
if __name__=='__main__':
    main()
