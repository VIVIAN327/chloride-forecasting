from spec import *
from evaluate import origins,H,C,COMMON,G,read_pred
import numpy as np,time,zipfile,io,subprocess
def pack():
 target=A/'Ablation_predictions.zip'
 with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
  z.write(A/'verify_export.py','verify_export.py')
  z.write(OUT/'Protocol.json','Protocol.json')
  for f in YEARS:
   assert all((A/'checked'/f'{f}_{s}_{v}.json').exists() for v in VAR for s in SEEDS)
   for part in ['validation','test']:
    for i,st in enumerate(SITES):
     u=origins(f,part,i)
     a=dict(actual=C[u[:,None]+H,i],common=COMMON[u],issue_time=G[u],last_chloride=C[u-1,i],starts=u)
     for s in SEEDS:
      a['full_'+str(s)]=read_pred(f,part,i,u,NET,s)
      for v in VAR:
       r=foldpath(f,s,v);phase='fit' if part=='validation' else 'test'
       info=rd(rc(r,phase,NET,st))
       assert sha(r/info['predictions'])==info['prediction_hash']
       with np.load(r/info['predictions']) as da:
        assert np.array_equal(da['starts'],u)
        np.testing.assert_allclose(a['actual'],da['actual'],atol=1.e-9,rtol=1.e-12)
        a[v+'_'+str(s)]=da['prediction']
     buf=io.BytesIO();np.savez_compressed(buf,**a)
     z.writestr(f'{f}/{part}/{st}.npz',buf.getvalue())
    print('packed',f,part,flush=True)
  assert (OUT/'Ablation_scores.csv').is_file()
  z.write(OUT/'Ablation_scores.csv','Ablation_scores.csv')
 txt=subprocess.check_output([sys.executable,'-X','utf8','-B',str(A/'verify_export.py'),str(target)],cwd=A).decode('utf8')
 print(txt,flush=True);put(A/'export_check.txt',txt)
 target.replace(OUT/target.name)
if __name__=='__main__':pack()
