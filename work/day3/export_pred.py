"""Lossless compressed export of observed values and predictions, with an independent read-back audit."""
from evaluate import *
import io,zipfile
def pack():
 if (O/'Predictions.zip').exists():raise FileExistsError('A local Predictions.zip already exists. Preserve it or use an empty output directory.')
 target=D/'Predictions.zip'
 with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as zp:
  zp.write(D/'recheck.py','recheck.py')
  zp.write(D/'experiment.json','Experiment.json')
  for f in FOLDS:
   zp.write(SC/f'{f}_macro_per_seed.csv',f'{f}_macro_per_seed.csv')
   for part in ['validation','test']:
    for i,st in enumerate(SITES):
     u=origins(f,part,i);payload=dict(starts=u,issue_time=G[u],common=COMMON[u],actual=C[u[:,None]+H,i],last_chloride=C[u-1,i])
     for m in MODELS+B:
      for s in (SEEDS if m in MODELS else [0]):
       payload[m+'_'+str(s)]=read_pred(f,part,i,u,m,s)
     buf=io.BytesIO();np.savez_compressed(buf,**payload)
     zp.writestr(f'{f}/{part}/{st}.npz',buf.getvalue())
    print('exported',f,part,flush=True)
 import subprocess
 report=subprocess.check_output([sys.executable,'-B','-X','utf8',str(D/'recheck.py'),str(target)])
 put(O/'Forecast_check.txt',report.decode('utf8'))
 print(report.decode('utf8'))
 target.replace(O/target.name)
if __name__=='__main__':pack()
