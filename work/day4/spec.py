from pathlib import Path
import sys
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent/'day3'))
from design import *
sys.path.insert(0,str(CODE))
OUT=W.parent/'outputs/Day4_Interpretation'
OUT.mkdir(parents=True,exist_ok=True)
E=rd(D/'experiment.json') if (D/'experiment.json').exists() else rd(W.parent/'config/study.json')
NET='CNN_GRU'
YEARS=FOLDS[1:]
VAR=['no_Ta','no_Q','no_peer_Cl','no_local_history','Cl_only','local_Cl_only']
def foldpath(f,s,v):return A/'runs'/f/str(s)/v
def combos():return [(f,s,v) for s in SEEDS for f in YEARS for v in VAR]
def mask(x,j,v):
 import numpy as np
 assert x.shape[1:]==(48,24) and j%3==0 and v in VAR
 if v=='no_Ta':x[:,:,1::3]=0
 if v=='no_Q':x[:,:,2::3]=0
 if v=='no_peer_Cl':x[:,:,[i for i in range(0,24,3) if i!=j]]=0
 if v=='no_local_history':x[:,:-1,j]=0
 if v=='Cl_only':x[:,:,1::3]=0;x[:,:,2::3]=0
 if v=='local_Cl_only':x[:,:,[i for i in range(24) if i!=j]]=0
 return x
def make():
 import numpy as np
 guard(rd(OLD/'plan.json'))
 for f,s in jobs():
  for st in SITES: verify_receipt(run(f,s),'test',NET,st,s)
 for j in range(0,24,3):
  for v,n in zip(VAR,[16,16,17,None,8,1]):
   x=mask(np.ones((2,48,24)),j,v)
   assert np.all(x[:,-1,j]==1)
   assert (x.sum()==2*(24*48-47) if n is None else (x.sum(2)==n).all())
   assert np.all(x==mask(x.copy(),j,v))
 src=get(CODE/'benchmark.py')
 old='sequence=d.cnn[s[:,None]+np.arange(-48,0)],last_scaled='
 assert src.count(old)==1
 new=src.replace('import model_adapters as arch','import model_adapters as arch\nfrom spec import mask')
 new=new.replace(old,'sequence=mask(d.cnn[s[:,None]+np.arange(-48,0)],self.j,self.plan["ablation"]),last_scaled=')
 new=new.replace('self.metadata["parameters"] = model.count_params()','self.metadata["parameters"] = model.count_params()\n        self.metadata["ablation"] = self.plan["ablation"]')
 new=new.replace('import pandas as pd','import pandas as pd\nfrom spec import CODE')
 if (A/'masked.py').exists():assert get(A/'masked.py')==new
 else:put(A/'masked.py',new)
 hashes={}
 for f,s,v in combos():
  base=run(f,s)/'plan.json'
  assert sha(base)==E['hashes'][f'{f}/{s}']
  p=rd(base)
  assert p['seed']==s and p['equal_loss'] and not p['smoke'] and p['channels']=='full' and p['feature_hash']==FH
  p.update(ablation=v,models=[NET],parent_plan_hash=sha(base))
  for name in ['masked.py','spec.py']:
   p['code_hashes'][str(A/name)]=sha(A/name)
  dest=foldpath(f,s,v)/'plan.json';save_once(dest,p)
  hashes[f'{f}/{s}/{v}']=sha(dest)
 doc=dict(source=FH,parent=sha(D/'experiment.json'),model=NET,variants=VAR,years=YEARS,seeds=SEEDS,sites=SITES,hashes=hashes,
 estimand='Ablated MAE minus reference MAE. Positive means removing input increased error. Full model previously fit and audited. No retuning. Station-specific and common origins, equal station/seed/year, first compute metrics within each site-year-seed. 1-12 h average and h=1,5,12 contrasts, all leads retained.',
 rules='Channels set to scaled zero before forward pass during fitting, validation and testing. All variants preserve the latest local Cl anchor, 24 slots, optimizer, loss, schedule, initial seeds. no_local_history masks the first 47 local Cl entries only. All eight checkpoints per ablation/fold/seed locked before testing. No target-period weather.',
 uncertainty='7/14-day paired calendar blocks, 2000 resamples, shared across stations models seeds and horizons. No multiplicity adjustment. Conditional on fitted models and years.',
 shap='All 5 splits, 9 seeds, 8 validation-supported CNN-GRU station models per cell. Exact four-group Shapley on training backgrounds, groups local chloride (incl. anchor), peer chloride, station air temperatures, flows. Explain concentration and predicted change separately. Compare within-history variation holding endpoints fixed. No engineered rates or trend input.')
 save_once(A/'protocol.json',doc);save_once(OUT/'Protocol.json',doc)
 print(len(hashes),'frozen cells',flush=True)
if __name__=='__main__':make()
