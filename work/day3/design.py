from pathlib import Path
import os,sys,copy,hashlib,csv,json,datetime as dt
D=Path(__file__).resolve().parent
W=D.parent
O=W.parent/'outputs'/'Day3_Seeds_Rolling'
if (W.parent/'PRIVATE_RUN').is_file():O.mkdir(exist_ok=True,parents=True)
SEEDS=[42,43,45,46,47,48,49,50,51]
FOLDS=['fixed','y2017','y2018','y2019','y2020']
SITES=['MGCC','Old Derry','Levi','Fletchers','Belfountain','Silver','Cataract','Hwy10']
MODELS=['CNN_GRU','iDiffTransformer','XGBoost','WaterQualityDL']
FEAT=W/'rebuild/features.csv'
OLD=W/'rebuild/fit24'
CODE=W/'causal_model'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as fp:
  for b in iter(lambda:fp.read(2**20),b''):h.update(b)
 return h.hexdigest()
FH=json.loads((D/'experiment.json').read_text(encoding='utf8'))['source_sha256'] if (D/'experiment.json').is_file() else (sha(FEAT) if FEAT.exists() else None)
def get(p):
 import time
 for i in range(12):
  try:return Path(p).read_text(encoding='utf-8-sig')
  except PermissionError:
   if i==11:raise
   time.sleep(.2)
def rd(p):return json.loads(get(p))
def put(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+str(os.getpid())+'.temp')
 tmp.write_text(x if isinstance(x,str) else json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
 import time
 for i in range(12):
  try:tmp.replace(p);return
  except PermissionError:
   if i==11:raise
   time.sleep(.2)
def save_once(p,x):
 if p.exists():
  if rd(p)!=x:raise RuntimeError('Frozen object differs: '+str(p))
 else:put(p,x)
def run(f,s):return OLD if (f,s)==('fixed',42) else D/'runs'/f/str(s)
def jobs():return [(f,s) for f in FOLDS for s in SEEDS]
def key(m,st):return st+'__'+m
def rc(r,phase,m,st):return r/'receipts'/phase/(key(m,st)+'.json')
def joblist(p=False):
 return ([('Pretrain','MGCC')] if p else [])+[(m,st) for m in MODELS for st in SITES]
def verify_receipt(r,phase,m,st,seed):
 rec=rd(rc(r,phase,m,st))
 if (rec['station'],rec['name'],rec['phase'],rec['seed'],rec['smoke'])!=(st,m,phase,seed,False):raise RuntimeError('Mismatching receipt')
 for path,h in rec['weights'].items():
  if sha(r/path)!=h:raise RuntimeError('Checkpoint changed: '+path)
 if m!='Pretrain':
  if sha(r/rec['predictions'])!=rec['prediction_hash']:raise RuntimeError('Prediction changed')
 if phase=='test':
  fit=rd(rc(r,'fit',m,st))
  if fit['prefix_hash']!=rec['prefix_hash'] or fit['weights']!=rec['weights']:raise RuntimeError('Fit vs test mismatch')
 return rec
def guard(plan,check=True):
 if check and sha(plan['features'])!=FH:raise RuntimeError('Feature matrix changed')
 for k,v in plan['code_hashes'].items():
  if sha(k)!=v:raise RuntimeError('Implementation changed: '+k)
def lock(r,seed):
 plan=rd(r/'plan.json');guard(plan)
 recs={}
 for m,st in joblist(True):
  verify_receipt(r,'fit',m,st,seed);k=key(m,st);recs[k]=sha(rc(r,'fit',m,st))
 save_once(r/'checkpoints_locked.json',dict(receipts=recs,plan_hash=sha(r/'plan.json'),smoke=False))
# See run_study.py for the portable initializer.
