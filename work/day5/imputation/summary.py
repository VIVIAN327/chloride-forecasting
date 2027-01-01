"""Validate and summarize a completed simulation without publishing row-level data."""
from pathlib import Path
import sys
_folder=Path(__file__).resolve().parent
sys.path.insert(0,str(_folder))
if Path(getattr(sys.modules['__main__'],'__file__','')).resolve()==_folder/'run.py':
 sys.modules['run']=sys.modules['__main__']
from run import A,D,O,W,P,E,years,seeds,sites,read,put,digest,emit,N,expected,lockhash
import os,sys,datetime,json,time,shutil,gc
import pandas as pd
import numpy as np
import diagnostics
import measure

def export(frame,name):
 assert not frame.empty
 dst=O/(name+'.csv')
 tmp=dst.with_suffix('.part')
 frame.to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.12g')
 tmp.replace(dst)
 return int(len(frame))
def package():
 inc=['protocol.json','diagnostic_plan.json','run.py','measure.py','summary.py','diagnostics.py','figure.py','verify.py']
 return {n:digest(A/n) for n in inc}
def summarise():
 emit('summary',0,'checking protocol and receipts')
 gate=read(A/'replay_passed.json')
 inference=read(A/'inference_done.json')
 assert inference['verified']==gate['verified']==N
 assert digest(A/'protocol.json')==lockhash
 versions=read(A/'locked_v2.json')
 assert digest(A/'run.py')==versions['runner_hash']==inference['runner']
 assert digest(D/'experiment.json')==versions['experiment_hash']
 assert versions['source_hash']==E['source_sha256']==digest(W/'rebuild/features.csv')
 # Recompute dimensions from each local replay receipt, never from published totals.
 for i,f in enumerate(years):
  lens={read(A/'cells'/f/str(s)/(st+'_replay.json'))['n'] for s in seeds for st in sites}
  assert len(lens)==1
  n=lens.pop()
  assert n>0 and expected[i] in (None,n)
  expected[i]=n
 assert sum(expected)*len(sites)*len(seeds)*12==gate['checked_values']
 assert gate['checked_values']*9==inference['masked_predictions']
 assert gate['max_abs_diff_mg_L']<0.01
 O.mkdir(exist_ok=True,parents=True)
 qa_rows=pd.DataFrame([read(A/'cells'/f/str(s)/(st+'_replay.json')) for f in years for s in seeds for st in sites])
 assert qa_rows.checked_values.sum()==gate['checked_values'] and len(qa_rows)==N
 assert qa_rows.max_abs_diff_mg_L.max()==gate['max_abs_diff_mg_L']
 mask_stats=pd.DataFrame(sum([read(A/(f+'_masks.json')) for f in years],[]))
 assert mask_stats.histories.sum()==sum(expected)*3
 assert (mask_stats.masked_cells==mask_stats.missing_Cl+mask_stats.missing_Ta+mask_stats.missing_Q).all()
 assert not mask_stats.anchor_violations.any()
 assert all(mask_stats.mask_sha256.str.len()==64)
 tables={}
 tables['Replay']=export(qa_rows,'Replay')
 tables['Masks']=export(mask_stats,'Masks')
 point,nobs,boot=measure.arrays()
 inp=[]
 for i,f in enumerate(years):
  emit('summary',i*24,'independent mask and input reconstruction '+f)
  check,idx=diagnostics.diagnose(f)
  assert len(idx)==expected[i]
  inp.append(check)
  emit('summary',i*24,'paired block analysis '+f)
  measure.measure(f,idx,point,nobs,boot)
  gc.collect()
 inputs=pd.concat(inp,ignore_index=True)
 recon=diagnostics.pool(inputs)
 assert (recon.groupby('method').hidden_cells.sum()==int(mask_stats.masked_cells.sum())).all()
 tables['Input_reconstruction']=export(recon,'Input_reconstruction')
 emit('summary',N,'forecast scores and uncertainty')
 scores,paired,annual,detail=measure.results(point,nobs,boot)
 for name,frame in zip(['Scores','Paired','Annual','Seed_mask'],[scores,paired,annual,detail]):
  assert np.isfinite(frame.select_dtypes(include='number')).all().all()
  tables[name]=export(frame,name)
 assert tables['Scores']==9*3*12*4 and tables['Paired']==9*3*12*6
 assert tables['Annual']==4*tables['Scores']
 assert ((scores['MAE']+1e-10)>=scores.bias.abs()).all()
 assert np.allclose(scores.loc[scores.method=='complete','mean_abs_displacement'],0)
 net=paired.loc[(paired.station=='network')&(paired.lead_h==12)]
 tables['Primary_12h']=export(net,'Primary_12h')
 assert len(net)==18
 code=package()
 meta={'status':'validated','model':'CNN-GRU','years':years,'seeds':seeds,'mask_replicates':3,'common_origins_by_year':expected,'retained_origins':sum(expected),'station_origins':8*sum(expected),'training_only_mask_pool':True,'all_final_chloride_values_protected':True,'shared_masks_across_sites_and_seeds':True,'matching_targets_verified':True,'all_mask_hashes_regenerated':True,'forward_fill_audited':True,'seasonal_fallback_cells':int(mask_stats.seasonal_fallback_cells.sum()),'replay_comparisons':gate['checked_values'],'max_abs_replay_diff_mg_L':gate['max_abs_diff_mg_L'],'masked_predictions':inference['masked_predictions'],'years_equal_weight':True,'bootstrap_replicates':2000,'days_per_block':[7,14],'tables':tables,'versions':versions,'scripts':code}
 from figure import draw
 draw(O)
 import matplotlib
 meta['versions']['matplotlib']=matplotlib.__version__
 put(O/'QA.json',meta)
 shutil.copyfile(A/'protocol.json',O/'Protocol.json')
 shutil.copyfile(A/'diagnostic_plan.json',O/'Diagnostic_plan.json')
 shutil.copyfile(A/'verify.py',O/'verify.py')
 files=[n+'.csv' for n in tables]+['QA.json','Protocol.json','Diagnostic_plan.json','verify.py','Imputation.pdf','Imputation.png']
 put(O/'Manifest.json',{n:digest(O/n) for n in files})
 import verify
 verify.check(O)
 emit('complete',N,'validated locally',eta=0,masked_predictions=inference['masked_predictions'],output='outputs/Day5_Supplementary/Imputation')
if __name__=='__main__':summarise()
