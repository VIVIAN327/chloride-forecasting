"""Local aggregate checker. Python 3.10+ standard library only."""
import csv,json,hashlib,statistics,math
from pathlib import Path
from collections import defaultdict
def read(p):
 return json.loads(p.read_text(encoding='utf-8-sig'))
def table(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def close(a,b):
 if not math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-7):
  raise ValueError('Aggregate mismatch %s %s'%(a,b))
def check(path):
 files=read(path/'Manifest.json')
 for name,sha in files.items():
  assert Path(name).name==name and hashlib.sha256((path/name).read_bytes()).hexdigest()==sha,name
 meta=read(path/'QA.json')
 assert meta['status']=='validated' and meta['seeds']==[42,43,45]
 total=sum(meta['common_origins_by_year'])
 assert len(meta['common_origins_by_year'])==4 and total>0
 assert meta['retained_origins']==total and meta['station_origins']==8*total
 assert meta['replay_comparisons']==8*total*len(meta['seeds'])*12
 assert meta['masked_predictions']==9*meta['replay_comparisons']
 sections={name:table(path/(name+'.csv')) for name in meta['tables']}
 assert {k:len(v) for k,v in sections.items()}==meta['tables']
 replay=sections['Replay']
 assert len({(r['fold'],r['station'],int(r['seed'])) for r in replay})==len(replay)==96
 assert sorted({int(r['seed']) for r in replay})==meta['seeds']
 assert sum(int(r['checked_values']) for r in replay)==meta['replay_comparisons']
 close(max(float(r['max_abs_diff_mg_L']) for r in replay),meta['max_abs_replay_diff_mg_L'])
 mask=sections['Masks']
 assert len(mask)==24 and sum(int(r['anchor_violations']) for r in mask)==0
 assert sum(int(r['histories']) for r in mask)==total*3
 for r in mask:
  assert int(r['masked_cells'])==sum(int(r['missing_'+k]) for k in ['Cl','Ta','Q'])
  assert int(r['cells'])==int(r['histories'])*48*24
  assert int(r['forward_fallback_cells'])<=int(r['masked_cells'])
 for method in ['median','forward','seasonal']:
  for k in ['Cl','Ta','Q']:
   hidden=sum(int(r['hidden_cells']) for r in sections['Input_reconstruction'] if r['method']==method and r['variable']==k)
   assert hidden==sum(int(r['missing_'+k]) for r in mask)
 def key(r):return r['station'],r['target_season'],r['lead_h'],r['method']
 scores={key(r):r for r in sections['Scores']}
 assert len(scores)==1296
 annual=defaultdict(list)
 for row in sections['Annual']:annual[key(row)].append(row)
 for k,v in scores.items():
  assert len(annual[k])==4
  assert int(v['origins'])==sum(int(t['origins']) for t in annual[k])
  if v['target_season']=='all':assert int(v['origins'])==total
  for m in ('MAE','bias','mean_abs_displacement'):
   close(v[m],statistics.mean(float(t[m]) for t in annual[k]))
   if k[0]=='network':
    close(v[m],statistics.mean(float(w[m]) for j,w in scores.items() if j[0]!='network' and j[1:]==k[1:]))
 cells=defaultdict(dict)
 for row in sections['Seed_mask']:
  cells[key(row)][(int(row['seed']),int(row['mask']))]=row
 for k,v in cells.items():
  assert len(v)==9 and {s for s,_ in v}=={42,43,45} and {r for _,r in v}=={1,2,3}
  for m in ('MAE','bias','mean_abs_displacement'):
   close(scores[k][m],statistics.mean(float(t[m]) for t in v.values()))
 assert len(sections['Paired'])==1944
 for row in sections['Paired']:
  a=key(row);b=a[:-1]+(row['reference'],)
  for m,k in [('MAE','dMAE'),('bias','dBias')]:
   close(row[k],float(scores[a][m])-float(scores[b][m]))
   for days in [7,14]:
    assert 1800<int(row[f'draws_{days}d'])<=2000
    assert float(row[f'{k}_lo_{days}d'])<=float(row[f'{k}_hi_{days}d'])
   if a in cells:
    changes={(s,r):float(v[m])-float(cells[b][s,r][m]) for (s,r),v in cells[a].items()}
    for ax,tag in enumerate(['seed','mask']):
     means=[statistics.mean(v for i,v in changes.items() if i[ax]==level) for level in {i[ax] for i in changes}]
     close(row[k+'_'+tag+'_sd'],statistics.stdev(means))
 assert sections['Primary_12h']==[r for r in sections['Paired'] if r['station']=='network' and r['lead_h']=='12']
 print('PASS: checksums, replay counts, masked cells, annual and station averaging, all paired scores, seed and mask SDs.',flush=True)
if __name__=='__main__':check(Path(__file__).resolve().parent)
