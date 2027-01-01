"""Post hoc validation-boundary check. Always retain the primary solution."""
from fit_weather import *
import fit_weather as fw
from score import ci
fw.D=Path('extra'); fw.D.mkdir(exist_ok=True)
fw.A=np.array([1,10,100,1000,10000,100000,1000000,10000000],float)
ans=[]
for j in range(8):
 fw.ridge(j)
 a=np.load(fw.D/f'Ridge_{j}.npz');primary=np.load(f'pred/Ridge_{j}.npz')
 assert np.all(a['selection'][:,:,1]<=primary['selection'][:,:,1]+1e-8)
 s=a['s']; y=Y[s+11,j]; pred=a['pred'][:,:,-1,0]
 ans.append(np.abs(pred-y))
 print(j,a['selection'][:,-1,0],flush=True)
val=np.stack(ans,-1).mean(-1)
rows=[]
for i in [1,2]:
 d=(val[i]-val[0])[:,None];b7=ci(d,'all',7)[0].ravel();b14=ci(d,'all',14)[0].ravel()
 rows.append([6*i,len(s),val[0].mean(),val[i].mean(),d.mean(),*b7,*b14])
out=pd.DataFrame(rows,columns='age n mae0 mae1 change lo7 hi7 lo14 hi14'.split())
out.to_csv('ridge_extended.csv',index=False); print(out.round(4).to_string(index=False))
