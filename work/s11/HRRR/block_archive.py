"""Reconstructible primary contrasts without releasing hourly water-quality measurements."""
from score import *
rows=[]
for model,H,P in saved():
 L=np.abs(P[:,:,-1,:,:]-y[None,:,-1,:,None]).mean((2,3))
 for b in (7,14):
  bid=((t-pd.Timestamp('2020-04-01')).days//b).to_numpy()
  for i in range((365+b-1)//b):
   m=bid==i
   rows.append([model,b,i,m.sum(),*L[:,m].sum(axis=1)])
pd.DataFrame(rows,columns='model days block n baseline sum6 sum12'.split()).to_csv('block_MAE.csv',index=False)
