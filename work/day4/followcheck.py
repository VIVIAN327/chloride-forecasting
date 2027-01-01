from abscore import *
from evaluate import G
from zipfile import ZipFile
import io
sys.path.insert(0,str(W));from event_eval import assess as ev
def main():
 rows=[];ci=[];sums={};stat=[]
 groups=['AR48','iDiffTransformer','full']
 z=ZipFile(OUT/'Ablation_predictions.zip')
 for f in YEARS:
  first,end=window(f,'test')
  for i,st in enumerate(SITES):
   for part in ['validation','test']:
    with np.load(io.BytesIO(z.read(f'{f}/{part}/{st}.npz'))) as d:
     u=d['starts'];mask=d['common'];y=d['actual']
     assert np.array_equal(u,origins(f,part,i)) and np.array_equal(mask,COMMON[u])
     for v in ALL+groups[:2]:
      forecasts=[]
      for s in (SEEDS if v!='AR48' else [0]):
       pred=d[v+'_'+str(s)] if v in ALL else read_pred(f,part,i,u,v,s)
       forecasts.append(pred)
       if v=='local_Cl_only' and part=='test':
        meta=dict(fold=f,station=st,seed=s,model=v)
        seg=ev._segments(G[u+11],np.ones(len(u),bool))
        lag=ev._lag(seg,y[:,11],pred[:,11],meta,[])
        seen,prev=ev._observations(u,G,y,d['last_chloride'])
        episodes=[];warn=[]
        ev._episodes(u,G,seen,prev,meta,episodes);ev._warnings(u,G,y,pred,prev,episodes,meta,warn,[])
        stat.append(dict(**warn[-1],**lag))
      stacked=np.array(forecasts)
      err=abs(stacked-y).mean(0)
      rows.append(dict(fold=f,part=part,station=st,variant=v,n=mask.sum(),MAE=err[mask].mean(),MAE12=err[mask,11].mean()))
      if v=='full':references={'full':err}
      if part=='test' and v=='local_Cl_only':local=err
      if v in groups:references[v]=err
     if part=='test':
      for co,ok in [('common',mask),('station',np.ones(len(u),bool))]:
       for ref in groups:
        e=local[ok]-references[ref][ok]
        for bh in [168,336]:
         A1=weights(f,bh);ids=(u[ok]-first)//bh
         count=np.bincount(ids,minlength=A1.shape[1])
         ee=np.stack([np.bincount(ids,weights=e[:,h],minlength=len(count)) for h in H],1)
         effect=(A1@ee)/(A1@count)[:,None]
         sums[f,co,bh,ref]=sums.get((f,co,bh,ref),0)+withzero(effect)/8
  print(f,flush=True)
 summary=pd.DataFrame(rows).groupby(['fold','part','variant'],as_index=False)[['MAE','MAE12']].mean()
 v=summary.query("part=='validation'").drop(columns='part')
 v=v.rename(columns={'MAE':'validation_MAE','MAE12':'validation_MAE12'}).merge(summary.query("part=='test'").drop(columns='part'),on=['fold','variant'])
 v['validation_rank_CNN']=v.loc[v.variant.isin(ALL)].groupby('fold').validation_MAE.rank(method='min')
 save(v.sort_values(['fold','validation_MAE']),OUT/'Exploratory_validation.csv')
 for co in ['common','station']:
  for bh in [168,336]:
   for ref in groups:sums['rolling',co,bh,ref]=np.mean([sums[f,co,bh,ref] for f in YEARS],0)
 for (f,co,bh,ref),arr in sums.items():
  l,h=np.percentile(arr[1:],[2.5,97.5],axis=0)
  ci.append(pd.DataFrame(dict(fold=f,cohort=co,block_h=bh,A='local_Cl_only',B=ref,h=np.arange(13),delta_MAE=arr[0],lo=l,hi=h)))
 ci=pd.concat(ci)
 prior=pd.read_csv(OUT/'Ablation_paired.csv').query("station=='network' and variant=='local_Cl_only'")
 x=prior.merge(ci.query("B=='full'"),on=['fold','cohort','block_h','h'],validate='one_to_one')
 assert len(x)==260
 np.testing.assert_allclose(x[['delta_MAE_x','delta_MAE_lo','delta_MAE_hi']].values,x[['delta_MAE_y','lo','hi']].values,atol=1.e-8)
 save(ci,OUT/'Exploratory_paired.csv')
 evs=pd.DataFrame(stat)
 save(evs,AB/'local_timing.csv')
 q=evs.groupby(['fold','station'])[['eligible_onsets','predicted_first_at_onset','predicted_earliest_by_onset','tp640','fn640','fp640','series_lag_h']].mean()
 z=q.sum();assert z.eligible_onsets>0
 print(q.series_lag_h.mean(),z.predicted_first_at_onset/z.eligible_onsets,z.predicted_earliest_by_onset/z.eligible_onsets,z.tp640/(z.tp640+z.fn640),z.fp640/(z.tp640+z.fp640))
 print(v.query('validation_rank_CNN==1').round(3))
 print(ci.query("fold=='rolling' and cohort=='common' and h in [0,12]").round(3))
if __name__=='__main__':main()
