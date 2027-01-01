"""Audit manuscript Silver / MGCC contrasts from saved predictions. No fitting."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'day3'))
from blocks import (pd,np,Path,CI,D,W,C,DATA,G,MODELS,L,SEEDS,SITES,FOLDS,save,
                    weights,window,origins,read_pred,COMMON,FEAT,sha,FH)
out=W.parent/'outputs'/'Claim_review'
out.mkdir(exist_ok=True)
assert sha(FEAT)==FH
leads=np.array([0,4,11])
results={};norms={}
for f in FOLDS:
    for site in ['Silver','MGCC']:
        i=SITES.index(site)
        u=origins(f,'test',i)
        y=C[u[:,None]+leads,i]
        errs=[];abs_errs=[]
        for model in L:
            seeds=SEEDS if model in MODELS else [0]
            err=np.array([read_pred(f,'test',i,u,model,s)[:,leads]-y for s in seeds])
            errs.append(np.mean(err**2,axis=0))
            abs_errs.append(np.mean(np.abs(err),axis=0))
        inputs=np.column_stack([np.ones(len(u)),y,y*y,*errs,*abs_errs])
        for co,mask in [('common',COMMON[u]),('station',np.ones(len(u),bool))]:
            for bh in [168,336]:
                w=weights(f,bh)
                idx=(u[mask]-window(f,'test')[0])//bh
                rows=np.zeros((w.shape[1],inputs.shape[1]))
                np.add.at(rows,idx,inputs[mask])
                z=w@rows
                sst=z[:,4:7]-z[:,1:4]**2/z[:,0:1]
                nse=1-z[:,7:7+3*len(L)].reshape(len(z),len(L),3)/sst[:,None,:]
                nmae=z[:,7+3*len(L):].reshape(len(z),len(L),3)/np.sqrt(sst*z[:,0:1])[:,None,:]
                assert np.isfinite(nmae).all()
                norms[(f,site,co,bh)]=nmae
                assert np.isfinite(nse).all()
                results[(f,site,co,bh)]=nse
    print(f,flush=True)
def describe(a):
    return [a[0],*np.percentile(a[1:],[2.5,97.5])]
rows=[];normrows=[]
for split,folds in [('fixed',FOLDS[:1]),('rolling',FOLDS[1:])]:
    base=pd.read_csv(CI/(split+'_decline.csv')).query("stat=='NSE'").set_index(['station','cohort','block_h','model'])
    normbase=pd.read_csv(D/'scores/fixed_station_summary.csv').query("part=='test'") if split=='fixed' else pd.read_csv(W.parent/'outputs/Day3_Seeds_Rolling/Station_rolling.csv')
    normbase=normbase.query("subset=='all'").set_index(['station','cohort','model','h'])
    for co in ['common','station']:
        for bh in [168,336]:
            for j,model in enumerate(L):
                pair=[];normpair=[]
                for site in ['Silver','MGCC']:
                    a,b,c=np.mean([results[(f,site,co,bh)][:,j] for f in folds],axis=0).T
                    info=base.loc[(site,co,bh,model)]
                    for k,val in [('rate_early',(a-b)/4),('rate_late',(b-c)/7),('drop_1_12',a-c)]:
                        np.testing.assert_allclose(describe(val),info[[k,k+'_lo',k+'_hi']].to_numpy(float),rtol=1e-8,atol=1e-9)
                    pair.append(dict(NSE1=a,NSE5=b,NSE12=c,drop_1_5=a-b,drop_5_12=b-c,rate_early=(a-b)/4,rate_late=(b-c)/7,rate_contrast=(a-b)/4-(b-c)/7,drop_1_12=a-c))
                    r,s,t=np.mean([norms[(f,site,co,bh)][:,j] for f in folds],axis=0).T
                    for h,v in zip([1,5,12],[r,s,t]):
                        np.testing.assert_allclose(v[0],normbase.loc[(site,co,model,h),'nMAE'],rtol=1e-8,atol=1e-9)
                    normpair.append(dict(nMAE1=r,nMAE5=s,nMAE12=t,rate_early=(s-r)/4,rate_late=(t-s)/7,rate_contrast=(s-r)/4-(t-s)/7))
                for k,x in normpair[0].items():
                    y=normpair[1][k]
                    normrows.append([split,co,bh,model,k,x[0],y[0],*describe(x-y)])
                for k,x in pair[0].items():
                    y=pair[1][k]
                    est,lo,hi=describe(x-y)
                    rows.append([split,co,bh,model,k,x[0],y[0],est,lo,hi])
outcomes=pd.DataFrame(rows,columns=['split','origins','block_hours','model','measure','Silver','MGCC','Silver_minus_MGCC','lo95','hi95'])
save(outcomes,out/'Silver_MGCC.csv')
save(pd.DataFrame(normrows,columns=outcomes.columns),out/'Silver_MGCC_nMAE.csv')
print(outcomes.query("split=='rolling' and origins=='common' and block_hours==168 and model in @MODELS and measure in ['NSE12','rate_early','rate_late','rate_contrast']").round(5).to_string(index=False))
screen=[]
for split,folds in [('fixed',FOLDS[:1]),('rolling_period',FOLDS[1:])]:
    t0=window(folds[0],'test')[0]
    t1=window(folds[-1],'test')[1]
    for site in SITES:
        x=DATA[site+'_Cl'].iloc[t0:t1]
        x=x.where(np.isfinite(x)&(x>0))
        m=x.rolling(96,min_periods=96).mean()
        screen.append([split,site,G[t0],G[t1-1],x.count(),(x>640).sum(),m.count(),(m>120).sum(),100*(m>120).sum()/m.count()])
t=pd.DataFrame(screen,columns=['split','station','first_hour','last_hour','valid_hours','hours_over_640','valid_96h_windows','windows_over_120','percent_windows_over_120'])
if (W/'rebuild/screening.csv').is_file():
    ref=pd.read_csv(W/'rebuild/screening.csv')
    for h,th,c1,c2 in [(1,640,'valid_hours','hours_over_640'),(96,120,'valid_96h_windows','windows_over_120')]:
        r=ref[(ref.window_hours==h)&(ref.threshold_mg_L==th)].set_index('station')
        np.testing.assert_array_equal(t.iloc[:8][[c1,c2]].to_numpy(),r.loc[SITES,['n','n_above']].to_numpy())
save(t,out/'Observed_windows.csv')
print('PASS',len(outcomes),len(t))
