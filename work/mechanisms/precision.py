from hydro import *
from urban import subset_map
def main():
    site=load('urban_provenance').set_index('station')
    vals=load('urban_values')
    tests=[]
    for (tag,indic,stat,b),z in vals.groupby(['version','indicator','stat','block']):
        if b not in (1,336):continue
        for group,ids in subset_map().items():
            x=site.loc[ids,'urban_pct'].to_numpy()
            y=z.set_index('station').loc[ids,'value'].to_numpy()
            u=site.loc[ids,'manuscript_pct'].to_numpy()
            tests.append(dict(version=tag,indicator=indic,stat=stat,subset=group,n=len(ids),slope_unrounded=np.polyfit(x,y,1)[0],r2_unrounded=cor(x,y)**2,r2_rounded=cor(u,y)**2))
    write(tests,'urban_precision')
    z=pd.DataFrame(tests)
    print(z.query('version=="revised" and indicator=="Cl96" and subset in ["all","without_Fletchers"]').round(5).to_string(index=False))
    print(site.urban_pct.sub(site.archived_qgis_pct).abs().max())
    q=load('urban_fits')
    print('Smallest valid replicates',q.bootstrap_valid_r.min())
    y=load('hysteresis');print(y.query("fold!='fixed' and setting=='raw24'").n.min())
if __name__=='__main__':main()
