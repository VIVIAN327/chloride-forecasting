"""Render Figures S1 and S5-S8 locally after evaluate, explain, ablation-score and secondary urban.

Run python -B plot_supplement.py [--preview] from a private study stage.
S1 uses the original horizon-12 exceedance algorithm on the local predictions.
S5-S8 adapt the original manuscript Figures 3-6 plotting script.
Outputs under outputs/Supplement_plots are private, including derived plot inputs.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle
from matplotlib.colors import LinearSegmentedColormap

ROOT=Path(__file__).resolve().parent
HERE=ROOT/'outputs/Supplement_plots'
DATA=HERE/'data'
PRINT=['Fletchers','Old Derry','Levi','MGCC','Hwy10','Silver','Cataract','Belfountain']
METHODS=['Persistence','AR48','Ridge','CNN_GRU','iDiffTransformer','WaterQualityDL','XGBoost']
DISPLAY=['Persistence','AR(48)','Ridge','CNN–GRU','iDiffTransformer','WaterQualityDL','XGBoost']
INK='#162d40'; TEXT='#243745'; GRAY='#504d5a'; AXIS='#778691'; GUIDE='#d6dfe3'
BLUE='#16588b'; TEAL='#057b77'; RED='#ba4b1b'; GOLD='#dd882e'; VIOLET='#5b487e'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
    'font.size':8.5,'text.color':TEXT,'axes.labelcolor':INK,'axes.labelsize':9.0,
    'axes.labelpad':3.2,'axes.edgecolor':AXIS,'axes.linewidth':.6,
    'axes.spines.right':False,'axes.spines.top':False,'axes.axisbelow':True,
    'axes.titleweight':'bold','axes.titlesize':9.4,'axes.titlecolor':INK,
    'xtick.labelsize':8.2,'ytick.labelsize':8.2,'xtick.color':TEXT,'ytick.color':TEXT,
    'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.3,'ytick.major.size':2.3,
    'xtick.major.pad':2.4,'ytick.major.pad':2.4,'grid.color':GUIDE,'grid.linewidth':.48,
    'legend.frameon':False,'legend.handletextpad':.5,'legend.columnspacing':1.55,
    'legend.fontsize':8.6,'lines.solid_capstyle':'round','lines.dash_capstyle':'butt',
    'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','figure.facecolor':'white',
    'svg.fonttype':'none','svg.hashsalt':'chloride-credit'})

def write_table(name,t):
    DATA.mkdir(exist_ok=True,parents=True)
    t.to_csv(DATA/(name+'.csv'),index=False,float_format='%.12g')

def read(name):
    return pd.read_csv(DATA/(name+'.csv'))

def gather(root,figure):
    wr=root/'work'; mech=wr/'mechanisms'
    out=root/'outputs'; roll=out/'Day3_Seeds_Rolling'; interp=out/'Day4_Interpretation'
    if figure in ('all','S5'):
        for name in ['urban_values','urban_fits']:
            u=pd.read_csv(mech/(name+'.csv')).query("version=='revised' and indicator=='Cl96' and block==336")
            if name=='urban_fits':
                u=u.query("subset in ['all','without_Fletchers']")
                u=u[['version','block','indicator','stat','subset','n_sites','intercept','slope','r2','r2_lo','r2_hi']]
            write_table(name,u)
    if figure in ('all','S6'):
        d=pd.read_csv(wr/'day3/intervals/rolling_metrics.csv')
        d=d.query("block_h==168 and cohort=='common' and model in ['CNN_GRU','AR48','Persistence'] and station!='network'")
        ref=pd.read_csv(roll/'Station_rolling.csv').query("cohort=='common' and subset=='all' and model in ['CNN_GRU','AR48','Persistence'] and h>0")
        chk=d.merge(ref,on=['station','model','h'],how='inner',validate='one_to_one')
        assert len(chk)==len(d)==288
        np.testing.assert_allclose(chk.NSE_x,chk.NSE_y,atol=1.e-9)
        write_table('station_NSE',d[['station','model','h','cohort','block_h','NSE','NSE_lo','NSE_hi']])
    if figure in ('all','S7'):
        s=pd.read_csv(interp/'SHAP.csv').query("fold=='rolling' and station=='network' and sample=='all' and quantity in ['concentration','change']")
        write_table('SHAP_groups',s[['quantity','h','group','share_pct','share_pct_seed_sd']])
        ab=pd.read_csv(interp/'Ablation_paired.csv').query("fold=='rolling' and station=='network' and cohort=='common' and block_h==168 and h==12")
        write_table('ablation',ab[['variant','h','block_h','delta_MAE','delta_MAE_lo','delta_MAE_hi']])
    if figure in ('all','S8'):
        t=pd.read_csv(roll/'Timing_12h.csv')
        h=pd.read_csv(wr/'seed_dynamics/results/hourly_runs.csv').query("fold!='fixed' and horizon_h==12")
        h=h.groupby(['station','model','fold'])[['N','tp640','fn640','fp640']].mean().groupby('model').sum().loc[t.model]
        np.testing.assert_allclose(t.hourly_POD,(h.tp640/(h.tp640+h.fn640)).to_numpy())
        np.testing.assert_allclose(t.hourly_FAR,(h.fp640/(h.tp640+h.fp640)).to_numpy())
        np.testing.assert_allclose(t.window_POD,t.tp640/(t.tp640+t.fn640))
        np.testing.assert_allclose(t.window_FAR,t.fp640/(t.tp640+t.fp640),equal_nan=True)
        p=pd.read_csv(wr/'seed_dynamics/results/peak_sensitivity_runs.csv').query("fold!='fixed' and horizon_h==12")
        for tol in [1,3,6,12]:
            tmp=p[p.tolerance_h==tol].groupby(['station','model','fold'])[['observed_peaks','predicted_peaks','matched_peaks']].mean().groupby('model').sum().loc[t.model]
            np.testing.assert_allclose(t['recall_'+str(tol)],(tmp.matched_peaks/tmp.observed_peaks).to_numpy())
            np.testing.assert_allclose(t['precision_'+str(tol)],(tmp.matched_peaks/tmp.predicted_peaks).to_numpy())
        write_table('thresholds_and_peaks',t[['model','hourly_POD','window_POD','hourly_FAR','window_FAR']+[f'{metric}_{tol}' for metric in ['recall','precision'] for tol in [1,3,6,12]]])

def save(fig,num,preview):
    fig.canvas.draw()
    rect=fig.get_tightbbox(fig.canvas.get_renderer())
    width,height=fig.get_size_inches()
    if min(rect.x0,rect.y0,width-rect.x1,height-rect.y1)<-.01:
        raise RuntimeError(f'Figure {num} extends outside page: {rect.bounds}')
    if preview:
        tmp=HERE/'preview'; tmp.mkdir(exist_ok=True)
        fig.savefig(tmp/f'FigS{num}.png',dpi=180)
    else:
        fig.savefig(HERE/f'FigS{num}.png',dpi=600)
        fig.savefig(HERE/f'FigS{num}.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    print(f'Figure S{num}: {width:.2f} x {height:.2f} in, margins {rect.bounds}')
    plt.close(fig)

def title(ax,s,pad=4):
    ax.set_title(s,loc='left',pad=pad)

def urban(preview):
    src=read('urban_values')
    fits=read('urban_fits').set_index(['stat','subset'])
    fig,axes=plt.subplots(2,2,figsize=(6.4,4.65))
    fig.subplots_adjust(left=.102,right=.983,bottom=.102,top=.94,hspace=.50,wspace=.32)
    for j,stat in enumerate(['mean','sd']):
        for i,subset in enumerate(['all','without_Fletchers']):
            ax=axes[i,j]
            d=src[src.stat==stat]
            if i: d=d[d.station!='Fletchers']
            fit=fits.loc[(stat,subset)]
            np.testing.assert_allclose(np.polyfit(d.urban,d.value,1),[fit.slope,fit.intercept],rtol=1e-7)
            np.testing.assert_allclose(np.corrcoef(d.urban,d.value)[0,1]**2,fit.r2,rtol=1e-7)
            xy=np.array([max(d.urban.min(),-fit.intercept/fit.slope),d.urban.max()])
            ax.plot(xy,fit.slope*xy+fit.intercept,color=BLUE,lw=1.35,zorder=1)
            ordinary=d[d.station!='Fletchers']
            ax.scatter(ordinary.urban,ordinary.value,s=19,edgecolor=BLUE,facecolor='none',lw=1.0,zorder=3)
            if not i:
                high=d[d.station=='Fletchers'].iloc[0]
                ax.scatter([high.urban],[high.value],s=28,marker='D',color=RED,zorder=4)
                ax.annotate('Fletchers',xy=(high.urban,high.value),xytext=(-7,5),textcoords='offset points',ha='right',va='center',color=RED,fontweight='bold',fontsize=8.3)
                ax.set(xlim=(8,77),ylim=(-22,975),xticks=np.arange(10,71,10),yticks=[0,250,500,750])
                ax.set_xlabel('Urban cover (%)')
            else:
                ax.set(xlim=(10,38),xticks=[10,15,20,25,30,35])
                if not j: ax.set(ylim=(0,535),yticks=[0,100,200,300,400,500])
                else: ax.set(ylim=(0,266),yticks=[0,50,100,150,200,250])
                ax.set_xlabel('Urban cover (%)')
            ax.grid(axis='y')
            ax.set_ylabel(('Mean chloride' if not j else 'Chloride SD')+' (mg/L)')
            tag='abcd'[2*i+j]
            title(ax,f'({tag})  '+('Without Fletchers' if i else 'All stations')+f' (n = {len(d)})')
            ax.text(.043,.94,'R² = '+f'{fit.r2:.3f}',ha='left',va='top',transform=ax.transAxes,color=INK,fontsize=8.6,fontweight='bold',bbox=dict(fc='white',ec='none',pad=.8))
            ax.text(.043,.815,f'95% CI  {fit.r2_lo:.3f}–{fit.r2_hi:.3f}',ha='left',va='top',transform=ax.transAxes,fontsize=8.1,color=GRAY,bbox=dict(fc='white',ec='none',pad=.8))
    save(fig,5,preview)

def curves(preview):
    d=read('station_NSE')
    fig,axes=plt.subplots(2,4,figsize=(6.4,4.18))
    fig.subplots_adjust(left=.09,right=.985,bottom=.126,top=.905,hspace=.32,wspace=.155)
    band='#c8e1ed'
    props={'Persistence':dict(color=GRAY,lw=1.2,ls=(0,(1.2,1.4)),zorder=2),
           'AR48':dict(color=RED,lw=1.25,ls=(0,(3.4,1.65)),zorder=3),
           'CNN_GRU':dict(color=BLUE,lw=1.35,marker='o',ms=2.6,mec='white',mew=.3,zorder=4)}
    for k,ax in enumerate(axes.flat):
        st=PRINT[k]
        for model,style in props.items():
            cur=d[(d.station==st)&(d.model==model)].sort_values('h')
            assert cur.h.tolist()==list(range(1,13))
            if model=='CNN_GRU':
                ax.fill_between(cur.h.to_numpy(),cur.NSE_lo.to_numpy(),cur.NSE_hi.to_numpy(),color=band,lw=0,zorder=1)
            ax.plot(cur.h,cur.NSE,**style)
        title(ax,'('+chr(97+k)+')  '+st,2.8)
        ax.set(xlim=(.65,12.35),ylim=(.365,1.022),yticks=np.arange(.4,1.01,.1),xticks=[1,5,9,12])
        if k%4: ax.tick_params(labelleft=False)
        ax.grid(axis='y')
    fig.text(.018,.525,'NSE',rotation=90,fontsize=9.2,va='center',ha='center')
    fig.text(.538,.019,'Forecast horizon (h)',va='bottom',ha='center',fontsize=9.2)
    leg=[Line2D([],[],label='CNN–GRU',**props['CNN_GRU']),Patch(fc=band,ec='none',label='CNN–GRU 95% CI'),
         Line2D([],[],label='AR(48)',**props['AR48']),Line2D([],[],label='Persistence',**props['Persistence'])]
    fig.legend(handles=leg,ncol=4,loc='upper center',bbox_to_anchor=(.53,.999),borderaxespad=.05,handlelength=2.3)
    save(fig,6,preview)

def interpretation(preview):
    d=read('SHAP_groups')
    ab=read('ablation').set_index('variant')
    fig=plt.figure(figsize=(6.4,4.95))
    axes=[fig.add_axes([.09,.598,.391,.287]),fig.add_axes([.586,.598,.391,.287])]
    groups=['local_Cl','peer_Cl','air_temperature','discharge']
    labels=['Local chloride','Other stations’ chloride','Air temperature','Discharge']
    fills=[BLUE,'#64b9bd','#e59b41',VIOLET]
    for ax,qty,heading in zip(axes,['concentration','change'],['(a)  Predicted concentration','(b)  Change from the last observation']):
        t=d[d.quantity==qty].pivot(index='h',columns='group',values='share_pct').sort_index()
        np.testing.assert_allclose(t.sum(axis=1),100,rtol=1e-8)
        z=np.zeros(12)
        for group,color in zip(groups,fills):
            ax.bar(t.index,t[group],bottom=z,width=.83,color=color,edgecolor='none',zorder=3)
            z+=t[group].to_numpy()
        title(ax,heading,4)
        ax.set(xlim=(.35,12.65),ylim=(0,100),yticks=[0,25,50,75,100],xticks=range(1,13),xlabel='Forecast horizon (h)')
        ax.grid(axis='y')
    axes[0].set_ylabel('SHAP share (%)')
    fig.legend(handles=[Patch(fc=c,label=l) for c,l in zip(fills,labels)],loc='upper center',bbox_to_anchor=(.51,.998),borderaxespad=.1,ncol=4,handlelength=1.1,columnspacing=1.3)
    ax=fig.add_axes([.291,.107,.442,.30])
    names={'no_Ta':'Omit air temperature','no_Q':'Omit discharge','no_peer_Cl':'Omit other stations’ chloride',
           'no_local_history':'Omit 47 h of local chloride','Cl_only':'All stations’ chloride only','local_Cl_only':'Local chloride only'}
    fig.text(.021,.455,'(c)  Change in 12 h mean absolute error after retraining',fontweight='bold',fontsize=9.4,color=INK)
    fig.text(.857,.421,'ΔMAE [95% CI]',ha='center',va='bottom',fontweight='bold',fontsize=8.3)
    ax.axvline(0,color='#5a6973',lw=1,ls=(0,(3,2)),zorder=2)
    for j,key in enumerate(names):
        r=ab.loc[key]
        mu,lo,hi=r.delta_MAE,r.delta_MAE_lo,r.delta_MAE_hi
        assert lo<=mu<=hi
        y=5-j
        if j%2==0: ax.add_patch(Rectangle((-.607,y-.46),2.172,.92,transform=ax.get_yaxis_transform(),fc='#f0f5f6',ec='none',clip_on=False,zorder=-3))
        ax.errorbar(mu,y,xerr=[[mu-lo],[hi-mu]],color=BLUE,elinewidth=1.3,fmt='o',mec='white',mew=.6,ms=5,capsize=2.3,zorder=3)
        ax.text(1.28,y,f'{mu:+.2f} [{lo:+.2f}, {hi:+.2f}]'.replace('-','−'),va='center',ha='center',transform=ax.get_yaxis_transform(),fontsize=8.4,color=INK)
    ax.set(xlim=(-1.93,.515),xticks=[-1.5,-1,-.5,0,.5],ylim=(-.56,5.56),yticks=range(5,-1,-1),yticklabels=list(names.values()),xlabel='MAE difference (mg/L)')
    ax.tick_params(axis='y',length=0,pad=6)
    ax.spines['left'].set_visible(False)
    save(fig,7,preview)

def detection(preview):
    data=read('thresholds_and_peaks').set_index('model').loc[METHODS]
    fig=plt.figure(figsize=(6.4,4.88))
    top=[fig.add_axes([x,.58,.331,.307]) for x in [.19,.647]]
    low=[fig.add_axes([x,.11,.331,.31]) for x in [.19,.647]]
    for j,(ax,metric) in enumerate(zip(top,['POD','FAR'])):
        for i,k in enumerate(METHODS):
            y=6-i
            a,b=100*data.at[k,'hourly_'+metric],100*data.at[k,'window_'+metric]
            if i%2==0: ax.axhspan(y-.48,y+.48,color='#f0f5f6',zorder=-3,lw=0)
            ax.scatter([a],[y],s=25,marker='o',color=BLUE,ec='white',lw=.45,zorder=3)
            if np.isfinite(b):
                ax.scatter([b],[y],s=25,marker='D',color=RED,ec='white',lw=.45,zorder=3)
            else: ax.text(34,y,'No window alerts',va='center',ha='left',color=RED,fontsize=7.7)
        ax.set(xlim=(-2.5,102.5),xticks=np.arange(0,101,20),ylim=(-.55,6.55),yticks=range(6,-1,-1),yticklabels=DISPLAY if j==0 else [])
        ax.grid(axis='x')
        ax.tick_params(axis='y',length=0,pad=6)
        ax.spines['left'].set_visible(False)
        title(ax,['(a)  Probability of detection (%)','(b)  False alarm ratio (%)'][j])
    fig.legend(handles=[Line2D([],[],marker='o',color=BLUE,ms=5,ls='none',label='Hour 12, all eligible forecasts'),
                        Line2D([],[],marker='D',color=RED,ms=4.7,ls='none',label='Any crossing in hours 1–12, initially ≤640 mg/L')],
               loc='upper center',bbox_to_anchor=(.5,.997),ncol=2,borderaxespad=.08,handlelength=.9)
    scale=LinearSegmentedColormap.from_list('ocean',['#eff6f7','#abd6de','#468ead','#083f64'])
    for j,(ax,metric) in enumerate(zip(low,['recall','precision'])):
        vals=data[[f'{metric}_{h}' for h in [1,3,6,12]]].to_numpy()*100
        ax.imshow(vals,cmap=scale,aspect='auto',vmin=0,vmax=100,interpolation='nearest')
        for i in range(7):
            for k in range(4):
                v=vals[i,k]
                ax.text(k,i,f'{v:.1f}',color=INK if v<62 else 'white',fontsize=8.5,va='center',ha='center',fontweight='bold' if v>=62 else 'normal')
        ax.set(yticks=range(7),yticklabels=DISPLAY if j==0 else [],xticks=range(4),xticklabels=['±1','±3','±6','±12'],xlabel='Matching tolerance (h)')
        for k in range(3): ax.axvline(k+.5,color='white',lw=1.1)
        for i in range(6): ax.axhline(i+.5,color='white',lw=1.1)
        ax.tick_params(axis='both',length=0,pad=4)
        ax.tick_params(axis='y',pad=6)
        ax.spines[:].set_visible(False)
        title(ax,['(c)  Peak recall (%)','(d)  Peak precision (%)'][j])
    save(fig,8,preview)



def empirical(root):
    import sys
    sys.path.insert(0,str(root/'work/day3'))
    import evaluate as ev
    counts=pd.read_csv(root/'work/seed_dynamics/results/hourly_runs.csv').query(
        "fold!='fixed' and model=='CNN_GRU' and horizon_h==12")
    counts=counts.groupby(['fold','station'])[['tp640','fp640','fn640','tn640']].mean()
    # The published panel shows the thresholds through 1,200 mg/L.
    levels=np.r_[np.arange(0,801,10),np.arange(850,1201,50)]
    def exceed(x):
        assert np.isfinite(x).all()
        return len(x)-np.searchsorted(np.sort(x),levels,side='right')
    k=np.flatnonzero(levels==640).item()
    rows=[]
    for i,site in enumerate(ev.SITES):
        n=0
        obs=np.zeros(len(levels))
        pred=np.zeros_like(obs)
        for f in ev.FOLDS[1:]:
            u=ev.origins(f,'test',i)
            act=exceed(ev.C[u+11,i])
            forecasts=[exceed(ev.read_pred(f,'test',i,u,'CNN_GRU',s)[:,11]) for s in ev.SEEDS]
            avg=np.mean(forecasts,axis=0)
            tp,fp,fn,tn=counts.loc[(f,site)].to_numpy()
            np.testing.assert_allclose([tp+fp,tp+fn,tp+fp+fn+tn],[avg[k],act[k],len(u)])
            obs+=act
            pred+=avg
            n+=len(u)
        assert n>0
        for level,a,p in zip(levels,obs/n,pred/n):
            rows.append((site,n,level,a,p))
    write_table('Empirical_curves',pd.DataFrame(rows,columns=['station','n','threshold_mg_L','observed_proportion','predicted_proportion']))

def plot_s1(preview):
    from matplotlib.ticker import NullLocator
    frame=read('Empirical_curves')
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelsize':9,'axes.edgecolor':'#94A3B8','xtick.color':'#314856','ytick.color':'#314856','text.color':'#173545','axes.titlecolor':'#173545','xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(4,2,sharex=True,sharey=True,figsize=(6.48,6.0))
    fig.subplots_adjust(bottom=.099, top=.90,hspace=.40,wspace=.11,left=.126,right=.978)
    for i,(site,ax) in enumerate(zip(['MGCC','Old Derry','Levi','Fletchers','Belfountain','Silver','Cataract','Hwy10'],axes.flat)):
     z=frame[frame.station==site]
     ax.set_title(site,loc='left',fontsize=9,fontweight='semibold',pad=3.8)
     ax.text(1,1.045,f'n = {z.n.iat[0]:,}',transform=ax.transAxes,fontsize=7.6,ha='right',color='#42596a')
     ax.set_axisbelow(True)
     ax.grid(axis='y', color='#D5E1E6',lw=.60)
     ax.set_xlim(-10,1215)
     ax.set_yscale('log')
     ax.set_ylim(.00027,150)
     ax.yaxis.set_minor_locator(NullLocator())
     ax.set_yticks([.001,.01,.1,1,10,100],['0.001','0.01','0.1','1','10','100'],fontsize=7.1)
     ax.set_xticks([0,300,640,900,1200])
     h=ax.axvline(640,ls=(0,(1.5,1.5)),color='#6B7981',lw=1.1,label='640 mg/L')
     a=ax.plot(z.threshold_mg_L,100*z.observed_proportion.where(z.observed_proportion>0),lw=1.65,color='#12495F',label='Observed')[0]
     b=ax.plot(z.threshold_mg_L,100*z.predicted_proportion.where(z.predicted_proportion>0),lw=1.35,color='#C44A1D',ls=(0,(3,1.35)),label='CNN–GRU, 12 h')[0]
    fig.legend(handles=[a,b,h],loc='upper center',frameon=False,ncol=3,handlelength=2.4,fontsize=9)
    fig.text(.55,.02,'Hourly chloride threshold (mg/L)',ha='center',fontsize=9)
    fig.text(.014,.505,'Hours above threshold (%)',rotation=90,va='center',fontsize=9)
    if preview:
        (HERE/'preview').mkdir(exist_ok=True)
        fig.savefig(HERE/'preview/FigS1.png',dpi=180)
    else:
        fig.savefig(HERE/'FigS1.png',dpi=500)
        fig.savefig(HERE/'FigS1.pdf')
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true',help='Write 180 dpi proofs only')
    parser.add_argument('--figure',choices=['S1','S5','S6','S7','S8','all'],default='all')
    opts=parser.parse_args()
    if not __debug__ or not (ROOT/'PRIVATE_RUN').is_file() or (ROOT/'.git').exists():
        raise SystemExit('Use an isolated study.py stage with assertions enabled.')
    if opts.figure in ('all','S1'):
        empirical(ROOT)
        with mpl.rc_context():
            plot_s1(opts.preview)
    if opts.figure!='S1':
        gather(ROOT,opts.figure)
        for name,plot in zip(['S5','S6','S7','S8'],[urban,curves,interpretation,detection]):
            if opts.figure in ('all',name):
                plot(opts.preview)
    print('Private figure output:',HERE)
