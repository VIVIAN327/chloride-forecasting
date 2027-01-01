"""Small supplementary figure from public aggregate CSVs only."""
from pathlib import Path
import os,sys
def draw(folder):
 os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'mpl')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 import numpy as np
 import pandas as pd
 from matplotlib.ticker import MaxNLocator
 Z=pd.read_csv(folder/'Paired.csv')
 INK='#162d40'; TEXT='#243745'; GRAY='#504d5a'; AXIS='#778691'; GUIDE='#d6dfe3'
 BLUE='#16588b'; TEAL='#057b77'; RED='#ba4b1b'; VIOLET='#5b487e'
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':7.2,'ytick.labelsize':7.2,'axes.edgecolor':AXIS,'axes.labelcolor':TEXT,'xtick.color':TEXT,'ytick.color':TEXT,'text.color':TEXT,'pdf.fonttype':42,'axes.linewidth':.6,'axes.unicode_minus':True})
 fig=plt.figure(figsize=(7.25,6.20))
 x1=fig.add_axes([.094,.610,.380,.275])
 x2=fig.add_axes([.586,.610,.380,.275])
 x3=fig.add_axes([.190,.114,.523,.306])
 def basic(ax,vertical=False):
  ax.spines[['right','top']].set_visible(False)
  ax.set_axisbelow(True)
  ax.grid(True,axis='x' if vertical else 'y',color=GUIDE,lw=.55)
  ax.tick_params(width=.6,length=2.5)
  if vertical:ax.axvline(0,color=GRAY,linewidth=.8,ls='--',zorder=1)
  else: ax.axhline(0,color=GRAY,linewidth=.8,ls='--',zorder=1)
 def plot(ax,series):
  basic(ax)
  for offset,(k,b,q,c,n,marker) in enumerate(series):
   r=Z[(Z.station=='network')&(Z.method==k)&(Z.reference==b)&(Z.target_season==q)].sort_values('lead_h')
   assert len(r)==12
   x=r.lead_h.to_numpy()+(offset-(len(series)-1)/2)*.18
   y=r.dMAE.to_numpy()
   ax.vlines(x,r.dMAE_lo_7d,r.dMAE_hi_7d,color=c,alpha=.72,lw=.7,zorder=3)
   ax.plot(x,y,color=c,linewidth=1.15,marker=marker,ms=3.1,mew=.25,mec='white',label=n,zorder=4)
  ax.set_xlim(.4,12.6)
  ax.set_xticks([1,3,5,7,9,12])
  ax.yaxis.set_major_locator(MaxNLocator(5))
  ax.set_ylabel('MAE difference (mg/L)',labelpad=2)
  ax.set_xlabel('Forecast lead (h)',labelpad=1.7)
  ax.legend(loc='lower left',bbox_to_anchor=(0,.996),ncol=len(series),fontsize=6.9,borderaxespad=0,handlelength=1.3,handletextpad=.4,columnspacing=.85,frameon=False)
 plot(x1,[('median','complete','all',BLUE,'All months','o'),('median','complete','Nov_Apr',RED,'Nov–Apr','s'),('median','complete','May_Oct',TEAL,'May–Oct','^')])
 plot(x2,[('forward','median','all',TEAL,'Forward fill','s'),('seasonal','median','all',VIOLET,'Seasonal median','o')])
 basic(x3,True)
 r=Z[(Z.lead_h==12)&(Z.method=='median')&(Z.reference=='complete')&(Z.target_season=='all')]
 assert len(r)==9 and r.iloc[0]['station']=='network'
 x3.axhspan(-.5,.5,color='#e4eff4',zorder=-2)
 x3.set_ylim(8.6,-.6)
 x3.set_yticks(np.arange(9),['Network']+list(r.station.iloc[1:]))
 x3.get_yticklabels()[0].set_weight('bold')
 x3.spines['left'].set_visible(False)
 x3.tick_params(axis='y',length=0,pad=5)
 x3.xaxis.set_major_locator(MaxNLocator(6))
 x3.set_xlabel('MAE difference (mg/L)',labelpad=2)
 for i,(_,row) in enumerate(r.iterrows()):
  c=INK if i==0 else BLUE
  l,h=row.dMAE_lo_7d,row.dMAE_hi_7d
  x3.hlines(i,l,h,color=c,lw=1.0)
  x3.plot(row.dMAE,i,marker='D' if i==0 else 'o',ms=4.7 if i==0 else 4.2,mew=.4,mec='white',color=c)
  def fmt(v):
   return (f'{v:+.4f}' if abs(v)<.0005 else f'{v:+.3f}').replace('-', '−')
  strv=f'{fmt(row.dMAE)}  [{fmt(l)}, {fmt(h)}]'
  x3.text(1.035,i,strv,color=c,fontsize=7.2,ha='left',va='center',transform=x3.get_yaxis_transform(),weight='bold' if i==0 else 'normal')
 for x,y,label in [(.022,.96,'A   Training median minus complete'),(.520,.96,'B   Alternative fills minus training median'),(.022,.455,'C   Training median minus complete at 12 h')]:
  fig.text(x,y,label,weight='bold',color=INK,size=9.0)
 fig.text(.731,.455,'Difference [95% interval]',size=7.4,weight='bold',color=INK)
 fig.text(.022,.012,'Points show paired differences. Bars give 95% intervals from 2,000 synchronized seven-day block resamples.',fontsize=7.1,color=GRAY)
 fig.savefig(folder/'Imputation.pdf',metadata={'Creator':'Matplotlib','CreationDate':None,'ModDate':None})
 fig.savefig(folder/'Imputation.png',dpi=450)
 plt.close(fig)
if __name__=='__main__':
 if len(sys.argv)!=2:raise SystemExit('Usage: python figure.py FOLDER_WITH_PAIRED_CSV')
 draw(Path(sys.argv[1]))
