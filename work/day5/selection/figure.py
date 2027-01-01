"""Vector export from the locally generated selection summary. No individual records needed."""
from pathlib import Path
import os
os.environ['MPLBACKEND']='Agg'
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.lines import Line2D
V=Path(__file__).resolve().parent
O=V if (V/'Counts.csv').exists() else V.parents[2]/'outputs'/'Day5_Supplementary'/'Selection'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
text='#142f42';blue='#00746d';orange='#b84f1d';grid='#dbe3e6';muted='#526670'
counts=pd.read_csv(O/'Counts.csv').query('season=="all"').set_index(['station','group'])
levels=pd.read_csv(O/'MAE_contrasts.csv').query('block_days==7 and group=="common_8" and subtract=="all_12_local"').set_index('station')
sites=[s for s in levels.index if s!='network']+['network']
fig=plt.figure(figsize=(7.25,4.15),facecolor='white')
a=fig.add_axes([.158,.187,.292,.62]);b=fig.add_axes([.643,.187,.332,.62])
for ax in [a,b]:
    ax.set_ylim(8.6,-.62);ax.set_yticks([])
    ax.axhspan(7.54,8.55,color='#e7f2f2',ec='none',zorder=-3)
    ax.spines['bottom'].set_color('#9aadb3')
    ax.grid(axis='x',color=grid,linewidth=.55,zorder=-2)
    ax.tick_params(axis='x',colors=muted,length=2,width=.55,labelsize=7.8,pad=3)
a.set_xlim(-1,102);a.set_xticks([0,25,50,75,100])
b.set_xlim(-51,3);b.set_xticks([-50,-40,-30,-20,-10,0])
b.axvline(0,color=muted,linewidth=.9,zorder=1)
for y,st in enumerate(sites):
    label='Network' if st=='network' else st
    u=counts.loc[(st,'common_8')];v=counts.loc[(st,'all_12_local')]
    high=v.observed_high
    r=100*u.n/v.n
    wt='bold' if y==8 else 'normal'
    a.text(-6,y,label,ha='right',va='center',fontsize=8.3,fontweight=wt,color=text)
    if high>0:
        s=100*u.observed_high/high
        a.plot([s,r],[y,y],color='#aabec4',lw=1.45,zorder=2)
        a.scatter([s],[y],s=24,marker='D',color=orange,edgecolors='white',linewidths=.5,zorder=3)
    a.scatter([r],[y],s=29,marker='o',color=blue,edgecolors='white',linewidths=.5,zorder=3)
    a.text(156,y,f"{int(u.observed_high):,} / {int(high):,}" if high else '0 / 0',ha='right',va='center',color=text,fontweight=wt,fontsize=7.8)
    p=levels.loc[st];val=p.MAE_or_delta_mg_L
    b.plot([p.lo,p.hi],[y,y],color=text if y!=8 else blue,lw=1.5,zorder=2)
    b.scatter([val],[y],s=25 if y!=8 else 36,marker='o' if y!=8 else 's',color=text if y!=8 else blue,edgecolors='white',linewidths=.6,zorder=3)
    pos=p.lo-1.65 if p.lo>-33 else p.hi+2.
    b.text(pos,y,f'{val:.2f}'.replace('-','−'),va='center',ha='right' if p.lo>-33 else 'left',fontsize=7.6,color=text,fontweight=wt)
a.set_xlabel('Station-specific sample retained (%)',labelpad=5,color=text,fontsize=8.1)
b.set_xlabel('Common minus station-specific (mg/L)',labelpad=5,color=text,fontsize=8.1)
fig.text(.017,.94,'A   Retention at common origins',fontsize=9.35,weight='bold',color=text)
fig.text(.627,.94,'B   Change in 12 h MAE',fontsize=9.35,weight='bold',color=text)
fig.text(.627,.858,'CNN–GRU, 95% block intervals',fontsize=8.1,color=muted)
fig.text(.604,.854,'High values\nkept / eligible',color=muted,fontsize=7.6,ha='right',va='center',linespacing=1.14)
for x,c,shape,txt in [(.029,blue,'o','All values'),(.206,orange,'D','High values (>640 mg/L)')]:
    fig.add_artist(Line2D([x],[.86],transform=fig.transFigure,color=c,marker=shape,ms=4.9,linestyle='none'))
    fig.text(x+.016,.86,txt,ha='left',va='center',color=muted,fontsize=7.8)
fig.text(.017,.024,'The network MAE gives each site and year equal weight.',fontsize=7.1,color=muted)
for ext in ['pdf','png']:
    fig.savefig(O/('Selection.'+ext),dpi=600)
fig.savefig(V/'preview.png',dpi=160)
plt.close(fig)
