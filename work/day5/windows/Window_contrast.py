"""Reproduce the two-station contrast using the verified paired summary tables."""
from pathlib import Path
import hashlib, json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

root = Path(__file__).resolve().parents[3]/'outputs/Day5_Supplementary/Windows'
audit = json.loads((root/'Verified.json').read_text(encoding='utf8'))
assert audit['status']=='PASS'
def load(name):
    path=root/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==audit['files'][name]
    return pd.read_csv(path).query('comparison=="level"')
lead = load('Lead_metrics.csv').query('cohort=="common" and block_days==7 and h>0')
all_rates = load('NSE_rates.csv').query('station=="Silver_minus_MGCC"')
assert len(all_rates)==60
common=all_rates.query('cohort=="common"')
assert len(common)==30
rates=common.query('block_days==7 and boundary_h==5').set_index('window_h')
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,'pdf.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#96aab2','text.color':'#152e40','axes.labelcolor':'#243d50',
    'xtick.color':'#3a5062','ytick.color':'#3a5062'})
fig=plt.figure(figsize=(7.5,3.66))
a=fig.add_axes([.085,.238,.395,.57])
b=fig.add_axes([.61,.238,.369,.57])
ink='#173547'
colors={'MGCC':'#0b716e','Silver':'#ad471c'}
styles={1:'-',3:(0,(5,2)),5:(0,(1,1.5))}
for axis in (a,b):
    axis.tick_params(length=0,pad=4)
    axis.set_axisbelow(True)
a.grid(axis='y',color='#dee5ea',lw=.6)
a.axvline(5,color='#a6b2ba',linestyle=':',lw=.9)
for st,c in colors.items():
    for w,style in styles.items():
        d=lead.query('station==@st and window_h==@w').sort_values('h')
        assert len(d)==12
        a.plot(d.h,d.NSE,color=c,ls=style,lw=1.5)
    a.text(8.3 if st=='MGCC' else 7.55,.882 if st=='MGCC' else .558,st if st=='Silver' else 'Credit MGCC',
           color=c,fontweight='bold',fontsize=8.1,horizontalalignment='center')
a.set(xlim=(.87,12.15),ylim=(.50,1.015),xticks=[1,3,5,7,9,12],
      ylabel='Nash–Sutcliffe efficiency',xlabel='Forecast lead (h)')
a.legend(handles=[Line2D([],[],ls=ls,color=ink,label=f'{w} h') for w,ls in styles.items()],
         ncol=3,frameon=False,loc='lower left',bbox_to_anchor=(0,1.015),borderaxespad=0,
         columnspacing=1,handletextpad=.5,handlelength=2.2,fontsize=8)
b.set(xlim=(-.012,.041),ylim=(-.57,5.57),yticks=[5,4,3,1.95,.95,-.05],
      yticklabels=['1 h','3 h','5 h']*2,xticks=[-.01,0,.01,.02,.03,.04],
      xticklabels=['−0.01','0','0.01','0.02','0.03','0.04'],xlabel='Silver minus Credit MGCC (NSE per hour)')
b.axvspan(-.012,0,color='#eff4f5',zorder=-3)
b.axvline(0,c=ink,lw=.85)
b.axhline(2.48,c='#cfdce2',lw=.8)
for i,(metric,label,clr,mark) in enumerate([('early','1–5 h','#155a87','o'),('late','5–12 h','#6a548d','D')]):
    col=metric+'_loss_per_hour'
    for j,w in enumerate(styles):
        y=5-i*3.05-j
        row=rates.loc[w]
        b.plot([row[col+'_lo'],row[col+'_hi']],[y,y],lw=1.65,c=clr)
        b.scatter(row[col],y,color=clr,edgecolors='white',linewidths=.55,s=27,marker=mark,zorder=4)
    b.text(.038 if i else -.01115,.95 if i else 4.,label,ha='right' if i else 'left',
           va='center',fontsize=7.6,color=clr,fontweight='bold')
fig.text(.027,.94,'A   NSE by input window',fontsize=9.7,weight='bold')
fig.text(.55,.94,'B   Difference in hourly NSE loss',fontsize=9.7,weight='bold')
fig.text(.55,.85,'Positive values indicate faster loss at Silver.',fontsize=8)
fig.text(.027,.067,'CNN–GRU  ·  Common origins  ·  4 rolling test years  ·  3 seeds  ·  Hourly targets held fixed',fontsize=7.6)
fig.text(.027,.021,'Bars show 95% paired intervals from 2,000 resamples of 7-day calendar blocks. The 5 h split is descriptive.',fontsize=7.35)
fig.savefig(root/'Window_contrast.pdf')
fig.savefig(root/'Window_contrast.png',dpi=600)
fig.savefig(root/'Window_preview.png',dpi=150)
plt.close(fig)
