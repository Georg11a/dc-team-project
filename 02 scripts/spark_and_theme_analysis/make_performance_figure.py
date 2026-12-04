from pathlib import Path
import csv, io, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

REPO=Path(__file__).resolve().parents[2]
OUT=REPO/'04 visualizations/spark_benchmarks'
DATA=REPO/'04 visualizations/results_tables/spark_benchmarks'
OUT.mkdir(parents=True,exist_ok=True)
def read(name):
    with (DATA/name).open() as f: return list(csv.DictReader(f))
formats=read('jsonl_vs_parquet.csv'); cores=read('cores.csv'); parts=read('partitions.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#CCD3DB','axes.labelcolor':'#38475A','xtick.color':'#526174','ytick.color':'#526174','savefig.facecolor':'white'})
NAVY='#142C46'; BLUE='#3978C5'; GREEN='#008477'; GRAY='#9CAABC'
fig,axs=plt.subplots(1,3,figsize=(17,8),gridspec_kw={'width_ratios':[1.04,1,1]})
fig.subplots_adjust(left=.065,right=.975,top=.68,bottom=.30,wspace=.36)
fig.text(.065,.94,'What Spark changed in our full-corpus workflow',fontsize=25,fontweight='bold',color=NAVY)
fig.text(.065,.89,'1,844,831 raw posts  •  One Rivanna node  •  Lower elapsed time is better',fontsize=13,color='#526174')

ax=axs[0]
y=np.array([0.,1.2]); raw=np.array([float(formats[0][c]) for c in ['Q1_monthly_counts_s','Q2_one_sub_year_s']]); pq=np.array([float(formats[1][c]) for c in ['Q1_monthly_counts_s','Q2_one_sub_year_s']])
ax.barh(y-.17,raw,height=.29,color=GRAY,label='Raw JSONL + cleaning')
ax.barh(y+.17,pq,height=.29,color=GREEN,label='Prepared, partitioned Parquet')
for yy,r,p in zip(y,raw,pq):
    ax.text(r+.1,yy-.17,f'{r:.2f} s',va='center',fontsize=11,color=NAVY)
    ax.text(p+.1,yy+.17,f'{p:.2f} s',va='center',fontsize=11,color=GREEN,fontweight='bold')
ax.set_yticks(y,['Monthly\ncounts','Accounting\n2025 filter']); ax.invert_yaxis(); ax.set_xlim(0,8.2)
ax.set_xlabel('Query time (seconds)',labelpad=11)
ax.set_title('A  Reuse prepared data',loc='left',pad=47,fontsize=15,fontweight='bold',color=NAVY)
ax.text(0,1.055,f'{raw[0]/pq[0]:.1f}× / {raw[1]/pq[1]:.1f}× faster',transform=ax.transAxes,color=GREEN,fontsize=17,fontweight='bold')
ax.legend(loc='upper left',bbox_to_anchor=(0,-.22),frameon=False,fontsize=9.4)
ax.tick_params(axis='y',length=0); ax.xaxis.grid(True,alpha=.15); ax.set_axisbelow(True)

ax=axs[1]; x=np.array([int(r['cores']) for r in cores]); t=np.array([float(r['seconds']) for r in cores])
ax.plot(x,t,'o-',lw=2.6,ms=7,color=BLUE); ax.scatter([x[-1]],[t[-1]],s=95,color=GREEN,zorder=4)
for xx,tt in zip(x,t): ax.annotate(f'{tt:.1f}',(xx,tt),xytext=(0,10),textcoords='offset points',ha='center',fontsize=10,color=NAVY)
ax.set_xscale('log',base=2); ax.set_xticks(x,[str(v) for v in x]); ax.set_xlim(.85,19); ax.set_ylim(0,66)
ax.set_ylabel('Clean + aggregate time (seconds)'); ax.set_xlabel('CPU cores: Spark local[k]',labelpad=11)
ax.set_title('B  Increase parallelism',loc='left',pad=47,fontsize=15,fontweight='bold',color=NAVY)
ax.text(0,1.055,f'{t[0]:.1f} s → {t[-1]:.1f} s  ({t[0]/t[-1]:.1f}×)',transform=ax.transAxes,color=GREEN,fontsize=17,fontweight='bold')
ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
ax.text(0,-.24,'Full raw corpus: read, clean, deduplicate,\nthen count posts by community and month.',transform=ax.transAxes,fontsize=9.4,color='#526174',va='top')

ax=axs[2]; x=np.array([int(r['partitions']) for r in parts]); t=np.array([float(r['fit_s']) for r in parts]); best=int(np.argmin(t))
ax.plot(x,t,'o-',lw=2.6,ms=6,color=BLUE); ax.scatter(x[best],t[best],s=110,color=GREEN,zorder=4)
ax.axvline(x[best],color=GREEN,ls='--',lw=1,alpha=.6)
for i in [0,best,len(x)-1]:
    ax.annotate(f'{t[i]:.2f} s',(x[i],t[i]),xytext=(0,11),textcoords='offset points',ha='center',color=GREEN if i==best else NAVY,fontweight='bold' if i==best else 'normal',fontsize=10)
ax.set_xscale('log',base=2); ax.set_xticks(x,[str(v) for v in x]); ax.set_xlim(.7,370); ax.set_ylim(0,31)
ax.tick_params(axis='x',labelsize=9)
ax.set_ylabel('Logistic regression fit time (seconds)'); ax.set_xlabel('Partitions, with 16 CPU cores',labelpad=11)
ax.set_title('C  Tune the partition count',loc='left',pad=47,fontsize=15,fontweight='bold',color=NAVY)
ax.text(0,1.055,'16 partitions was fastest',transform=ax.transAxes,color=GREEN,fontsize=17,fontweight='bold')
ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
ax.text(0,-.24,'More partitions helped up to a point;\n256 partitions took 2.3× as long as 16.',transform=ax.transAxes,fontsize=9.4,color='#526174',va='top')

fig.text(.065,.10,'Measurement notes',fontsize=9,fontweight='bold',color='#526174')
fig.text(.065,.073,'A compares two workflows; Parquet preparation is excluded. B changes both local[k] and the configured shuffle partition count.',fontsize=8.8,color='#687688')
fig.text(.065,.048,'Most timings are medians of 3 runs; the 1-core timing is a single run. C times LR fitting on precomputed, warmed cached features; it is a timing benchmark, not model validation.',fontsize=8.8,color='#687688')
fig.text(.065,.023,'Source: executed nb00_spark_full_corpus_benchmarks.ipynb and spark_out/benchmarks/*.csv, Rivanna run exported 2026-12-04.',fontsize=8.5,color='#687688')
fig.savefig(OUT/'spark_performance_overview.png',dpi=180)
fig.savefig(OUT/'spark_performance_overview.pdf')
plt.close(fig)
print(OUT/'spark_performance_overview.png')
