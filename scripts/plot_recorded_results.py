from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
b=pd.read_csv(ROOT/'results/baseline/metric_summary.csv').set_index('metric')
v=pd.read_csv(ROOT/'results/innovation/metric_summary.csv').set_index('metric')
joined=pd.DataFrame({'noisy':b.noisy,'baseline':b.enhanced,'innovation':v.enhanced,'innovation_minus_baseline':(v.enhanced-b.enhanced).round(4),'pairs':v.pairs})
joined.to_csv(ROOT/'results/recorded_comparison.csv')
fig,axes=plt.subplots(1,3,figsize=(13.4,3.6),gridspec_kw={'width_ratios':[1,1.65,1.35]})
fig.patch.set_facecolor('white')
navy='#263D52'; teal='#16847F'; muted='#66788B'
ax=axes[0]; vals=[2.308932,1.002948]; bars=ax.bar(['V0','V2.7'],vals,color=[navy,teal],width=.6)
ax.bar_label(bars,labels=['2.309 M','1.003 M'],padding=4,fontsize=10);ax.set_ylim(0,2.75);ax.set_title('A  |  Model size',loc='left',fontweight='bold');ax.set_ylabel('Registered parameters (M)');ax.text(.5,.82,'−56.56%',transform=ax.transAxes,color=teal,ha='center',fontweight='bold')
ax=axes[1]
for tag,label,color in [('baseline','V0',navy),('innovation','V2.7',teal)]:
 h=pd.read_csv(ROOT/f'results/{tag}/training_history_rounded.csv');ax.plot(h.step/1000,h.val_loss,label=label,color=color,lw=1.8)
ax.set_title('B  |  Validation L1',loc='left',fontweight='bold');ax.set_xlabel('Optimizer updates (thousands)');ax.set_ylabel('L1 loss');ax.legend(frameon=False);ax.set_yscale('log')
ax=axes[2]; rel=100*(v.enhanced-b.enhanced)/b.enhanced; y=np.arange(len(rel)); ax.barh(y,rel,color=[teal if x>=0 else '#B66B55' for x in rel]);ax.axvline(0,color='#8A98A6',lw=.8);ax.set_yticks(y,rel.index);ax.invert_yaxis();ax.set_title('C  |  Relative metric change',loc='left',fontweight='bold');ax.set_xlabel('V2.7 vs V0 (%)');ax.set_xlim(-.6,.85)
for a in axes:
 a.spines[['top','right']].set_visible(False);a.spines[['left','bottom']].set_color('#B8C4CD');a.tick_params(labelsize=9);a.grid(alpha=.15,axis='y');a.set_axisbelow(True)
fig.suptitle('VoiceBank–DEMAND  •  Recorded single-seed experiments',x=.02,ha='left',fontsize=15,fontweight='bold',color=navy)
fig.tight_layout(rect=[0,0,1,.89]); (ROOT/'assets').mkdir(exist_ok=True);fig.savefig(ROOT/'assets/recorded_comparison.png',dpi=180,bbox_inches='tight')
