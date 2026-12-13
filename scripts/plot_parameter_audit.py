"""Render a two-panel parameter-count visualization from the audited CSV."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
with (ROOT/'results/parameter_audit.csv').open() as f:
    data = {r['component']:r for r in csv.DictReader(f)}
def value(k,v): return int(data[k][v])
variants=['baseline','innovation']; labels=['DOSE V0','V2.7']; colors=['#334155','#087f8c']
fig, axes = plt.subplots(1,2,figsize=(11.6,4.1),gridspec_kw={'width_ratios':[1,1.25]})
ax=axes[0]; vals=[value('conditioning_total',v) for v in variants]; bars=ax.barh(labels,vals,color=colors,height=.48);ax.invert_yaxis();ax.set_xscale('log');ax.set_xlim(3000,3000000);ax.bar_label(bars,labels=[f'{x:,}' for x in vals],padding=4);ax.set_xlabel('Conditioning parameters (log scale)');ax.set_title('A  |  171.05× conditioning compression',loc='left',fontweight='bold',fontsize=11)
ax=axes[1]; backbone=[value('nonconditioning_total',v)/1e6 for v in variants];cond=[value('conditioning_total',v)/1e6 for v in variants];ax.barh(labels,backbone,height=.48,color='#64748b',label='Other layers');ax.barh(labels,cond,left=backbone,height=.48,color='#e2943c',label='Conditioning');ax.invert_yaxis();ax.set_xlim(0,2.7);ax.set_xlabel('All registered parameters (millions)');ax.set_title('B  |  56.56% full-model reduction',loc='left',fontweight='bold',fontsize=11);ax.legend(loc='lower right',frameon=False,fontsize=9)
for i,v in enumerate(variants):ax.text(value('registered_total',v)/1e6+.04,i,f"{value('registered_total',v)/1e6:.3f}M",va='center',fontsize=10)
for a in axes:
    a.spines[['top','right','left']].set_visible(False);a.spines['bottom'].set_color('#cbd5e1');a.grid(axis='x',alpha=.18);a.set_axisbelow(True);a.tick_params(axis='y',length=0)
fig.suptitle('Exact registered-parameter audit',x=.055,ha='left',fontsize=16,fontweight='bold',color='#25364a');fig.tight_layout(rect=[0,0,1,.89]);fig.savefig(ROOT/'assets/conditioning_audit.png',dpi=180,bbox_inches='tight')
