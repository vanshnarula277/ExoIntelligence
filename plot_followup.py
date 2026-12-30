from pathlib import Path
import json
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent/'results/followup'
metrics = json.loads((folder/'metrics.json').read_text())
fig,ax = plt.subplots(figsize=(9.3,4.55))
labels = {'lightgbm':'Diagnostics · LightGBM','view_tree':'Scaled flux · LightGBM',
          'depth_fusion':'Scaled CNN + diagnostics','depth_cnn':'Scaled CNN',
          'old_fusion':'Original CNN + diagnostics','old_cnn':'Original CNN'}
for i,(k,label) in enumerate(labels.items()):
    r = metrics['models'][k]
    c = '#08746c' if k.startswith('depth') else '#8994a1' if k.startswith('old') else '#25496b'
    lo,hi = r['ci']
    ax.plot([lo,hi],[i,i],color=c,lw=2.5,solid_capstyle='round')
    ax.scatter(r['AP'],i,c=c,s=75,zorder=3,edgecolor='white')
    ax.text(1.01,i,f"{r['AP']:.3f}",va='center',weight='bold',color=c)
ax.set_yticks(range(len(labels)),labels.values())
ax.set_xlim(0,1)
ax.set_ylim(len(labels)-.45,-.55)
ax.axvline(metrics['positive']/metrics['targets'],ls=':',color='#b25118')
ax.set_xlabel('Average precision')
ax.grid(axis='x',color='#e6e9ef')
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=7)
fig.text(.035,.914,'Ranking TESS candidates on fold 8',fontsize=17,weight='bold',color='#173552')
fig.text(.035,.846,'819 targets, 49 positives. Lines show 95% bootstrap intervals. Dotted line marks prevalence.',fontsize=10)
fig.subplots_adjust(left=.305,right=.905,top=.80,bottom=.16)
fig.savefig(folder/'fold8.png',dpi=170)
