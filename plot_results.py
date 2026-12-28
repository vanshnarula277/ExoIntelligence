"""Generate publication-style diagnostic plots from final predictions."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve,roc_curve

ROOT=Path(__file__).resolve().parent
PLOTS=ROOT/'results/plots'
PLOTS.mkdir(parents=True,exist_ok=True)


def main():
    d=pd.read_csv(ROOT/'results/final_predictions.csv',float_precision='round_trip')
    r=json.loads((ROOT/'results/final_metrics.json').read_text())
    colors={'prevalence':'#778899','physical':'#8a6d3b','logistic':'#3973ac','lightgbm':'#23964b','cnn':'#984ea3','fusion':'#e58228'}
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for name,g in d.groupby('model',sort=False):
        y=g.binary_label;x=g.raw_score;v=r['metrics'][name]
        p,recall,_=precision_recall_curve(y,x);fpr,tpr,_=roc_curve(y,x)
        axes[0].step(recall,p,where='post',label=f'{name} ({v["AP"]:.3f})',color=colors[name])
        axes[1].plot(fpr,tpr,label=f'{name} ({v["ROC_AUC"]:.3f})',color=colors[name])
    axes[0].axhline(r['prevalence'],ls='--',color='gray',lw=1)
    axes[0].set(xlabel='Recall',ylabel='Precision',title=f'Final target cohort (n={r["test_n"]})',xlim=(0,1),ylim=(0,1.02))
    axes[1].plot([0,1],[0,1],'--',color='gray',lw=1)
    axes[1].set(xlabel='False-positive rate',ylabel='True-positive rate',title='ROC curves',xlim=(0,1),ylim=(0,1.02))
    for ax in axes:ax.legend(fontsize=8,loc='lower left' if ax==axes[0] else 'lower right');ax.grid(alpha=.15)
    fig.savefig(PLOTS/'precision_recall_roc.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    names=list(r['metrics'])
    for i,name in enumerate(names):
        point=r['metrics'][name]['AP'];lo,hi=r['uncertainty']['intervals'][name]['AP']
        ax.errorbar(point,i,xerr=[[max(0,point-lo)],[max(0,hi-point)]],fmt='o',color=colors[name],capsize=4)
    ax.axvline(r['prevalence'],ls='--',color='gray',label='Final prevalence')
    ax.set(yticks=np.arange(len(names)),yticklabels=names,xlabel='Average precision (95% target-bootstrap interval)',xlim=(0,1.02))
    ax.invert_yaxis();ax.legend();ax.grid(axis='x',alpha=.2)
    fig.savefig(PLOTS/'average_precision_intervals.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.5,5),layout='constrained')
    ax.plot([0,1],[0,1],'--',color='gray')
    for name,m in r['metrics'].items():
        bins=m['reliability'];ax.plot([b['mean_probability'] for b in bins],[b['positive_fraction'] for b in bins],
                                    'o-',label=f'{name} ({m["brier"]:.3f})',color=colors[name])
    ax.set(xlabel='Mean calibrated probability',ylabel='Observed positive fraction',title='Calibration (Brier score in legend)',xlim=(0,1),ylim=(0,1))
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.savefig(PLOTS/'calibration.png',dpi=200);plt.close(fig)


if __name__=='__main__':main()
