"""Single evaluation of locked test population against frozen models."""
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score,precision_recall_curve
from exointelligence.features import SCALAR_COLUMNS,physical_score
from exointelligence.evaluation import metrics
from exointelligence.neural import CandidateCNN,predict
from fit_development import load_data,transformed_views,file_hash

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'benchmark.json').read_text())
MODELS=ROOT/'results/models'


def precision_point(y,score,p):
    precision,recall,_=precision_recall_curve(y,score)
    possible=recall[(precision>=p)&(recall>0)]
    return float(possible.max()) if len(possible) else None


def fixed_point(y,score,t):
    if t is None: return None
    pred=score>=t
    return {'threshold':t,'predicted_positive':int(pred.sum()),
            'precision':float(y[pred].mean()) if pred.any() else None,
            'recall':float(pred[y==1].mean()),'FPR':float(pred[y==0].mean())}


def subgroup_report(frame,score,prob):
    groupings={'original_label':frame.label,
               'period_days':pd.cut(frame.period_days,[0,2,5,np.inf],right=False,labels=['<2','2–<5','>=5']),
               'depth_ppm':pd.cut(frame.depth*1e6,[-np.inf,1000,5000,np.inf],right=False,labels=['<1000','1000–<5000','>=5000']),
               'transits':pd.cut(frame.observed_transits,[1,4,10,np.inf],right=False,labels=['2–3','4–9','>=10']),
               'crowdsap':pd.cut(frame.crowdsap,[-np.inf,.8,np.inf],right=False,labels=['<.8','>=.8']).astype(object).fillna('missing'),
               'sector':pd.cut(frame.sector,[0,17,34,51,67],labels=['1–17','18–34','35–51','52–67'])}
    results={}
    y=frame.binary_label.to_numpy()
    for name,groups in groupings.items():
        records=[]
        for g in groups.dropna().unique():
            m=groups.eq(g).to_numpy();v=y[m];p=prob[m]>=.5
            has_both=len(np.unique(v))==2
            records.append({'group':str(g),'n':len(v),'positive':int(v.sum()),'prevalence':float(v.mean()),
                            'AP':float(average_precision_score(v,score[m])) if has_both else None,
                            'ROC_AUC':float(roc_auc_score(v,score[m])) if has_both else None,
                            'recall':float(p[v==1].mean()) if v.sum() else None,
                            'FPR':float(p[v==0].mean()) if (v==0).sum() else None})
        results[name]=records
    return results


def bootstrap(y, scores, probabilities, thresholds, groups):
    rng=np.random.default_rng(CFG['seed'])
    blocks=[np.flatnonzero(groups==g) for g in np.unique(groups)]
    values={name:{k:[] for k in ['AP','ROC_AUC','FPR','recall','recall_at_precision90','recall_at_precision95']} for name in scores}
    invalid=0
    for _ in range(CFG['bootstrap_replicates']):
        ix=np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))]);v=y[ix]
        if len(np.unique(v))<2: invalid+=1;continue
        for name,raw in scores.items():
            d=values[name];s=raw[ix];p=probabilities[name][ix]>=.5
            d['AP'].append(average_precision_score(v,s));d['ROC_AUC'].append(roc_auc_score(v,s))
            d['FPR'].append(p[v==0].mean());d['recall'].append(p[v==1].mean())
            for k in ['90','95']:
                t=thresholds[name]['precision'+k]
                if t is not None:d['recall_at_precision'+k].append((s[v==1]>=t).mean())
    def interval(v): return np.percentile(v,[2.5,97.5]).tolist() if len(v) else None
    ci={name:{k:interval(v) for k,v in d.items()} for name,d in values.items()}
    differences={}
    for a,b in [('cnn','lightgbm'),('fusion','cnn')]:
        differences[f'{a} minus {b}']=interval(np.array(values[a]['AP'])-np.array(values[b]['AP']))
    return {'replicates':CFG['bootstrap_replicates'],'undefined':invalid,'intervals':ci,'paired_AP_difference_CI95':differences}


def main():
    start=time.monotonic()
    receipt=json.loads((ROOT/'results/DEVELOPMENT_FREEZE.json').read_text())
    for p,key in [('benchmark.json','config_sha256'),('data/frozen_groups.csv','group_sha256'),('data/development_features.csv','development_features_sha256'),('data/development_views.npz','development_views_sha256')]:
        if file_hash(ROOT/p)!=receipt[key]:raise ValueError('Frozen artifact mismatch: '+p)
    for name,h in receipt['model_sha256'].items():
        if file_hash(MODELS/name)!=h:raise ValueError('Frozen weight mismatch: '+name)
    frame,arrays=load_data('final')
    dev=pd.read_csv(ROOT/'data/development_features.csv')
    if set(dev.target_id)&set(frame.target_id):raise ValueError('Target overlap')
    y=frame.binary_label.to_numpy(dtype=int)
    if len(dev)+len(frame)<CFG['minimum_usable_total'] or y.sum()<CFG['minimum_final_positive'] or (y==0).sum()<CFG['minimum_final_negative']:
        raise ValueError('Insufficient accepted population; evaluation aborted before scoring')
    X=frame[SCALAR_COLUMNS]
    scores={'prevalence':np.full(len(X),receipt['prevalence']),'physical':physical_score(frame)}
    for name in ['logistic','lightgbm']:
        scores[name]=joblib.load(MODELS/f'{name}.joblib').predict_proba(X)[:,1]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    diagnostic=torch.tensor(joblib.load(MODELS/'neural_preprocessor.joblib').transform(X),dtype=torch.float32)
    seed_results={};seed_rows=[]
    for name in ['cnn','fusion']:
        chosen=receipt['choices'][name]['epochs'];all_scores=[]
        for seed in CFG['neural_seeds']:
            saved=torch.load(MODELS/f'{name}_{seed}_{chosen}.pt',weights_only=True,map_location='cpu')
            views,_=transformed_views(arrays,scales=saved['scales'])
            model=CandidateCNN(saved['n_scalars']);model.load_state_dict(saved['state_dict'])
            s=predict(model,*views,diagnostic if saved['n_scalars'] else torch.empty(len(X),0))
            all_scores.append(s)
            seed_results[f'{name}_{seed}']=float(average_precision_score(y,s))
            d=frame[['uid','target_id','binary_label']].copy();d['model']=name;d['seed']=seed;d['raw_score']=s;seed_rows.append(d)
        scores[name]=np.mean(all_scores,axis=0,dtype=np.float64)
    report={};probs={};thresholds={};rows=[]
    for name,s in scores.items():
        s=np.asarray(s,dtype=np.float64);scores[name]=s
        calibration=joblib.load(MODELS/f'{name}_calibration.joblib');ts=calibration['thresholds']
        p=s if calibration['calibration'] is None else calibration['calibration'].predict(s);probs[name]=p;thresholds[name]=ts
        result=metrics(y,s,p,ts['fpr05'])
        result.update(precision90_fixed=fixed_point(y,s,ts['precision90']),precision95_fixed=fixed_point(y,s,ts['precision95']),
                      test_curve_recall_at_precision90=precision_point(y,s,.90),test_curve_recall_at_precision95=precision_point(y,s,.95),
                      subgroups=subgroup_report(frame,s,p))
        report[name]=result
        d=frame[['uid','target_id','label','binary_label','sector','period_days','duration_hours','depth','observed_transits','crowdsap']].copy()
        d['model']=name;d['raw_score']=s;d['calibrated_probability']=p
        for k,t in ts.items():d['threshold_'+k]=t
        rows.append(d)
    pd.concat(rows).to_csv(ROOT/'results/final_predictions.csv',index=False)
    pd.concat(seed_rows).to_csv(ROOT/'results/final_neural_seed_predictions.csv',index=False)
    uncertainty=bootstrap(y,scores,probs,thresholds,frame.target_id.to_numpy())
    output={'test_n':len(y),'positive':int(y.sum()),'prevalence':float(y.mean()),'development_n':len(dev),
            'metrics':report,'uncertainty':uncertainty,'neural_seed_AP':seed_results,'wall_seconds':time.monotonic()-start}
    (ROOT/'results/final_metrics.json').write_text(json.dumps(output,indent=2))
    print(json.dumps({n:{k:round(v[k],4) for k in ['AP','ROC_AUC','F1','brier']} for n,v in report.items()},indent=2))
    print('Final evaluation complete, wall time',output['wall_seconds'])


if __name__=='__main__': main()
