"""Apply the development choices to the fixed fold 8 cohort."""
import json
import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score,brier_score_loss
from train_repair import WORK, OUT, ROOT, SCALAR_COLUMNS, CandidateCNN, predict, view_features
from train_repair import file_hash, transformed_views, scale_views
from check_followup import cohort, summarize, NAMES


def main():
    torch.set_num_threads(1)
    meta = json.loads((OUT/'training.json').read_text())
    for location,key in [(ROOT,'sources'),(WORK,'weights')]:
        for filename,hashval in meta[key].items():
            if file_hash(location/filename)!=hashval:
                raise ValueError('Changed file '+filename)
    d,arrays = cohort()
    X = d[SCALAR_COLUMNS]
    scalars = torch.tensor(joblib.load(WORK/'scaler.joblib').transform(X),dtype=torch.float32)
    old,_ = transformed_views(arrays,scales=meta['scales'])
    fixed,_ = scale_views(arrays,d.depth)
    views = dict(old=old,depth=list(map(torch.from_numpy,fixed)))
    result = d[['uid','target_id','binary_label']].copy()
    for name in NAMES:
        if name in ('lightgbm','view_tree'):
            model = joblib.load(WORK/(name+'.joblib'))
            score = model.predict_proba(X if name=='lightgbm' else view_features(fixed))[:,1]
        else:
            base = name.removesuffix('_12')
            tag,kind = base.split('_')
            inp = scalars if kind=='fusion' else torch.empty((len(d),0))
            epoch = meta['models'][name]['choice']
            model = CandidateCNN(inp.shape[1])
            predictions = []
            for seed in meta['seeds']:
                model.load_state_dict(torch.load(WORK/f'{base}_{seed}_{epoch}.pt',weights_only=True))
                predictions.append(predict(model,*views[tag],inp))
            score = np.mean(predictions,axis=0,dtype=np.float64)
        result[name] = score
        result[name+'_prob'] = joblib.load(WORK/(name+'_cal.joblib')).predict(score)
    metrics = summarize(result)
    y = result.binary_label
    for name,row in metrics['models'].items():
        s,p = result[name],result[name+'_prob']
        check = [average_precision_score(y,s),roc_auc_score(y,s),f1_score(y,p>=.5),brier_score_loss(y,p)]
        np.testing.assert_allclose(check,[row[k] for k in ('AP','auc','F1','brier')],atol=1e-12,rtol=0)
    result.to_csv(OUT/'scores.csv',index=False)
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics))


if __name__=='__main__':
    main()
