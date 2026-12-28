"""Train/tune on development targets only and freeze all model choices."""
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from lightgbm import LGBMClassifier
from exointelligence.features import SCALAR_COLUMNS,physical_score
from exointelligence.evaluation import MonotoneCalibration,threshold_at_fpr
from exointelligence.neural import CandidateCNN,predict

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'benchmark.json').read_text())
MODELS=ROOT/'results/models'
MODELS.mkdir(parents=True,exist_ok=True)


def file_hash(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def at_precision(raw,y,target):
    raw,y=np.asarray(raw,dtype=float),np.asarray(y)
    candidates=[]
    for t in np.unique(raw):
        positive=raw>=t
        precision=y[positive].mean()
        recall=y[positive].sum()/y.sum()
        if precision>=target: candidates.append((recall,precision,float(t)))
    return max(candidates)[2] if candidates else None


def load_data(phase):
    frame=pd.read_csv(ROOT/'data'/f'{phase}_features.csv',dtype={'gaia':str})
    with np.load(ROOT/'data'/f'{phase}_views.npz',allow_pickle=False) as a:
        if not np.array_equal(frame.uid,a['uid']): raise ValueError('View identity mismatch')
        arrays=[a[k].copy() for k in ['global_views','local_views']]
    if frame.uid.duplicated().any() or frame.target_id.duplicated().any(): raise ValueError('Repeated target')
    if not np.array_equal(frame.binary_label,frame.label.isin(CFG['positive_labels'])): raise ValueError('Label mismatch')
    if not frame.label.isin(CFG['positive_labels']+CFG['negative_labels']).all(): raise ValueError('Unresolved label')
    if not all(r.fold in CFG['split_folds'][r.split] for r in frame.itertuples()): raise ValueError('Incorrect group')
    if phase=='development' and frame.split.eq('final').any(): raise ValueError('Final contamination')
    if phase=='final' and not frame.split.eq('final').all(): raise ValueError('Development contamination')
    return frame,arrays


def transformed_views(arrays,scales=None,train=None):
    views=[torch.tensor(a,dtype=torch.float32) for a in arrays]
    if scales is None:
        scales=[max(float(v[train,0][v[train,1].bool()].std()),1e-6) for v in views]
    for v,s in zip(views,scales): v[:,0]/=s
    return views,scales


def main():
    started=time.monotonic()
    frame,arrays=load_data('development')
    X=frame[SCALAR_COLUMNS]
    y=frame.binary_label.to_numpy(dtype=int)
    train,val,calib=[frame.split.eq(s).to_numpy() for s in ['train','validation','calibration']]
    for mask in [train,val,calib]:
        if y[mask].sum()<CFG['minimum_positive_by_development_split'] or (~y[mask].astype(bool)).sum()<100:
            raise ValueError('Insufficient independent development labels')
    population=pd.read_csv(ROOT/'data/eligible_target_population.csv')
    eligible=population[population.split.eq('train')]
    negative_fraction=CFG['training_negative_count']/sum(eligible.binary_label.eq(0))
    prevalence=float(y[train].sum()/(y[train].sum()+sum(y[train]==0)/negative_fraction))
    scores={'prevalence':np.full(len(y),prevalence),'physical':physical_score(frame)}
    tuning={}; choices={}
    for name,configs in [('logistic',[{'C':c} for c in CFG['tuning']['logistic_C']]),('lightgbm',CFG['tuning']['lightgbm'])]:
        best=-1; grid=[]
        for index,config in enumerate(configs):
            if name=='logistic':
                model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=config['C'],random_state=CFG['seed'],max_iter=1000))
            else:
                model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),LGBMClassifier(random_state=CFG['seed'],**{**CFG['lightgbm'],**config}))
            model.fit(X[train],y[train])
            raw=model.predict_proba(X)[:,1]
            ap=float(average_precision_score(y[val],raw[val]))
            grid.append({'config':config,'validation_AP':ap})
            if ap>best:
                best=ap;scores[name]=raw;choices[name]=config
                joblib.dump(model,MODELS/f'{name}.joblib')
        tuning[name]=grid
        print(name,choices[name],best,flush=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    transformer=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler()).fit(X[train])
    joblib.dump(transformer,MODELS/'neural_preprocessor.joblib')
    scalars=torch.tensor(transformer.transform(X),dtype=torch.float32)
    views,scales=transformed_views(arrays,train=train)
    ids=torch.tensor(np.flatnonzero(train));labels=torch.tensor(y,dtype=torch.float32)
    # Freeze validation selection over the three epoch checkpoints, three seed ensemble.
    for name,inputs in [('cnn',torch.empty((len(X),0))),('fusion',scalars)]:
        epochs=CFG['tuning']['cnn_epoch_candidates']
        ensemble={e:[] for e in epochs}
        for seed in CFG['neural_seeds']:
            torch.manual_seed(seed)
            model=CandidateCNN(inputs.shape[1])
            opt=torch.optim.AdamW(model.parameters(),lr=CFG['cnn']['learning_rate'],weight_decay=CFG['cnn']['weight_decay'])
            loss_fn=torch.nn.BCEWithLogitsLoss()
            for epoch in range(1,max(epochs)+1):
                model.train()
                for batch in ids[torch.randperm(len(ids))].split(CFG['cnn']['batch_size']):
                    opt.zero_grad();loss=loss_fn(model(views[0][batch],views[1][batch],inputs[batch]),labels[batch]);loss.backward();opt.step()
                if epoch in epochs:
                    logits=predict(model,*views,inputs)
                    ensemble[epoch].append(logits)
                    torch.save({'state_dict':model.state_dict(),'n_scalars':inputs.shape[1],'scales':scales,'seed':seed,'epoch':epoch},MODELS/f'{name}_{seed}_{epoch}.pt')
                    print(name,seed,epoch,'validation AP',average_precision_score(y[val],logits[val]),flush=True)
        grid=[{'epochs':e,'validation_AP':float(average_precision_score(y[val],np.mean(ensemble[e],axis=0)[val]))} for e in epochs]
        chosen=max(grid,key=lambda a:a['validation_AP'])['epochs']
        choices[name]={'epochs':chosen,'seeds':CFG['neural_seeds']}
        scores[name]=np.mean(ensemble[chosen],axis=0,dtype=np.float64)
        tuning[name]=grid
        print(name,'selected',chosen,flush=True)
    decisions={};out=[]
    for name,score in scores.items():
        score=np.asarray(score,dtype=np.float64)
        calibration=None if name=='prevalence' else MonotoneCalibration().fit(score[calib],y[calib])
        prob=score if calibration is None else calibration.predict(score)
        thresholds={'fpr05':threshold_at_fpr(score[val],y[val],.05),
                    'precision90':at_precision(score[val],y[val],.90),'precision95':at_precision(score[val],y[val],.95)}
        joblib.dump({'calibration':calibration,'thresholds':thresholds,'prevalence':prevalence},MODELS/f'{name}_calibration.joblib')
        decisions[name]={'thresholds':thresholds,'validation_AP':float(average_precision_score(y[val],score[val]))}
        d=frame[['uid','target_id','split','label','binary_label']].copy()
        d['model']=name;d['raw_score']=score;d['calibrated_probability']=prob
        out.append(d)
    pd.concat(out).to_csv(ROOT/'results/development_predictions.csv',index=False)
    (ROOT/'results/tuning.json').write_text(json.dumps(tuning,indent=2))
    receipt={'config_sha256':file_hash(ROOT/'benchmark.json'),'group_sha256':file_hash(ROOT/'data/frozen_groups.csv'),
             'development_features_sha256':file_hash(ROOT/'data/development_features.csv'),'development_views_sha256':file_hash(ROOT/'data/development_views.npz'),
             'model_sha256':{p.name:file_hash(p) for p in sorted(MODELS.iterdir()) if p.is_file()},
             'choices':choices,'decisions':decisions,'prevalence':prevalence,'training_sample_prevalence':float(y[train].mean()),
             'wall_seconds':time.monotonic()-started}
    (ROOT/'results/DEVELOPMENT_FREEZE.json').write_text(json.dumps(receipt,indent=2))
    print('Development frozen',receipt['wall_seconds'],'seconds',flush=True)


if __name__=='__main__': main()
