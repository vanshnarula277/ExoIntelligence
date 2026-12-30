"""Rerun original vs event-specific scaling, holding architecture and search fixed."""
import json
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score as ap
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from lightgbm import LGBMClassifier
from fit_development import ROOT, CFG, load_data, transformed_views, file_hash
from exointelligence.features import SCALAR_COLUMNS
from exointelligence.evaluation import MonotoneCalibration
from exointelligence.scaling import scale_views
from exointelligence.neural import CandidateCNN, predict

WORK = ROOT/'work_followup'
OUT = ROOT/'results/followup'


def view_features(views):
    return np.concatenate([a[:,0] for a in views], axis=1)


def train():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    frame, arrays = load_data('development')
    train, val, cal = [frame.split.eq(k).to_numpy() for k in ['train','validation','calibration']]
    y = frame.binary_label.to_numpy(int)
    X = frame[SCALAR_COLUMNS]
    scaler = make_pipeline(SimpleImputer(strategy='median',add_indicator=True,
                           keep_empty_features=True),StandardScaler()).fit(X[train])
    joblib.dump(scaler,WORK/'scaler.joblib')
    scalars = torch.tensor(scaler.transform(X),dtype=torch.float32)
    old, scales = transformed_views(arrays,train=train)
    fixed, _ = scale_views(arrays,frame.depth)
    files = ['benchmark.json','train_repair.py','fit_development.py','data/development_features.csv',
             'data/development_views.npz','exointelligence/scaling.py','exointelligence/features.py',
             'exointelligence/neural.py','exointelligence/evaluation.py']
    receipt = dict(sources={p:file_hash(ROOT/p) for p in files},scales=scales,
                   median_depth=float(frame.depth[train].abs().median()),models={},
                   seeds=CFG['neural_seeds'],largest_share=[])
    for a in arrays:
        energy = np.square(a[train,0].astype(float)).sum(axis=1)
        receipt['largest_share'].append(float(energy.max()/energy.sum()))
    validation = pd.DataFrame({'uid':frame.uid[val],'y':y[val]})
    def freeze(name,score,choice,grid):
        obj = MonotoneCalibration().fit(score[cal],y[cal])
        joblib.dump(obj,WORK/(name+'_cal.joblib'))
        validation[name] = score[val]
        receipt['models'][name] = dict(choice=choice,grid=grid,validation_AP=float(ap(y[val],score[val])))
        print(name,choice,receipt['models'][name]['validation_AP'],flush=True)
    for name,features in [('lightgbm',X),('view_tree',view_features(fixed))]:
        candidates,grid = [],[]
        for config in CFG['tuning']['lightgbm']:
            model = make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),
                       LGBMClassifier(random_state=CFG['seed'],**{**CFG['lightgbm'],**config}))
            model.fit(features[train],y[train])
            score = model.predict_proba(features)[:,1]
            grid.append(float(ap(y[val],score[val])))
            candidates.append((model,score))
        idx = int(np.argmax(grid))
        model,score = candidates[idx]
        joblib.dump(model,WORK/(name+'.joblib'))
        freeze(name,score,idx,grid)
    epochs = CFG['tuning']['cnn_epoch_candidates']
    ids = torch.tensor(np.flatnonzero(train))
    labels = torch.tensor(y,dtype=torch.float32)
    for tag,views in [('old',old),('depth',list(map(torch.from_numpy,fixed)))]:
        for kind,inputs in [('cnn',torch.empty((len(frame),0))),('fusion',scalars)]:
            name = tag+'_'+kind
            preds = {e:[] for e in epochs}
            for seed in CFG['neural_seeds']:
                torch.manual_seed(seed)
                model = CandidateCNN(inputs.shape[1])
                opt = torch.optim.AdamW(model.parameters(),lr=CFG['cnn']['learning_rate'],
                                        weight_decay=CFG['cnn']['weight_decay'])
                for epoch in range(1,max(epochs)+1):
                    model.train()
                    for batch in ids[torch.randperm(len(ids))].split(CFG['cnn']['batch_size']):
                        opt.zero_grad()
                        logits = model(views[0][batch],views[1][batch],inputs[batch])
                        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits,labels[batch])
                        loss.backward()
                        opt.step()
                    if epoch in epochs:
                        preds[epoch].append(predict(model,*views,inputs))
                        torch.save(model.state_dict(),WORK/f'{name}_{seed}_{epoch}.pt')
                print(name,seed,'complete',flush=True)
            scores = {e:np.mean(preds[e],axis=0,dtype=np.float64) for e in epochs}
            grid = {e:float(ap(y[val],s[val])) for e,s in scores.items()}
            chosen = max(grid,key=grid.get)
            freeze(name,scores[chosen],chosen,grid)
            if kind=='cnn':
                freeze(name+'_12',scores[12],12,grid)
    validation.to_csv(OUT/'validation.csv',index=False)
    receipt['weights'] = {p.name:file_hash(p) for p in sorted(WORK.iterdir()) if p.is_file()}
    (OUT/'training.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    train()
