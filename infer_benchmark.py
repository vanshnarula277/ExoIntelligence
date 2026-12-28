"""Vetting inference for a new real SPOC product and upstream TCE ephemeris."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from exointelligence.features import SCALAR_COLUMNS,extract,physical_score
from exointelligence.neural import CandidateCNN,predict

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits',type=Path);parser.add_argument('--target',type=int,required=True)
    parser.add_argument('--sector',type=int,required=True);parser.add_argument('--period-days',type=float,required=True)
    parser.add_argument('--duration-days',type=float,required=True);parser.add_argument('--epoch-btjd',type=float,required=True)
    parser.add_argument('--model',choices=['prevalence','physical','logistic','lightgbm','cnn','fusion'],required=True)
    args=parser.parse_args()
    receipt=json.loads((ROOT/'results/DEVELOPMENT_FREEZE.json').read_text())
    config=(ROOT/'benchmark.json').read_bytes()
    if hashlib.sha256(config).hexdigest()!=receipt['config_sha256']:raise ValueError('Frozen configuration mismatch')
    models=ROOT/'results/models'
    def verified(name):
        p=models/name
        if hashlib.sha256(p.read_bytes()).hexdigest()!=receipt['model_sha256'][name]:
            raise ValueError('Frozen model identity mismatch: '+name)
        return p
    scalar,g,l,_=extract(args.fits,args.target,args.sector,args.period_days,args.duration_days,args.epoch_btjd,json.loads(config))
    x=pd.DataFrame([scalar],columns=SCALAR_COLUMNS)
    c=joblib.load(verified(f'{args.model}_calibration.joblib'))
    if args.model=='prevalence':raw=np.array([c['prevalence']])
    elif args.model=='physical':raw=physical_score(x)
    elif args.model in ['logistic','lightgbm']:
        raw=joblib.load(verified(f'{args.model}.joblib')).predict_proba(x)[:,1]
    else:
        scalars=torch.tensor(joblib.load(verified('neural_preprocessor.joblib')).transform(x),dtype=torch.float32) if args.model=='fusion' else torch.empty(1,0)
        choice=receipt['choices'][args.model];scores=[]
        for seed in choice['seeds']:
            state=torch.load(verified(f"{args.model}_{seed}_{choice['epochs']}.pt"),weights_only=True,map_location='cpu')
            model=CandidateCNN(state['n_scalars']);model.load_state_dict(state['state_dict'])
            views=[torch.tensor(v[None],dtype=torch.float32) for v in (g,l)]
            for v,s in zip(views,state['scales']):v[:,0]/=s
            scores.append(predict(model,*views,scalars))
        raw=np.mean(scores,axis=0,dtype=np.float64)
    raw=np.asarray(raw,dtype=np.float64)
    prob=raw if c['calibration'] is None else c['calibration'].predict(raw)
    print(json.dumps({'target_id':args.target,'model':args.model,'raw_score':float(raw[0]),'calibrated_conditional_probability':float(prob[0]),'decision_05':int(prob[0]>=.5),
                      'fixed_operating_decisions':{k:(int(raw[0]>=v) if v is not None else None) for k,v in c['thresholds'].items()}},indent=2))


if __name__=='__main__': main()
