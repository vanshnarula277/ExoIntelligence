"""Recalculate ranking and paired intervals from exported predictions (NumPy and pandas)."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results/followup'
NAMES = ['old_cnn','depth_cnn','old_fusion','depth_fusion','lightgbm','view_tree',
         'old_cnn_12','depth_cnn_12']
PAIRS = [('depth_cnn','old_cnn'),('depth_cnn_12','old_cnn_12'),
         ('depth_fusion','depth_cnn'),('old_fusion','old_cnn'),
         ('view_tree','lightgbm'),('depth_fusion','lightgbm')]


def weighted_ap(y, score, weights):
    order = np.argsort(-score,kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(score[order])),len(score)-1]
    hits = np.cumsum(weights[:,order]*y[order],axis=1)[:,ends]
    size = np.cumsum(weights[:,order],axis=1)[:,ends]
    precision = hits / np.maximum(size,1)
    return (np.diff(hits,prepend=0,axis=1)*precision).sum(1)/hits[:,-1]


def summarize(frame):
    if frame.uid.duplicated().any() or frame.target_id.duplicated().any():
        raise ValueError('Duplicate predictions')
    y = frame.binary_label.to_numpy(int)
    if set(y)!={0,1}:
        raise ValueError('Both classes required')
    rng = np.random.default_rng(42)
    weights = np.ones((2001,len(y)),dtype=np.int32)
    for label in (0,1):
        idx = np.flatnonzero(y==label)
        weights[1:,idx] = rng.multinomial(len(idx),np.full(len(idx),1./len(idx)),size=2000)
    draws, values, contrasts = {}, {}, {}
    def interval(x):
        return np.percentile(x[1:],[2.5,97.5]).tolist()
    for name in NAMES:
        s = frame[name].to_numpy(float)
        p = frame[name+'_prob'].to_numpy(float)
        if not np.isfinite(s).all() or not ((p>=0)&(p<=1)).all():
            raise ValueError('Invalid predictions')
        draws[name] = weighted_ap(y,s,weights)
        pairs = s[y==1,None]-s[y==0][None,:]
        tp = int((p[y==1]>=.5).sum())
        fp = int((p[y==0]>=.5).sum())
        fn = int(y.sum())-tp
        values[name] = dict(AP=float(draws[name][0]),ci=interval(draws[name]),
            auc=float((pairs>0).mean()+.5*(pairs==0).mean()),brier=float(np.mean((p-y)**2)),
            precision=tp/max(1,tp+fp),recall=tp/(tp+fn),F1=2*tp/(2*tp+fp+fn),
            tp=tp,fp=fp,fn=fn,tn=len(y)-tp-fp-fn)
    for a,b in PAIRS:
        delta = draws[a]-draws[b]
        contrasts[a+' minus '+b] = dict(difference=float(delta[0]),ci=interval(delta))
    return dict(targets=len(y),positive=int(y.sum()),models=values,contrasts=contrasts)


def cohort():
    d = pd.read_csv(OUT/'features.csv',dtype={'gaia':str})
    chosen = pd.read_csv(OUT/'selection.csv',dtype={'gaia':str,'twomass':str})
    if not chosen.fold.eq(8).all() or not d.fold.eq(8).all() or chosen.target_id.duplicated().any():
        raise ValueError('Unexpected fold or duplicate')
    exclusions = pd.read_csv(OUT/'exclusions.csv')
    accepted = chosen[chosen.alias_exclusion.isna()]
    products = pd.read_csv(OUT/'products.csv')
    if (len(chosen),len(accepted),len(products),len(d),len(exclusions),d.binary_label.sum())!=(840,836,836,819,17,49):
        raise ValueError('Changed population')
    if set(accepted.uid)!=set(d.uid)|set(exclusions.uid) or set(d.uid)&set(exclusions.uid):
        raise ValueError('Incomplete target accounting')
    if set(accepted.uid)!=set(products.uid) or not products[products.status=='ok'].sha256.is_unique:
        raise ValueError('Product accounting error')
    np.testing.assert_array_equal(products.set_index('uid').loc[d.uid,'sha256'],d.sha256)
    for col in ['binary_label','target_id','label']:
        np.testing.assert_array_equal(accepted.set_index('uid').loc[d.uid,col],d[col])
    for old in ['pilot_excluded','development_features','final_features']:
        earlier = pd.read_csv(ROOT/f'data/{old}.csv')
        for col in ['target_id','uid','sha256']:
            if col in earlier and set(d[col])&set(earlier[col]):
                raise ValueError('Earlier '+col+' repeated')
    old = pd.read_csv(ROOT/'data/tic_metadata.csv',dtype={'gaia':str,'twomass':str})
    for col in ['gaia','twomass']:
        ids = accepted[col].dropna()
        if ids.duplicated().any() or set(ids)&set(old[col].dropna()):
            raise ValueError('Alias overlap in '+col)
    with np.load(OUT/'views.npz',allow_pickle=False) as views:
        np.testing.assert_array_equal(d.uid,views['uid'])
        return d,[views[k] for k in ['global_views','local_views']]


def verify():
    rec = json.loads((OUT/'training.json').read_text())
    for name,expected in rec['sources'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Changed training source '+name)
    v = pd.read_csv(OUT/'validation.csv',float_precision='round_trip')
    dev = pd.read_csv(ROOT/'data/development_features.csv')
    np.testing.assert_array_equal(dev.loc[dev.split=='validation','uid'],v.uid)
    np.testing.assert_array_equal(dev.loc[dev.split=='validation','binary_label'],v.y)
    for name in NAMES:
        value = weighted_ap(v.y.to_numpy(),v[name].to_numpy(),np.ones((1,len(v))))[0]
        np.testing.assert_allclose(rec['models'][name]['validation_AP'],value,atol=1e-12,rtol=0)
    d,_ = cohort()
    frame = pd.read_csv(OUT/'scores.csv',float_precision='round_trip')
    for k in ['uid','target_id','binary_label']:
        np.testing.assert_array_equal(d[k],frame[k])
    actual = summarize(frame)
    expected = json.loads((OUT/'metrics.json').read_text())
    if actual!=expected:
        for category in ['models','contrasts']:
            for name,row in actual[category].items():
                for k,value in row.items():
                    np.testing.assert_allclose(value,expected[category][name][k],atol=1e-11,rtol=0)
        if any(actual[k]!=expected[k] for k in ['targets','positive']):
            raise ValueError('Changed counts')
    print('Verified cohort, validation scores, metrics and paired intervals')
    for k,row in actual['models'].items():
        print(k,round(row['AP'],5),round(row['auc'],5),row['tp'],row['fp'])
    print(json.dumps(actual['contrasts'],indent=2))


if __name__=='__main__':
    verify()
