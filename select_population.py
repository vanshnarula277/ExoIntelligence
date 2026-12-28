"""Freeze a label-independent representative per TIC, then enrich training only."""
import hashlib
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'benchmark.json').read_text())


def main():
    p=ROOT/'data/labeled_tces.csv'
    assert hashlib.md5(p.read_bytes()).hexdigest()==CFG['catalog_md5']
    source=pd.read_csv(p)
    assert not source.uid.duplicated().any()
    assert source.groupby('target_id').fold.nunique().max()==1
    pilot=pd.read_csv(ROOT/'data/pilot_excluded.csv')
    data=source[~source.target_id.isin(pilot.target_id)].copy()
    data['sector']=pd.to_numeric(data.uid.str.extract(r'-S(\d+)$')[0],errors='coerce')
    data=data[data.sector.isin(CFG['sectors']) & data.tce_period.between(CFG['min_period_days'],CFG['max_period_days']) &
              data.tce_duration.gt(0)&data.tce_duration.lt(data.tce_period)&data.tce_time0bk.notna()]
    data=data[data.label.isin(CFG['positive_labels']+CFG['negative_labels'])]
    # One randomly chosen eligible event per physical catalog target; choice does not use label.
    data=data.sort_values('uid').sample(frac=1,random_state=CFG['seed']).drop_duplicates('target_id')
    data['binary_label']=data.label.isin(CFG['positive_labels']).astype(int)
    data['split']=data.fold.map({f:s for s,folds in CFG['split_folds'].items() for f in folds})
    data=data.dropna(subset=['split'])
    columns=['uid','target_id','tce_plnt_num','label','binary_label','fold','sector','tce_period','tce_duration','tce_time0bk','split']
    data=data[columns].sort_values('uid')
    data.to_csv(ROOT/'data/eligible_target_population.csv',index=False)
    train=data[data.split.eq('train')]
    neg=train[train.binary_label.eq(0)].sample(n=CFG['training_negative_count'],random_state=CFG['seed'])
    selected=pd.concat([train[train.binary_label.eq(1)],neg,data[~data.split.eq('train')]]).sort_values(['split','uid'])
    assert not selected.target_id.duplicated().any()
    assert not set(selected.target_id)&set(pilot.target_id)
    selected.to_csv(ROOT/'data/frozen_selection.csv',index=False)
    counts=selected.groupby(['split','binary_label']).size().unstack(fill_value=0)
    print(counts)
    print('selected:',len(selected),'sectors:',selected.sector.nunique())
    print('training negative sampling fraction:',len(neg)/sum(train.binary_label.eq(0)))


if __name__=='__main__':
    main()
