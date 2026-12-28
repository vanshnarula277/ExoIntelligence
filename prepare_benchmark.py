"""Resumable CPU feature generation from verified observations."""
import argparse
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from exointelligence.features import extract, SCALAR_COLUMNS

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'benchmark.json').read_text())
DATA=ROOT/'data'


def compute(task):
    row,phase=task
    folder=DATA/'measurements'/phase
    folder.mkdir(parents=True,exist_ok=True)
    cache=folder/(row['uid']+'.npz')
    identity=hashlib.sha256((str(row.get('sha256'))+'|'+str(row['tce_period'])+'|'+str(row['tce_duration'])+'|'+str(row['tce_time0bk'])+'|'+hashlib.sha256((ROOT/'benchmark.json').read_bytes()).hexdigest()+'|'+hashlib.sha256((ROOT/'exointelligence/features.py').read_bytes()).hexdigest()).encode()).hexdigest()
    if cache.exists():
        with np.load(cache,allow_pickle=False) as z:
            if str(z['identity'])==identity:
                return row['uid'],None
    try:
        if row['status']!='ok': raise ValueError('Acquisition failed: '+str(row.get('error','')))
        path=ROOT/row['path']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']: raise ValueError('Product SHA mismatch')
        s,g,l,meta=extract(path,int(row['target_id']),int(row['sector']),row['tce_period'],row['tce_duration'],row['tce_time0bk'],CFG)
        separation=SkyCoord(meta['ra']*u.deg,meta['dec']*u.deg).separation(SkyCoord(row['ra']*u.deg,row['dec']*u.deg)).arcsec
        if separation>CFG['alias_radius_arcsec']: raise ValueError(f'FITS/TIC coordinate disagreement ({separation:.2f} arcsec)')
        item={k:row[k] for k in ['uid','target_id','label','binary_label','fold','sector','split','sha256','gaia']}
        item.update(meta); item.update(s); item['coordinate_separation_arcsec']=float(separation)
        # Preserve the measured NaN diagnostics, with no imputation before split.
        tmp=cache.with_suffix('.partial.npz')
        np.savez_compressed(tmp,identity=identity,record=json.dumps(item,default=lambda value: value.item() if isinstance(value,np.generic) else str(value)),global_view=g,local_view=l)
        tmp.replace(cache)
        return row['uid'],None
    except Exception as e:
        return row['uid'],str(e)


def prepare(phase):
    if phase=='final' and not (ROOT/'results/DEVELOPMENT_FREEZE.json').exists(): raise ValueError('Final features are forbidden before freeze')
    rows=pd.read_csv(DATA/'frozen_groups.csv',dtype={'gaia':str})
    rows=rows[rows.split.eq('final') if phase=='final' else ~rows.split.eq('final')]
    receipts=pd.read_csv(DATA/f'{phase}_receipts.csv')
    rows=rows.merge(receipts.drop(columns=['target_id','split'],errors='ignore'),on='uid',validate='one_to_one')
    if rows.target_id.duplicated().any() or rows.uid.duplicated().any(): raise ValueError('Duplicate event/target')
    start=time.monotonic()
    outcomes=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for i,result in enumerate(pool.map(compute,[(row,phase) for row in rows.to_dict('records')]),1):
            outcomes.append(result)
            if i%100==0: print(f'Features {phase}: {i}/{len(rows)}',flush=True)
    error=dict(outcomes)
    records=[];gv=[];lv=[];failure=[]
    for row in rows.itertuples():
        if error[row.uid]:
            failure.append({'uid':row.uid,'split':row.split,'label':row.label,'reason':error[row.uid]})
            continue
        with np.load(DATA/'measurements'/phase/(row.uid+'.npz'),allow_pickle=False) as z:
            records.append(json.loads(str(z['record'])));gv.append(z['global_view']);lv.append(z['local_view'])
    data=pd.DataFrame(records)
    if data.empty: raise ValueError('No valid photometry')
    if data.sha256.duplicated().any(): raise ValueError('Repeated product bytes')
    if phase=='final':
        dev=pd.read_csv(DATA/'development_features.csv',dtype={'gaia':str})
        if set(data.target_id)&set(dev.target_id) or set(data.sha256)&set(dev.sha256):
            raise ValueError('Final overlap with development')
        # Metadata aliases were screened before acquisition; enforce observed coordinate agreement too.
        from scipy.spatial import cKDTree
        def xyz(frame):
            r,d=np.radians(frame.ra),np.radians(frame.dec)
            return np.column_stack([np.cos(d)*np.cos(r),np.cos(d)*np.sin(r),np.sin(d)])
        distance,_=cKDTree(xyz(dev)).query(xyz(data))
        near=distance<2*np.sin(np.radians(CFG['alias_radius_arcsec']/3600)/2)
        for row in data[near].itertuples():
            failure.append({'uid':row.uid,'split':row.split,'label':row.label,'reason':'FITS coordinates near development target'})
        data=data[~near].reset_index(drop=True);gv=np.asarray(gv)[~near];lv=np.asarray(lv)[~near]
    data.to_csv(DATA/f'{phase}_features.csv',index=False)
    np.savez_compressed(DATA/f'{phase}_views.npz',uid=data.uid.to_numpy(dtype=str),global_views=np.asarray(gv),local_views=np.asarray(lv))
    pd.DataFrame(failure,columns=['uid','split','label','reason']).to_csv(ROOT/'results'/f'{phase}_exclusions.csv',index=False)
    print(data.groupby(['split','binary_label']).size().unstack(fill_value=0))
    print(json.dumps({'phase':phase,'accepted':len(data),'excluded':len(failure),'wall_seconds':time.monotonic()-start}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['development','final'])
    prepare(p.parse_args().phase)
