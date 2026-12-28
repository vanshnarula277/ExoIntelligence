"""Resolve catalog identities and freeze target groups before photometry."""
import concurrent.futures
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'benchmark.json').read_text())
TAP="https://mast.stsci.edu/api/v0/invoke"
COLUMNS=["id","gaia","ra","dec","pmra","pmdec","objtype","version","twomass","disposition","duplicate_id"]


def catalog_batch(task):
    number, ids=task
    path=ROOT/'data/tic_filtered_batches'/f'{number:04}.csv'
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        return pd.read_csv(path,dtype={'gaia':str})
    query={'service':'Mast.Catalogs.Filtered.Tic','params':{'columns':'*','filters':[{'paramName':'ID','values':list(map(str,ids))}]},'format':'json','pagesize':1000,'page':1}
    for attempt in range(4):
        try:
            r=requests.post(TAP,data={'request':json.dumps(query)},timeout=(15,45))
            r.raise_for_status()
            payload=r.json()
            if payload.get('status')!='COMPLETE': raise ValueError('Incomplete TIC response')
            d=pd.DataFrame(payload['data']);d.columns=d.columns.str.lower()
            d=d[COLUMNS].copy()
            d['gaia']=d.gaia.fillna('').astype(str)
            if not set(COLUMNS)<=set(d.columns) or not set(d.id)<=set(ids):
                raise ValueError("Invalid TIC response")
            d.to_csv(path,index=False)
            print(f"TIC batch {number}: {len(d)}/{len(ids)}",flush=True)
            return d
        except Exception as e:
            if attempt==3: raise
            time.sleep(2**attempt*2)


def main():
    selected=pd.read_csv(ROOT/'data/frozen_selection.csv')
    pilot=pd.read_csv(ROOT/'data/pilot_excluded.csv')
    ids=sorted(set(selected.target_id)|set(pilot.target_id))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        frames=list(pool.map(catalog_batch,[(i//200,ids[i:i+200]) for i in range(0,len(ids),200)]))
    meta=pd.concat(frames,ignore_index=True)
    if meta.id.duplicated().any():
        raise ValueError("Ambiguous TIC catalog rows")
    meta.to_csv(ROOT/'data/tic_metadata.csv',index=False)
    valid=meta[np.isfinite(meta.ra)&np.isfinite(meta.dec)].copy()
    valid['gaia']=valid.gaia.fillna('').str.strip()
    # Spatial pairs across all selected and previously seen pilot IDs, independent of labels.
    ra,dec=np.radians(valid.ra),np.radians(valid.dec)
    xyz=np.column_stack([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
    pairs=cKDTree(xyz).query_pairs(2*np.sin(np.radians(CFG['alias_radius_arcsec']/3600)/2))
    reasons={}
    for a,b in sorted(pairs):
        ia,ib=int(valid.iloc[a].id),int(valid.iloc[b].id)
        for x,y in [(ia,ib),(ib,ia)]: reasons.setdefault(x,[]).append(f'near TIC {y}')
    for gaia,group in valid[~valid.gaia.isin(['','0','nan','None'])].groupby('gaia'):
        if len(group)>1:
            for x in group.id: reasons.setdefault(int(x),[]).append(f'shared Gaia DR2 {gaia}')
    # Secondary TIC alias identifiers and explicit duplicate references.
    for alias,group in valid[valid.twomass.notna() & valid.twomass.ne('')].groupby('twomass'):
        if len(group)>1:
            for x in group.id: reasons.setdefault(int(x),[]).append(f'shared 2MASS {alias}')
    for r in valid.itertuples():
        if pd.notna(r.duplicate_id) and int(r.duplicate_id)>0:
            reasons.setdefault(int(r.id),[]).append(f'TIC duplicate {int(r.duplicate_id)}')
            reasons.setdefault(int(r.duplicate_id),[]).append(f'TIC duplicate counterpart {int(r.id)}')
    for x in set(ids)-set(valid.id): reasons.setdefault(x,[]).append('missing TIC coordinates')
    selected['alias_exclusion']=selected.target_id.map(lambda x:'; '.join(reasons.get(x,[])))
    selected=selected.merge(valid.rename(columns={'id':'target_id'}),on='target_id',how='left',validate='one_to_one')
    selected.to_csv(ROOT/'data/alias_screened_all.csv',index=False)
    accepted=selected[selected.alias_exclusion.eq('')].copy()
    accepted.to_csv(ROOT/'data/frozen_groups.csv',index=False)
    print('Excluded:',selected.alias_exclusion.ne('').sum(),'Missing Gaia:',accepted.gaia.isna().sum()+accepted.gaia.eq('').sum())
    print(accepted.groupby(['split','binary_label']).size().unstack(fill_value=0))


if __name__=='__main__': main()
