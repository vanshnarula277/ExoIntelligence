"""Recreate the extra cohort without changing any of the original data tables."""
import concurrent.futures as cf
from pathlib import Path
import re
import json
import shutil
import pandas as pd
import numpy as np
import select_population as pop
import screen_aliases as screen

ROOT = Path(__file__).resolve().parent
WORK = ROOT/'work8'
OUT = ROOT/'results/followup'


def select():
    data = WORK/'data'
    data.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(exist_ok=True,parents=True)
    for name in ['labeled_tces.csv','pilot_excluded.csv']:
        shutil.copyfile(ROOT/'data'/name,data/name)
    pop.ROOT = WORK
    pop.CFG['split_folds']['reserve'] = [8]
    pop.main()
    chosen = pd.read_csv(data/'frozen_selection.csv')
    chosen = chosen[chosen.fold==8].sort_values('uid')
    assert len(chosen)==840 and chosen.target_id.is_unique
    old = pd.read_csv(ROOT/'data/tic_metadata.csv',dtype={'gaia':str})
    ids = sorted(set(chosen.target_id) - set(old.id))
    screen.ROOT = WORK
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        new = list(pool.map(screen.catalog_batch,[(j//200,ids[j:j+200]) for j in range(0,len(ids),200)]))
    meta = pd.concat([old,*new],ignore_index=True)
    if set(chosen.target_id)-set(meta.id) or meta.id.duplicated().any():
        raise ValueError("Missing or duplicate TIC data")
    # Run the existing alias screen with the full prior population in scope.
    screen.catalog_batch = lambda task: meta[meta.id.isin(task[1])].copy()
    screen.main()
    frame = pd.read_csv(data/'alias_screened_all.csv',dtype={'gaia':str})
    frame = frame[frame.fold==8].copy()
    frame.to_csv(OUT/'selection.csv',index=False)
    selected = frame[frame.alias_exclusion.isna()]
    if len(selected)!=836:
        raise ValueError("Selection changed, check TIC metadata")
    return selected


def fetch(verify_only=False):
    import acquire_benchmark as a
    import prepare_benchmark as prep
    a.ROOT = prep.ROOT = WORK
    a.DATA = prep.DATA = WORK/'data'
    (WORK/'exointelligence').mkdir(exist_ok=True)
    for name in ['benchmark.json','exointelligence/features.py']:
        shutil.copyfile(ROOT/name,WORK/name)
    frame = pd.read_csv(OUT/'selection.csv',dtype={'gaia':str})
    frame = frame[frame.alias_exclusion.isna()]
    if len(frame)!=836 or not frame.fold.eq(8).all():
        raise ValueError('Invalid follow-up selection')
    phase = 'reserve'
    def cached(path,row):
        if path.exists() and json.loads(path.read_text()).get('status')=='ok':
            return original(path,row)
        return None
    original = a.load_receipt
    a.load_receipt = cached
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        # Reuse the official filenames in the original receipts. The timestamp
        # and processing version are sector-specific. Check every product's header.
        lookup = {}
        templates = {}
        for url in pd.read_csv(ROOT/'data/development_receipts.csv').url:
            sector = int(re.search(r'-s(\d{4})-',url)[1])
            template = re.sub(r'-\d{16}-','-TIC-',url)
            if templates.setdefault(sector,template)!=template:
                raise ValueError('Ambiguous sector template')
        for r in frame.itertuples():
            sector = int(r.sector)
            if r.uid == '277566482-1-S15':
                continue  # No two-minute product in the first pass. Keep exclusion fixed.
            url = templates[sector].replace('TIC',str(r.target_id).zfill(16))
            lookup.setdefault(sector,{})[r.target_id] = url
        def one(row):
            return a.download_one(row,lookup,phase)
        rows = []
        for result in pool.map(one,frame.itertuples(index=False)):
            rows.append(result)
            if len(rows)%50==0:
                print(len(rows),sum(r['status']=='ok' for r in rows),'verified',flush=True)
    products = pd.DataFrame(rows)
    bad = products[products.status!='ok']
    if list(bad.uid)!=['277566482-1-S15'] or bad.iloc[0].error!='No official manifest product':
        raise ValueError(bad[['uid','error']].head())
    products.loc[products.status!='ok','error']='No sector 15 light curve in original availability screen'
    products[['uid','target_id','url','status','bytes','sha256']].to_csv(OUT/'products.csv',index=False)
    products.to_csv(a.DATA/'reserve_receipts.csv',index=False)
    frame.to_csv(a.DATA/'frozen_groups.csv',index=False)
    (WORK/'results').mkdir(exist_ok=True)
    if verify_only:
        return
    prep.prepare(phase)
    for suffix in ('views.npz','features.csv'):
        shutil.copyfile(a.DATA/('reserve_'+suffix),OUT/suffix)
    shutil.copyfile(WORK/'results/reserve_exclusions.csv',OUT/'exclusions.csv')


if __name__=='__main__':
    import sys
    if '--fetch-only' not in sys.argv:
        select()
    if '--select-only' not in sys.argv:
        fetch('--verify-only' in sys.argv)
