"""Recover exact successful public products from frozen receipts, bounded downloads."""
import argparse
import concurrent.futures
import hashlib
from pathlib import Path

import pandas as pd
from acquire_benchmark import retrieve, validate_product, ROOT

def restore(row):
    if row.status!='ok': return row.uid,'historical failure skipped'
    path=ROOT/row.path
    if path.exists():
        return row.uid,'verified' if hashlib.sha256(path.read_bytes()).hexdigest()==row.sha256 else 'existing hash mismatch'
    source=getattr(row,'transport_url',None)
    if not isinstance(source,str) or not source.startswith('https://'):source=row.url
    try:
        retrieve(source,path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row.sha256:
            path.unlink()
            raise ValueError('Upstream bytes differ from frozen SHA-256')
        return row.uid,'verified'
    except Exception as error:
        return row.uid,str(error)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['development','final']);args=p.parse_args()
    if args.phase=='final' and not (ROOT/'results/DEVELOPMENT_FREEZE.json').exists():raise ValueError('Final acquisition requires freeze')
    receipts=pd.read_csv(ROOT/'data'/f'{args.phase}_receipts.csv')
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        failed=[]
        for uid,status in pool.map(restore,receipts.itertuples(index=False)):
            print(uid,status,flush=True)
            if status not in ('verified','historical failure skipped'):failed.append((uid,status))
    if failed:raise SystemExit(f'Recovery failed for {len(failed)} previously successful products')
