"""Bounded, resumable download of official SPOC products, phase-gated."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from exointelligence.features import verify_fits_bytes

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'benchmark.json').read_text())
C=CFG['download']
DATA=ROOT/'data'


def retrieve(url,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.partial')
    for attempt in range(C['attempts']):
        try:
            with requests.get(url,stream=True,timeout=(C['connect_timeout_seconds'],C['read_timeout_seconds'])) as r:
                r.raise_for_status()
                with tmp.open('wb') as f:
                    for chunk in r.iter_content(256*1024): f.write(chunk)
            tmp.replace(path)
            return
        except requests.RequestException as e:
            tmp.unlink(missing_ok=True)
            if attempt==C['attempts']-1 or (e.response is not None and e.response.status_code in (403,404)):
                raise
            time.sleep(2**attempt*3)


def manifest(sector):
    path=DATA/'manifests'/f'sector{sector}.sh'
    upstream=ROOT.parent/'ExoIntelligence_corrected/data/manifests'/path.name
    if not path.exists():
        if upstream.exists():
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(upstream.read_bytes())
        else:
            retrieve(f'https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{sector}_lc.sh',path)
    lookup={}
    for line in path.read_text().splitlines():
        match=re.search(r'https://\S+?tess\d+-s(\d+)-(\d+)-\d+-s_lc\.fits',line)
        if match and int(match[1])==sector:
            lookup[int(match[2])]=match[0]
    if not lookup: raise ValueError(f'Empty manifest {sector}')
    return sector,lookup


def load_receipt(path,row):
    if not path.exists(): return None
    rec=json.loads(path.read_text())
    raw=ROOT/rec['path']
    if rec['status']=='ok' and raw.exists() and hashlib.sha256(raw.read_bytes()).hexdigest()==rec['sha256']:
        return rec
    return None


def validate_product(path,row):
    with fits.open(path,memmap=False) as h:
        verify_fits_bytes(path,h)
        if h[0].header.get('TICID')!=row.target_id or h[0].header.get('SECTOR')!=row.sector:
            raise ValueError('Product identity mismatch')
        if h[1].header.get('TIMESYS')!='TDB' or h[1].header.get('TIMEREF')!='SOLARSYSTEM':
            raise ValueError('Time reference mismatch')
        if not np.isclose(h[1].header.get('TIMEDEL',0),2/1440): raise ValueError('Cadence mismatch')


def download_one(row,lookups,phase):
    recpath=DATA/'receipts'/phase/(row.uid+'.json')
    recpath.parent.mkdir(parents=True,exist_ok=True)
    existing=load_receipt(recpath,row)
    if existing: return existing
    start=time.monotonic()
    url=lookups.get(int(row.sector),{}).get(int(row.target_id))
    rec={'uid':row.uid,'target_id':int(row.target_id),'split':row.split,'url':url,'status':'failed','bytes':0}
    if not url:
        rec['error']='No official manifest product'
    else:
        filename=url.split('/')[-1]
        path=DATA/'raw'/filename
        tic=str(row.target_id).zfill(16)
        cloud='https://stpubdata.s3.amazonaws.com/tess/public/tid/s'+str(int(row.sector)).zfill(4)+'/'+'/'.join(tic[i:i+4] for i in range(0,16,4))+'/'+filename
        try:
            if not path.exists():
                try:
                    retrieve(cloud,path)
                    rec['transport_url']=cloud
                    validate_product(path,row)
                except Exception:
                    path.unlink(missing_ok=True)
                    retrieve(url,path)
                    rec['transport_url']=url
            validate_product(path,row)
            rec.update(status='ok',path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        except Exception as e:
            rec['error']=str(e)
            path.unlink(missing_ok=True)
    rec['seconds']=time.monotonic()-start
    tmp=recpath.with_suffix('.partial')
    tmp.write_text(json.dumps(rec))
    tmp.replace(recpath)
    return rec


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['development','final'])
    args=parser.parse_args()
    if args.phase=='final':
        if not (ROOT/'results/DEVELOPMENT_FREEZE.json').exists():
            raise ValueError('Development artifacts must be frozen before final acquisition')
    selection=pd.read_csv(DATA/'frozen_groups.csv')
    selection=selection[selection.split.eq('final') if args.phase=='final' else ~selection.split.eq('final')]
    rowlist=list(selection.itertuples(index=False))
    total_planned=len(pd.read_csv(DATA/'frozen_groups.csv'))
    previous_seconds=0.
    prior=ROOT/'results/development_acquisition_summary.json'
    if args.phase=='final':
        previous_seconds=json.loads(prior.read_text())['wall_seconds']
    start=time.monotonic()
    # Stage manifests with the same bounded concurrency and report per-sector failures.
    with concurrent.futures.ThreadPoolExecutor(max_workers=C['workers']) as pool:
        futures={pool.submit(manifest,int(s)):s for s in selection.sector.unique()}
        lookup={}
        for f in concurrent.futures.as_completed(futures):
            try:
                sector,table=f.result(); lookup[sector]=table
            except Exception as e:
                print('Manifest failure',futures[f],str(e),flush=True)
        manifest_seconds=time.monotonic()-start
        results=[]
        # Limit outstanding requests; budget enforcement after each fixed-size batch.
        for offset in range(0,len(rowlist),C['workers']*4):
            batch=rowlist[offset:offset+C['workers']*4]
            results.extend(pool.map(lambda row:download_one(row,lookup,args.phase),batch))
            done=len(results); good=sum(r['status']=='ok' for r in results)
            elapsed=time.monotonic()-start
            storage=sum(p.stat().st_size for p in (DATA/'raw').glob('*.fits'))
            print(f'{args.phase}: {done}/{len(rowlist)} attempted, {good} verified, {storage/1e9:.2f} GB, {elapsed:.1f}s',flush=True)
            pd.DataFrame(results).to_csv(DATA/f'{args.phase}_receipts.csv',index=False)
            if storage>C['max_bytes'] or previous_seconds+elapsed>C['max_wall_seconds']:
                raise RuntimeError('Resource budget exceeded; resumable receipts retained')
            if done>=100:
                projected_seconds=previous_seconds+manifest_seconds+(elapsed-manifest_seconds)/done*(total_planned if args.phase=='development' else len(rowlist))
                projected_bytes=storage/done*total_planned if args.phase=='development' else storage
                if projected_seconds>C['max_wall_seconds'] or projected_bytes>C['max_bytes']:
                    raise RuntimeError(f'Projected resources exceed budget: {projected_seconds/3600:.2f} h, {projected_bytes/1e9:.2f} GB; pause')
    summary={'phase':args.phase,'wall_seconds':time.monotonic()-start,'attempted':len(results),'verified':sum(r['status']=='ok' for r in results)}
    (ROOT/'results'/f'{args.phase}_acquisition_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
