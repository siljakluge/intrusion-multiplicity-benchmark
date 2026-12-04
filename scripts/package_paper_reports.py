#!/usr/bin/env python3
"""Package aggregate tables and provenance only; no original data or model artifacts."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,default=Path('reports/paper_audit_2027'))
p.add_argument('--output',type=Path,default=Path('reports/icmcis2027_paper_reports.zip'))
p.add_argument('--datasets',nargs='+',choices=['unsw_nb15','nsl_kdd'],default=['unsw_nb15','nsl_kdd'])
a=p.parse_args();paths=[]
for dataset in a.datasets:
    directory=a.root/dataset
    manifest=directory/'aggregate'/'aggregate_manifest.json'
    if not manifest.is_file():raise SystemExit(f'Missing aggregate manifest: {manifest}')
    info=json.loads(manifest.read_text())
    if info['origins']!=list(range(1,11)):raise SystemExit(f'{dataset}: not a complete ten-origin audit')
    for key in ('shap_origins','raw_audit_origins'):
        if len(info.get(key,[]))!=10:print(f'NOTE: {dataset}: {key} contains {info.get(key,[])} (check skipped/unfinished origins)')
    paths.extend(f for f in (directory/'aggregate').glob('*') if f.is_file() and f.suffix in ('.csv','.json'))
    paths.extend(directory.glob('execution_*.json'))
    for origin in info['origins']:
        d=directory/f'origin_seed{origin}'
        for name in ('core_manifest.json','raw_audit/notes.json','shap_targeted/manifest.json'):
            f=d/name
            if f.is_file():paths.append(f)
if not paths:raise SystemExit('Nothing to package')
a.output.parent.mkdir(parents=True,exist_ok=True)
with ZipFile(a.output,'w',compression=ZIP_DEFLATED) as z:
    for f in sorted(set(paths)):z.write(f,f.relative_to(a.root))
print(f'{a.output}: {len(set(paths))} aggregate/provenance files')
print('No raw records, prepared_data.npz, checkpoints, per-observation predictions, attribution arrays, or caches included.')
print('Review files and institutional/provider data-use requirements before sharing.')
