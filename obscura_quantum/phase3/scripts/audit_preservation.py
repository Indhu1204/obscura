"""Hash protected Phase 2.5 inputs before and after Phase 3 validation."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parents[1]/'artifacts'/'phase2_5_protection_manifest.json'
EXCLUDED={'.venv','.pytest_cache','.matplotlib','__pycache__','phase3'}
protected=[]
for name in ('config','reports','scripts','src','tests','artifacts'):
    folder=ROOT/name
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or any(part in EXCLUDED for part in path.relative_to(ROOT).parts): continue
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
        protected.append({'path':str(path.relative_to(ROOT)), 'sha256':h.hexdigest(), 'size_bytes':path.stat().st_size})
current={'files':protected}
if OUT.exists():
    baseline=json.loads(OUT.read_text(encoding='utf-8'))
    if baseline != current:
        old={x['path']:x['sha256'] for x in baseline['files']}; new={x['path']:x['sha256'] for x in current['files']}
        changed=sorted(k for k in old.keys()&new.keys() if old[k]!=new[k])
        added=sorted(new.keys()-old.keys()); removed=sorted(old.keys()-new.keys())
        raise SystemExit(json.dumps({'preserved':False,'changed':changed,'added':added,'removed':removed},indent=2))
    print(json.dumps({'preserved':True,'files_verified':len(protected),'manifest':str(OUT)},indent=2))
else:
    OUT.write_text(json.dumps(current,indent=2),encoding='utf-8')
    print(json.dumps({'baseline_recorded':True,'files':len(protected),'manifest':str(OUT)},indent=2))
