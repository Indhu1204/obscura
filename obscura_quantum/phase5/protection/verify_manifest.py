"""Verify every protected workspace file against the pre-Phase-5 SHA-256 manifest."""
import hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parents[1]
pre=json.loads((HERE/'protection'/'pre_execution_sha256.json').read_text())['files'];rows=[];bad=[]
for e in pre:
 p=ROOT/e['path']
 if not p.exists():bad.append({'path':e['path'],'reason':'missing'});continue
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 got=h.hexdigest();ok=got==e['sha256'];rows.append({'path':e['path'],'sha256':got,'size_bytes':p.stat().st_size,'matches_pre_execution':ok})
 if not ok:bad.append({'path':e['path'],'expected':e['sha256'],'actual':got})
(HERE/'protection'/'post_execution_sha256.json').write_text(json.dumps({'manifest_version':'1.0','files':rows},indent=2),encoding='utf-8')
report={'protected_file_count':len(pre),'verified_file_count':len(rows),'mismatch_count':len(bad),'mismatches':bad,'integrity_passed':not bad}
(HERE/'protection'/'integrity_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report));sys.exit(0 if not bad else 1)
