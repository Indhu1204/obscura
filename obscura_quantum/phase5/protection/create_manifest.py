import hashlib,json,os
from pathlib import Path
root=Path.cwd(); dest=root/'obscura_quantum/phase5/protection/pre_execution_sha256.json';excluded={'.git','.venv','__pycache__','.pytest_cache','.matplotlib'};records=[];total=0
for dp,dns,fns in os.walk(root):
 p=Path(dp); rel=p.relative_to(root)
 dns[:]=[d for d in dns if d not in excluded and not (rel==Path('obscura_quantum') and d=='phase5')]
 for name in fns:
  q=p/name; r=q.relative_to(root)
  if any(part in excluded for part in r.parts) or (len(r.parts)>1 and r.parts[:2]==('obscura_quantum','phase5')):continue
  h=hashlib.sha256();
  with q.open('rb') as f:
   for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
  n=q.stat().st_size;records.append({'path':r.as_posix(),'sha256':h.hexdigest(),'size_bytes':n});total+=n
records.sort(key=lambda x:x['path']);dest.write_text(json.dumps({'manifest_version':'1.0','scope':'all workspace files outside phase5, excluding VCS and runtime caches','file_count':len(records),'total_bytes':total,'files':records},indent=2),encoding='utf-8');print('protected files',len(records),'bytes',total)
