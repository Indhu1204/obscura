"""Phase 5 self-contained append-only registry."""
import csv,json
from pathlib import Path
from datetime import datetime,timezone
FIELDS=['experiment_id','stage','timestamp_utc','status','dataset_id','split_id','representation','feature_names','feature_dimension','model_type','circuit_configuration','hyperparameters','metrics_validation','metrics_test','runtime','memory_bytes','reproducibility','artifact_paths','failure_reason','interpretation','website_eligible']
STATUSES={'completed','failed','skipped','blocked'}
def validate(r):
 if set(r)!=set(FIELDS):raise ValueError('Phase 5 registry fields mismatch')
 if r['status'] not in STATUSES:raise ValueError(f'Invalid Phase 5 status: {r["status"]}')
 if not r['experiment_id']:raise ValueError('Experiment ID required')
 return r
class Registry:
 def __init__(self,root):
  self.root=Path(root);self.json=self.root/'phase5_experiment_registry.json';self.csv=self.root/'phase5_experiment_registry.csv';self.root.mkdir(exist_ok=True,parents=True)
  self.records=json.loads(self.json.read_text(encoding='utf-8-sig'))['records'] if self.json.exists() else []
 def add(self,r):
  validate(r)
  if any(x['experiment_id']==r['experiment_id'] for x in self.records):raise ValueError('Duplicate ID; never overwrite prior experiment')
  self.records.append(r);self.export()
 def export(self):
  for r in self.records:validate(r)
  self.json.write_text(json.dumps({'schema_version':'1.0','records':self.records},indent=2,allow_nan=False),encoding='utf-8')
  with self.csv.open('w',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
   for r in self.records:w.writerow({k:json.dumps(v,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
def new_record(eid,stage,**kw):
 r={k:None for k in FIELDS};r.update({'experiment_id':eid,'stage':stage,'timestamp_utc':datetime.now(timezone.utc).isoformat(),'status':'blocked','dataset_id':'Sparkov chronological feature artifact','split_id':'','representation':'','feature_names':[],'feature_dimension':None,'model_type':'','circuit_configuration':None,'hyperparameters':{},'metrics_validation':None,'metrics_test':None,'runtime':{},'memory_bytes':None,'reproducibility':{},'artifact_paths':{},'failure_reason':None,'interpretation':'','website_eligible':True});r.update(kw);return validate(r)
