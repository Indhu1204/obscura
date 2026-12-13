"""Uniform website-ready experiment registry and status validation."""
from __future__ import annotations
import csv,json
from pathlib import Path

STATUSES={'completed','failed','incomplete','skipped','not_yet_executed'}
FIELDS=['experiment_id','experiment_name','stage','description','hypothesis','model_type','feature_representation',
'latent_dimension','qubit_count','feature_map','training_sample_count','training_fraud_count','validation_sample_count',
'validation_fraud_count','test_sample_count','test_fraud_count','dataset_fingerprint','split_fingerprint',
'configuration_fingerprint','random_seed','metrics','runtime','threshold','test_evaluation_status','status','conclusion','limitations','artifacts']

def blank_record(experiment_id,**overrides):
    r={k:None for k in FIELDS}; r.update({
      'experiment_id':experiment_id,'experiment_name':experiment_id,'stage':'unknown','description':'', 'hypothesis':'',
      'model_type':'unknown','feature_representation':'unknown','training_sample_count':0,'training_fraud_count':0,
      'validation_sample_count':0,'validation_fraud_count':0,'test_sample_count':None,'test_fraud_count':None,
      'dataset_fingerprint':None,'split_fingerprint':None,'configuration_fingerprint':None,'random_seed':None,
      'metrics':{'validation':None,'test':None},'runtime':{'training_seconds':None,'prediction_seconds':None,'kernel_seconds':None,'peak_memory_bytes':None},
      'threshold':{'value':None,'source':None},'test_evaluation_status':'not_evaluated','status':'not_yet_executed',
      'conclusion':'','limitations':[],'artifacts':{'config':None,'result':None,'predictions':None,'plots':[],'report':None}})
    r.update(overrides); validate_record(r); return r

def validate_record(r):
    missing=[k for k in FIELDS if k not in r]
    if missing: raise ValueError(f'Registry record missing fields {missing}')
    if r['status'] not in STATUSES: raise ValueError(f'Invalid experiment status {r["status"]}')
    if not r['experiment_id'] or not r['stage']: raise ValueError('Registry IDs/stages must be nonempty')
    if not isinstance(r['metrics'],dict) or set(r['metrics'])!={'validation','test'}: raise ValueError('Metrics must separate validation and test')
    if r['status']!='completed' and r['test_evaluation_status']=='complete': raise ValueError('Noncompleted run cannot claim final test evaluation complete')
    return r

class ExperimentRegistry:
    def __init__(self,root):
        self.root=Path(root); self.path=self.root/'experiment_registry.json'; self.csv_path=self.root/'experiment_registry.csv'
        self.root.mkdir(parents=True,exist_ok=True)
        if self.path.exists(): self.records=json.loads(self.path.read_text(encoding='utf-8'))
        else: self.records=[]
    def upsert(self,record):
        validate_record(record)
        indexes=[i for i,x in enumerate(self.records) if x['experiment_id']==record['experiment_id']]
        if len(indexes)>1: raise ValueError('Duplicate experiment IDs already exist')
        if indexes: self.records[indexes[0]]=record
        else: self.records.append(record)
        self.export(); return record
    def export(self):
        for r in self.records: validate_record(r)
        tmp=self.path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(self.records,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(self.path)
        with self.csv_path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
            for r in self.records: w.writerow({k:(json.dumps(r[k],allow_nan=False) if isinstance(r[k],(dict,list)) else r[k]) for k in FIELDS})
        counts={s:sum(r['status']==s for r in self.records) for s in sorted(STATUSES)}
        completed=[r for r in self.records if r['status']=='completed']
        summary={'schema_version':'1.0','experiment_count':len(self.records),'status_counts':counts,
            'completed_experiment_ids':[r['experiment_id'] for r in completed],
            'final_test_experiment_ids':[r['experiment_id'] for r in completed if r['test_evaluation_status']=='complete'],
            'note':'Validation-only and historical reference results are identified in each record; null metrics mean unavailable/not evaluated.'}
        (self.root/'experiment_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
        catalog={'schema_version':'1.0','experiments':[{'experiment_id':r['experiment_id'],'experiment_name':r['experiment_name'],
            'stage':r['stage'],'status':r['status'],'model_type':r['model_type'],'feature_representation':r['feature_representation'],
            'validation_ap':(r['metrics']['validation'] or {}).get('average_precision'),
            'test_ap':(r['metrics']['test'] or {}).get('average_precision'), 'result_path':r['artifacts'].get('result'),
            'plots':r['artifacts'].get('plots',[])} for r in self.records]}
        (self.root/'experiment_catalog.json').write_text(json.dumps(catalog,indent=2,allow_nan=False),encoding='utf-8')
