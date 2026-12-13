"""Shared Phase 4 experiment helpers."""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
import yaml
import numpy as np
PHASE4=Path(__file__).resolve().parents[1]
QROOT=PHASE4.parent
sys.path.insert(0,str(PHASE4));sys.path.insert(0,str(QROOT/'src'))
from tracking.experiment_registry import ExperimentRegistry,blank_record
from evaluation.data import digest_ids,digest_array

def load_yaml(name):
    return yaml.safe_load((PHASE4/'configs'/name).read_text(encoding='utf-8-sig'))

def config_hash(cfg): return hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def registry(): return ExperimentRegistry(PHASE4/'results')

def make_record(eid,stage,*,name,description,hypothesis,model,representation,latent=None,qubits=None,feature_map=None,
                ntrain=0,nfraud=0,nval=0,nvalfraud=0,config=None,seed=20261212,train_ids=None,val_ids=None,
                status='incomplete',limitations=None):
    fp={'fit_ids_sha256':digest_ids(train_ids) if train_ids is not None else None,
        'validation_ids_sha256':digest_ids(val_ids) if val_ids is not None else None}
    dataset_hash=hashlib.sha256(json.dumps(fp,sort_keys=True).encode()).hexdigest()
    r=blank_record(eid,experiment_name=name,stage=stage,description=description,hypothesis=hypothesis,
        model_type=model,feature_representation=representation,latent_dimension=latent,qubit_count=qubits,
        feature_map=feature_map,training_sample_count=int(ntrain),training_fraud_count=int(nfraud),
        validation_sample_count=int(nval),validation_fraud_count=int(nvalfraud),test_sample_count=100000,
        dataset_fingerprint=dataset_hash,split_fingerprint=dataset_hash,configuration_fingerprint=config_hash(config or {}),
        random_seed=seed,status=status,limitations=limitations or [])
    return r

def persist_result(eid,stage,config,result,arrays=None,plots=None):
    folder=PHASE4/'results'/stage/eid;folder.mkdir(parents=True,exist_ok=True)
    cp=folder/'config.yaml'; rp=folder/'result.json'
    if cp.exists() and cp.read_text(encoding='utf-8-sig')!=yaml.safe_dump(config,sort_keys=False,allow_unicode=True):
        raise ValueError(f'Config collision for {eid}; refusing to overwrite')
    if not cp.exists(): cp.write_text(yaml.safe_dump(config,sort_keys=False,allow_unicode=True),encoding='utf-8')
    if rp.exists(): raise FileExistsError(f'Result exists for {eid}; refusing to overwrite')
    rp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    ap=None
    if arrays is not None:
        ap=folder/'predictions.npz'
        if ap.exists(): raise FileExistsError(f'Predictions exist for {eid}; refusing to overwrite')
        np.savez_compressed(ap,**arrays)
    return {'config':str(cp.relative_to(PHASE4)).replace('\\','/'),'result':str(rp.relative_to(PHASE4)).replace('\\','/'),
        'predictions':str(ap.relative_to(PHASE4)).replace('\\','/') if ap else None,
        'plots':[str((PHASE4/p).relative_to(PHASE4)).replace('\\','/') for p in (plots or [])],'report':None}
