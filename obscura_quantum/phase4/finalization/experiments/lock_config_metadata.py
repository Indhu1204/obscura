import json,hashlib
from pathlib import Path
import numpy as np, sklearn, qiskit, qiskit_aer
from evaluation.data import digest_ids
base=Path('obscura_quantum/phase4'); f=base/'finalization'; cp=f/'frozen_candidates'/'candidate_1.json';cfg=json.loads(cp.read_text())
pre=Path('obscura_quantum/artifacts/feature_preprocessor.joblib'); tr=np.load(base/'models/B_SUPERVISED_D8_N200_ENCODER_transform.npz',allow_pickle=False)
cfg['preprocessing']={'artifact':'obscura_quantum/artifacts/feature_preprocessor.joblib','sha256':hashlib.sha256(pre.read_bytes()).hexdigest(),'fit_scope':'original chronological fit partition only','features':['log_amount','amount_deviation','avg_amount_24h','txn_count_1h'],'imputation':'training-fitted median','clipping':'training-fitted 1st/99th percentile','angle_mapping':'[0,pi]'}
cfg['encoder']={'architecture':'4-16-8, ReLU hidden, tanh latent, fraud logit head','objective':'class-weighted binary cross-entropy','class_weight':'balanced from gradient-fit subset','optimizer':'Adam','learning_rate':0.005,'l2':0.0001,'early_stopping':'internal stratified 20% holdout drawn only from the original 200 training IDs','gradient_fit_ids_sha256':digest_ids(tr['fit_ids'].astype(str)),'early_stop_holdout_ids_sha256':digest_ids(tr['holdout_ids'].astype(str)),'max_epochs':80,'patience':8,'seed':20261212,'weights_path':'obscura_quantum/phase4/models/B_SUPERVISED_D8_N200_ENCODER.npz','transform_path':'obscura_quantum/phase4/models/B_SUPERVISED_D8_N200_ENCODER_transform.npz'}
cfg['kernel']={'method':'exact statevector fidelity','simulator':'Qiskit Aer statevector (classical simulation)','cache_fingerprint':'configuration + QPY circuit hash + ordered transaction IDs + exact feature data','psd_repair':False}
cfg['training_ids_reference']='Exact ordered IDs are in source Stage B predictions.npz; SHA-256 fingerprint in source_training_ids_sha256.'
cfg['software']={'python':'3.11.9','numpy':np.__version__,'scikit_learn':sklearn.__version__,'qiskit':qiskit.__version__,'qiskit_aer':qiskit_aer.__version__}
cp.write_text(json.dumps(cfg,indent=2),encoding='utf-8'); newhash=hashlib.sha256(cp.read_bytes()).hexdigest()
lp=f/'final_model_lock.json';lock=json.loads(lp.read_text());lock['candidate_config_sha256']=newhash;lp.write_text(json.dumps(lock,indent=2),encoding='utf-8')
tp=f/'results/final_test/frozen_candidate/test_metrics.json';tm=json.loads(tp.read_text());tm['frozen_config_sha256']=newhash;tp.write_text(json.dumps(tm,indent=2),encoding='utf-8')
rp=base/'results/experiment_registry.json';rr=json.loads(rp.read_text())
for r in rr:
 if r['experiment_id'].startswith('F41_'):r['configuration_fingerprint']=newhash
rp.write_text(json.dumps(rr,indent=2,allow_nan=False),encoding='utf-8')
from tracking.experiment_registry import ExperimentRegistry
ExperimentRegistry(base/'results').export()
report=f/'finalization_report.md';s=report.read_text();s=s.replace('e64fcd8aa4415445282a6b29e49145fbe65edd882fd37c28319a2110f6e1a007',newhash);report.write_text(s,encoding='utf-8')
print(newhash)
