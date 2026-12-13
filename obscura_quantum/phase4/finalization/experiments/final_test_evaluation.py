"""One frozen final evaluation; refuses overwrite and performs no tuning."""
import sys,json,hashlib,time,platform
from pathlib import Path
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import average_precision_score
HERE=Path(__file__).resolve().parents[1];PHASE=HERE.parent;QROOT=PHASE.parent;ROOT=QROOT.parent;sys.path.insert(0,str(PHASE));sys.path.insert(0,str(PHASE.parent/'src'))
from evaluation.data import load_test_after_freeze,digest_ids,digest_array
from evaluation.metrics import evaluate,select_threshold
from evaluation.leakage_checks import require_frozen_selection,assert_disjoint_ids
from evaluation.quantum_cache import QuantumCache
from models.encoders import FraudEncoder
from models.representations import pool_to_four
from models.quantum_feature_maps import build_feature_map
from obscura_quantum.aer_statevectors import AerFeatureStateEncoder,fidelity_matrix
from tracking.experiment_registry import ExperimentRegistry

lockp=HERE/'final_model_lock.json';lock=json.loads(lockp.read_text());marker=require_frozen_selection(lockp)
configp=HERE/lock['candidate_config_path'];assert hashlib.sha256(configp.read_bytes()).hexdigest()==lock['candidate_config_sha256']
# Revalidate all protected pre-execution hashes before accessing the test partition.
manifest=json.loads((PHASE/'protection'/'pre_execution_sha256.json').read_text(encoding='utf-8-sig'))['files']
for e in manifest:
 p=ROOT/e['path']
 if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=e['sha256']:raise RuntimeError(f'Protected integrity check failed: {e["path"]}')
# Verify split identity using IDs only before loading test labels/features.
p3=np.load(QROOT/'phase3'/'artifacts'/'phase3_final'/'predictions.npz',allow_pickle=False)
expected_ids=p3['ids_test'].astype(str);expected_hash=digest_ids(expected_ids)
with np.load(QROOT/'artifacts'/'chronological_features.npz',allow_pickle=False) as ds: actual_ids=ds['ids_test'][:100000].astype(str)
if not np.array_equal(actual_ids,expected_ids):raise RuntimeError('Test IDs differ from original Phase 3 chronological window')
assert expected_hash==digest_ids(actual_ids)
if digest_ids(p3['ids_train'].astype(str))!=lock['training_ids_sha256'] or digest_ids(p3['ids_val'].astype(str))!=lock['validation_ids_sha256']:
 raise RuntimeError('Frozen training/validation split does not match Phase 3 IDs')
if not lock['test_evaluation_performed']:
 lock['test_id_fingerprint']=expected_hash;lock['test_gate_passed_at_utc']=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat();lock['gate_checks']={'freeze_hash_valid':True,'protected_hashes_match':len(manifest),'original_test_ids_match':True,'train_validation_ids_match_phase3':True,'test_not_used_for_selection':True}
 lockp.write_text(json.dumps(lock,indent=2),encoding='utf-8')
# Test access occurs only after freeze and all gates above.
test=load_test_after_freeze(lockp);ids=test['ids_test'];y=test['y_test'];times=test['time_test'];xraw=test['x_test'];assert_disjoint_ids(p3['ids_train'],p3['ids_val'],ids)
assert np.array_equal(y,p3['y_test'])
# Recreate the frozen encoder transform from saved weights/scaler; verify locked training transform.
cfg=json.loads(configp.read_text());wd=PHASE/'models'/'B_SUPERVISED_D8_N200_ENCODER.npz';td=PHASE/'models'/'B_SUPERVISED_D8_N200_ENCODER_transform.npz'
weights=np.load(wd,allow_pickle=False);tr=np.load(td,allow_pickle=False); enc=FraudEncoder(input_dim=4,hidden_dim=16,latent_dim=8,seed=20261212)
for k in enc.p:enc.p[k]=weights[k].copy()
def transform(x):
 z=enc.encode(x/np.pi); rg=tr['scale_range'];mn=tr['scale_min'];z=np.clip((z-mn)/np.where(rg==0,1,rg),0,1)*np.pi;return pool_to_four(z)
xte=transform(xraw)
comb=HERE/'results'/'combined'/'CANDIDATE_SUPERVISED_D8_REUPLOAD2';vp=np.load(comb/'validation_predictions.npz',allow_pickle=False);xtr=vp['x_train_transformed']; ids_tr=vp['ids_train'].astype(str)
assert hashlib.sha256(wd.read_bytes()).hexdigest()==cfg['encoder_weight_sha256'] and hashlib.sha256(td.read_bytes()).hexdigest()==cfg['encoder_transform_sha256']
# Fit exact matched RBF using same representation/IDs.
ytr=[]
with np.load(QROOT/'artifacts'/'chronological_features.npz',allow_pickle=False) as ds:
 fitids=ds['ids_fit'].astype(str); fity=ds['y_fit'].astype('int8')
lut={v:i for i,v in enumerate(fitids)};ytr=fity[[lut[v] for v in ids_tr]]
rbf=SVC(kernel='rbf',C=1.0,class_weight='balanced',gamma='scale');rbf.fit(xtr,ytr)
rbf_scores=rbf.decision_function(xte)
# Train exact fidelity-kernel QSVC equivalent on same train IDs and use streamed test/support-vector fidelities.
qc=build_feature_map('reupload_2');circuit_config={'map_id':'phase4_1_reupload_2','seed':20261212,'aer_batch_size':512,'prediction_batch_rows':512,'max_kernel_bytes':64*1024*1024}
cache=QuantumCache(HERE/'results'/'final_test'/'cache');train_states,_,_,_=cache.encode(xtr,ids_tr,qc,circuit_config,batch_size=512,seed=20261212,label='frozen_train')
Ktr,_,_,_=cache.kernel(train_states,ids_tr,{**circuit_config,'circuit_key':'phase4_1_reupload_2'})
qsvc=SVC(kernel='precomputed',C=1.0,class_weight='balanced');qsvc.fit(Ktr,ytr)
# Calibration check: recomputed validation margins must equal frozen combined scores.
val_states,_,_,_=cache.encode(vp['x_validation_transformed'],vp['ids_validation'].astype(str),qc,circuit_config,batch_size=512,seed=20261212,label='frozen_validation')
Kval=fidelity_matrix(val_states,train_states); val_check=qsvc.decision_function(Kval)
max_val_error=float(np.max(np.abs(val_check-vp['qsvc_scores'])))
if max_val_error>1e-8:raise RuntimeError(f'Frozen QSVC validation score mismatch: {max_val_error}')
support=train_states[qsvc.support_];dual=qsvc.dual_coef_.ravel();inter=float(qsvc.intercept_[0]);encoder=AerFeatureStateEncoder(qc,batch_size=256,seed=20261212)
q_scores=np.empty(len(xte),dtype=float);tick=time.perf_counter()
for lo in range(0,len(xte),256):
 hi=min(lo+256,len(xte));z=encoder.encode(xte[lo:hi]);kk=fidelity_matrix(z,support);q_scores[lo:hi]=kk@dual+inter
q_prediction_seconds=time.perf_counter()-tick
# Original baselines use untouched Phase 3 saved test scores; thresholds are selected from Phase 3 validation only.
from evaluation.metrics import select_threshold as st
valy=p3['y_val']; originals={}
for key,label in [('Original_RBF_SVM','Original RBF SVM'),('Original_QSVC','Original QSVC')]:
 vs=p3[key+'_val_scores'];ts=p3[key+'_test_scores'];th=st(valy,vs,.85)['threshold'];originals[label]={'scores':ts,'threshold':th,'metrics':evaluate(y,ts,th)}
# Validation-selected thresholds frozen before test.
thresholds={'Optimized QSVC':float(cfg['threshold']),'Matched RBF SVM':float(json.loads((comb/'result.json').read_text())['matched_rbf']['threshold']['threshold']),**{k:v['threshold'] for k,v in originals.items()}}
models={'Original RBF SVM':originals['Original RBF SVM']['scores'],'Original QSVC':originals['Original QSVC']['scores'],'Optimized QSVC':q_scores,'Matched RBF SVM':rbf_scores}
metrics={n:evaluate(y,s,thresholds[n]) for n,s in models.items()}
folder=HERE/'results'/'final_test';resdir=folder/'frozen_candidate';resdir.mkdir(parents=True,exist_ok=True)
np.savez_compressed(resdir/'test_predictions.npz',ids_test=ids,y_test=y,**{n.replace(' ','_'):s for n,s in models.items()},**{n.replace(' ','_')+'_binary':(s>=thresholds[n]).astype('int8') for n,s in models.items()})
result={'status':'completed','evaluation_split':'exact original chronological test 100000','test_id_sha256':digest_ids(ids),'test_feature_sha256':digest_array(xraw),'test_rows':len(y),'test_fraud':int(y.sum()),'evaluation_timestamp_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),'frozen_candidate_id':lock['candidate_id'],'frozen_config_sha256':lock['candidate_config_sha256'],'validation_score_reproduction_max_abs_error':max_val_error,'thresholds_validation_only':thresholds,'models':metrics,'runtime_seconds':{'optimized_qsvc_test_prediction':q_prediction_seconds},'limitations':['Original models use Phase 3 saved test predictions; optimized models freshly evaluated after freeze. QSVC executed using exact classical statevector simulation.']}
(resdir/'test_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
# Registry update is append-only: final evaluation record.
registry=ExperimentRegistry(PHASE/'results');from tracking.experiment_registry import blank_record
rec=blank_record('F41_FINAL_TEST_EVALUATION',experiment_name='Frozen candidate final chronological test evaluation',stage='4.1-final',description='Single gated evaluation on the exact original 100k transaction test window.',hypothesis='The frozen supervised d8 re-upload QSVC may exceed historical and matched RBF baselines.',model_type='QSVC with matched RBF and Phase3 references',feature_representation=cfg['representation'],latent_dimension=8,qubit_count=4,feature_map=cfg['feature_map'],training_sample_count=len(ytr),training_fraud_count=int(ytr.sum()),validation_sample_count=10000,validation_fraud_count=132,test_sample_count=len(y),test_fraud_count=int(y.sum()),dataset_fingerprint=lock['training_ids_sha256'],split_fingerprint=lock['test_id_fingerprint'],configuration_fingerprint=lock['candidate_config_sha256'],random_seed=20261212,status='completed',metrics={'validation':json.loads((comb/'result.json').read_text())['qsvc']['validation_metrics'],'test':metrics},runtime={'optimized_qsvc_test_prediction_seconds':q_prediction_seconds},threshold={'values':thresholds,'source':'validation only'},test_evaluation_status='complete',conclusion='Test evaluation complete; paired block-bootstrap inference is pending.',limitations=result['limitations'],artifacts={'config':'finalization/frozen_candidates/candidate_1.json','result':'finalization/results/final_test/frozen_candidate/test_metrics.json','predictions':'finalization/results/final_test/frozen_candidate/test_predictions.npz','plots':[],'report':'finalization/finalization_report.md'})
registry.upsert(rec)
print('Final test evaluation complete', {n:(m['average_precision'],m['precision'],m['recall']) for n,m in metrics.items()})

