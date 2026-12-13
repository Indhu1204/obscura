import hashlib,json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT.parent/'src'))
from tracking.experiment_registry import validate_record

def test_stage_b_saved_predictions_are_a_valid_matched_pair():
 base=ROOT/'results'/'stage_b';q=np.load(base/'B_SUPERVISED_D8_N200_QSVC'/'predictions.npz',allow_pickle=False);r=np.load(base/'B_SUPERVISED_D8_N200_RBF'/'predictions.npz',allow_pickle=False)
 assert np.array_equal(q['ids_train'],r['ids_train']);assert np.array_equal(q['ids_validation'],r['ids_validation']);assert np.array_equal(q['y_validation'],r['y_validation'])
 assert np.array_equal(q['x_train_transformed'],r['x_train_transformed']);assert np.array_equal(q['x_validation_transformed'],r['x_validation_transformed'])
 assert abs(average_precision_score(q['y_validation'],q['validation_scores'])-.4300532435400985)<1e-12
 assert abs(average_precision_score(r['y_validation'],r['validation_scores'])-.36677556658899046)<1e-12

def test_frozen_hash_and_test_metrics_reproduce():
 f=ROOT/'finalization';lock=json.loads((f/'final_model_lock.json').read_text());cp=f/lock['candidate_config_path'];assert hashlib.sha256(cp.read_bytes()).hexdigest()==lock['candidate_config_sha256'];assert lock['test_evaluation_performed']
 p=np.load(f/'results/final_test/frozen_candidate/test_predictions.npz',allow_pickle=False);m=json.loads((f/'results/final_test/frozen_candidate/test_metrics.json').read_text())
 assert len(p['ids_test'])==100000 and p['y_test'].sum()==402
 assert m['test_id_sha256']==hashlib.sha256(('\n'.join(p['ids_test'].astype(str))).encode()).hexdigest()
 assert abs(average_precision_score(p['y_test'],p['Optimized_QSVC'])-m['models']['Optimized QSVC']['average_precision'])<1e-12

def test_bootstrap_is_paired_to_final_test_split():
 f=ROOT/'finalization'; b=json.loads((f/'results/bootstrap/paired_block_bootstrap.json').read_text());m=json.loads((f/'results/final_test/frozen_candidate/test_metrics.json').read_text())
 assert b['replicates_used']==2000 and b['replicates_skipped_no_class_variation']==0 and b['test_id_sha256']==m['test_id_sha256']
 assert b['comparisons']['optimized_qsvc_minus_original_rbf']['percentile_95_ci'][1]<0
 assert b['comparisons']['optimized_qsvc_minus_matched_rbf']['percentile_95_ci'][0]>0

def test_registry_schema_and_test_status():
 records=json.loads((ROOT/'results/experiment_registry.json').read_text())
 for r in records:validate_record(r)
 final=next(r for r in records if r['experiment_id']=='F41_FINAL_TEST_EVALUATION')
 assert final['test_evaluation_status']=='complete' and final['metrics']['test'] is not None
