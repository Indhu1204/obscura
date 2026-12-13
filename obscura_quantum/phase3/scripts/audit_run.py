"""Audit Phase 3 IDs, split, thresholds, and saved metric reconstruction."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parents[1]; ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(HERE/'src'))
from obscura_quantum.evaluation import evaluate,metrics_match,select_threshold
from obscura_quantum.sampling import assert_identical_ids

def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()

p=argparse.ArgumentParser(); p.add_argument('--run-id',default='initial_retry1'); args=p.parse_args()
run=HERE/'artifacts'/args.run_id
r=json.loads((run/'results.json').read_text(encoding='utf-8'))
with np.load(run/'predictions.npz',allow_pickle=False) as a, np.load(ROOT/'artifacts'/'chronological_features.npz',allow_pickle=False) as d, np.load(ROOT/'artifacts'/'training_size_predictions.npz',allow_pickle=False) as sw, np.load(ROOT/'artifacts'/'experiment_samples.npz',allow_pickle=False) as old:
    assert_identical_ids(a['ids_train'],old['ids_train'])
    assert_identical_ids(a['ids_val'],sw['ids_validation'][-10000:])
    assert_identical_ids(a['ids_test'],sw['ids_test'][:100000])
    assert_identical_ids(a['ids_test'],d['ids_test'][:100000])
    assert_identical_ids(a['ids_val'],d['ids_validation'][-10000:])
    if not d['time_validation'][-1] < d['time_test'][0]: raise AssertionError('Chronological split boundary overlaps')
    expected_rep_ix=np.linspace(0,len(d['ids_fit'])-1,r['metadata']['representation_training_rows'],dtype=np.int64)
    rep_ids=d['ids_fit'][expected_rep_ix].astype(str)
    if set(rep_ids)&set(a['ids_val'].astype(str)) or set(rep_ids)&set(a['ids_test'].astype(str)):
        raise AssertionError('Representation training data overlaps validation/test')
    if digest(rep_ids)!=r['metadata']['representation_training_id_sha256']:
        raise AssertionError('Representation training ID hash differs')
    if digest(a['ids_train'])!=r['metadata']['classifier_training_id_sha256']:
        raise AssertionError('Classifier training ID hash differs')
    if digest(a['ids_val'])!=r['metadata']['validation_id_sha256'] or digest(a['ids_test'])!=r['metadata']['test_id_sha256']:
        raise AssertionError('Evaluation ID hash differs')
    checks={}
    for name,record in r['models'].items():
        key=name.replace(' ','_')
        threshold=select_threshold(a['y_val'],a[key+'_val_scores'],0.85)
        if not np.isclose(threshold['threshold'],record['threshold_selection']['threshold']):
            raise AssertionError(f'{name}: threshold is not reproducible from validation')
        val=evaluate(a['y_val'],a[key+'_val_scores'],threshold['threshold'])
        test=evaluate(a['y_test'],a[key+'_test_scores'],threshold['threshold'])
        if not metrics_match(r['metrics'][name]['validation'],val): raise AssertionError(f'{name}: validation metrics differ')
        if not metrics_match(r['metrics'][name]['test'],test): raise AssertionError(f'{name}: test metrics differ')
        checks[name]={"threshold_validation_only":True,"validation_metrics_reproduced":True,"test_metrics_reproduced":True}
        if record.get("classifier", "").startswith("Qiskit QSVC") and not record.get("test_statevectors_encoded_after_fit_and_validation_threshold", False):
            raise AssertionError(f'{name}: test statevectors were exposed before model/threshold freeze')
    for name,key in [('Original RBF SVM','classical'),('Original QSVC','qsvc')]:
        np.testing.assert_array_equal(a[name.replace(' ','_')+'_val_scores'],sw[key+'_validation_scores_200'][-10000:])
        np.testing.assert_array_equal(a[name.replace(' ','_')+'_test_scores'],sw[key+'_test_scores_200'][:100000])
report={"run_id":args.run_id,"status":r['status'],"exact_phase2_5_200_training_ids":True,
"exact_latest_10000_validation_ids":True,"exact_earliest_100000_test_ids":True,
"representation_training_disjoint_from_validation_test":True,"historical_baseline_scores_exactly_reused":True,
"thresholds_selected_from_validation_only":True,"model_checks":checks,
"test_statevectors_encoded_only_after_fit_and_validation_threshold":True,
"test_fraud_count_reported_after_score_freeze":r['metadata']['test_fraud'],
"quantum_dimensions":{n:r['models'][n]['training_kernel_diagnostics']['shape'] for n in ["Autoencoder + QSVC","Latent + reconstruction error + QSVC","Fraud-aware Autoencoder + QSVC"]}}
path=run/'reproducibility_audit.json'; path.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
