"""Phase 5 reproducibility, leakage and match checks."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT.parent));sys.path.insert(0,str(ROOT.parent/'phase4'));sys.path.insert(0,str(ROOT.parent/'src'))
from phase4.evaluation.metrics import evaluate
from tracking.registry import Registry,validate

def test_chronological_split_disjoint_and_hashes():
 s=json.loads((ROOT/'results/data_split_audit.json').read_text());p=np.load(ROOT/'results/phase5_split_ids.npz',allow_pickle=False)
 assert s['time_ranges']['core_train'][1]<s['time_ranges']['development_audit'][0]<s['time_ranges']['validation_block'][0]
 core=set(p['ids_core'].astype(str));audit=set(p['ids_development_audit'].astype(str));val=set(p['ids_validation'].astype(str))
 assert not core&audit and not core&val and not audit&val
 assert len(p['ids_validation'])==10000 and int(p['y_validation'].sum())==57

def test_representation_learning_ids_stay_inside_core_train():
 s=np.load(ROOT/'results/phase5_split_ids.npz',allow_pickle=False);core=set(s['ids_core'].astype(str));forbidden=set(s['ids_development_audit'].astype(str))|set(s['ids_validation'].astype(str))
 for f in ['supervised_d8_outputs.npz','supervised_d2_outputs.npz','hybrid_d4_outputs.npz']:
  p=np.load(ROOT/'models'/f,allow_pickle=False);fit=set(p['fit_ids'].astype(str));hold=set(p['holdout_ids'].astype(str));assert fit<=core and hold<=core and not fit&hold and not fit&forbidden and not hold&forbidden

def test_all_stage_b_matches_have_identical_inputs_labels_and_ids():
 base=ROOT/'results/stage_b'
 for folder in base.glob('P5_B_*_QSVC'):
  r=folder.parent/(folder.name[:-4]+'RBF');q=np.load(folder/'predictions.npz',allow_pickle=False);c=np.load(r/'predictions.npz',allow_pickle=False)
  for k in ['ids_train','ids_validation','y_validation','x_train','x_validation']:assert np.array_equal(q[k],c[k])
  assert abs(average_precision_score(q['y_validation'],q['scores'])-json.loads((folder/'result.json').read_text())['validation_metrics']['average_precision'])<1e-12

def test_stage_c_kernel_validity_and_input_alignment():
 for p in (ROOT/'results/stage_c').glob('P5_C_*/result.json'):
  r=json.loads(p.read_text());q=np.load(p.parent/'predictions.npz',allow_pickle=False)
  assert r['kernel_diagnostics']['finite'] and r['kernel_diagnostics']['symmetric'] and r['kernel_diagnostics']['diagonal_max_abs_from_one']<1e-8
  assert np.array_equal(q['ids_validation'],np.load(ROOT/'results/phase5_preprocessed.npz',allow_pickle=False)['ids_validation'])

def test_finalist_lock_hashes_and_gate_blocked():
 lock=json.loads((ROOT/'final_model_lock.json').read_text());assert lock['evaluation_gate']=='blocked_no_new_future_window' and lock['test_data_accessed'] is False
 for x in lock['finalists']:
  p=ROOT/x['configuration_path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==x['configuration_sha256']

def test_registry_valid_unique_and_no_test_metrics():
 reg=Registry(ROOT);ids=[x['experiment_id'] for x in reg.records];assert len(ids)==len(set(ids))
 for r in reg.records:validate(r);assert r['metrics_test'] is None
 assert any(r['status']=='blocked' for r in reg.records) and any(r['status']=='skipped' for r in reg.records)



def test_representation_training_sample_is_core_only():
    split=np.load(ROOT/'results/phase5_split_ids.npz',allow_pickle=False)
    data=np.load(ROOT/'results/phase5_preprocessed.npz',allow_pickle=False)
    assert set(data['ids_representation_train'].astype(str)) <= set(split['ids_core'].astype(str))

def test_threshold_reproduces_saved_validation_metrics():
    from phase4.evaluation.metrics import select_threshold
    for p in list((ROOT/'results/stage_b').glob('P5_B_*_QSVC/result.json'))+list((ROOT/'results/stage_b').glob('P5_B_*_RBF/result.json')):
        r=json.loads(p.read_text()); a=np.load(p.parent/'predictions.npz',allow_pickle=False)
        t=select_threshold(a['y_validation'],a['scores'],.85)
        assert abs(t['threshold']-r['threshold_selection']['threshold'])<1e-12
        m=evaluate(a['y_validation'],a['scores'],t['threshold'])
        assert abs(m['average_precision']-r['validation_metrics']['average_precision'])<1e-12

def test_finalist_config_hashes_all_match_lock():
    lock=json.loads((ROOT/'final_model_lock.json').read_text())
    for f in lock['finalists']:
        path=ROOT/f['configuration_path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==f['configuration_sha256']
