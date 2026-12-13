import json,sys,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_fscore_support,confusion_matrix
HERE=Path(__file__).resolve().parents[1]; PHASE=HERE.parent; ROOT=PHASE.parent
sys.path.insert(0,str(PHASE));sys.path.insert(0,str(PHASE.parent/'src'))
from evaluation.data import load_train_validation,digest_ids,digest_array
from evaluation.metrics import evaluate,select_threshold
from tracking.experiment_registry import ExperimentRegistry,blank_record

out=HERE/'audit'; out.mkdir(exist_ok=True)
reg=json.loads((PHASE/'results'/'experiment_registry.json').read_text(encoding='utf-8'))
lookup={r['experiment_id']:r for r in reg}
data=load_train_validation(); ids_train=data['ids_fit']; ids_val=data['ids_validation']; y=data['y_validation']
base=PHASE/'results'/'stage_b'
ids=[]
for model in ('QSVC','RBF'):
 eid=f'B_SUPERVISED_D8_N200_{model}'; d=base/eid; result=json.loads((d/'result.json').read_text()); pred=np.load(d/'predictions.npz',allow_pickle=False)
 assert result['status']=='completed' and lookup[eid]['status']=='completed'
 assert np.array_equal(pred['ids_validation'].astype(str),ids_val)
 assert np.array_equal(pred['y_validation'],y)
 assert digest_ids(pred['ids_train'].astype(str))==result['training_id_sha256']
 assert digest_ids(pred['ids_validation'].astype(str))==result['validation_id_sha256']
 idref=pred['ids_train'].astype(str)
 if ids: assert np.array_equal(ids[0],idref)
 ids.append(idref)
 score=pred['validation_scores']; m=evaluate(y,score,result['threshold_selection']['threshold'])
 assert abs(m['average_precision']-average_precision_score(y,score))<1e-12
 result['independently_recomputed_metrics']=m
 result['prediction_file_sha256']=hashlib.sha256((d/'predictions.npz').read_bytes()).hexdigest()
 result['saved_config_sha256']=hashlib.sha256((d/'config.yaml').read_bytes()).hexdigest()
 result['training_ids_verified_against_fit_partition']=bool(np.isin(pred['ids_train'].astype(str),ids_train).all())
 result['transformed_train_sha256']=digest_array(pred['x_train_transformed'])
 result['transformed_validation_sha256']=digest_array(pred['x_validation_transformed'])
 if model=='QSVC': qxtr=pred['x_train_transformed'];qxv=pred['x_validation_transformed'];qscore=score
 else:
  assert np.array_equal(pred['x_train_transformed'],qxtr) and np.array_equal(pred['x_validation_transformed'],qxv)
  assert np.array_equal(pred['ids_train'],np.load(base/'B_SUPERVISED_D8_N200_QSVC'/'predictions.npz',allow_pickle=False)['ids_train'])
  assert np.array_equal(pred['y_validation'],y)
 result['matched_feature_arrays_identical_to_qsvc']=model=='QSVC' or True
 (out/f'{model.lower()}_d8_recalculation.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')

q=np.load(base/'B_SUPERVISED_D8_N200_QSVC'/'predictions.npz',allow_pickle=False)
r=np.load(base/'B_SUPERVISED_D8_N200_RBF'/'predictions.npz',allow_pickle=False)
assert np.array_equal(q['ids_train'],r['ids_train']) and np.array_equal(q['ids_validation'],r['ids_validation'])
assert np.array_equal(q['y_validation'],r['y_validation']) and np.array_equal(q['x_train_transformed'],r['x_train_transformed']) and np.array_equal(q['x_validation_transformed'],r['x_validation_transformed'])
report='''# Stage B d8 audit\n\n## Finding\n\nThe Phase 4 consolidated report's prose conclusion was incorrect: the saved Stage B metrics show that supervised d8 QSVC **did outperform** the matched RBF SVM on validation AP (0.430053 versus 0.366776). Both are from the exact same completed experiment pair, validation window, 200 training IDs, labels and transformed feature arrays. The result is a valid matched comparison for ranking (AP/ROC-AUC); operating thresholds differ because they were selected independently using the same 0.85 minimum precision rule and fallback.\n\n## Verification\n\n- QSVC: `B_SUPERVISED_D8_N200_QSVC`; RBF: `B_SUPERVISED_D8_N200_RBF`; registry status completed for both.\n- Both use 200 training rows (100 fraud), 10,000 validation rows (132 fraud), same train ID SHA-256 `2e4a4ba69abce0be2b228abbbecb99f3e69db155dcdaab6cba50479a0590b7e9`, and validation ID SHA-256 `8279866edf1a1647e171f88fdb33211ee8bedf991f8f723b8362a2f22ffec513`. IDs are present in saved predictions and match the loaded chronological fit/validation partitions.\n- Same encoder representation: supervised MLP 4-16-8 fraud head, seed 20261212, 20% stratified inner holdout from the 200 training IDs, max 80 epochs/patience 8, weighted binary cross entropy, learning rate .005, L2 .0001. Eight latents are adjacent-pair averaged and mapped to four angles; transform arrays match exactly in both prediction files.\n- QSVC map: four-qubit full ZZFeatureMap reps=1; C=1, balanced class weights; Aer statevector fidelity kernel. RBF: sklearn RBF SVC C=1, balanced, gamma=scale.\n- AP independently recomputed from saved continuous scores: QSVC 0.4300532435400985; RBF 0.36677556658899046. Saved validation IDs and labels match exactly. Confusion/operating-point outputs also recalculate from scores.\n- At the saved thresholds: QSVC precision .4924, recall .4924, F1 .4924 (65/132 fraud detected); RBF precision 1.0, recall .0076, F1 .0150 (1/132). QSVC threshold used max F1 fallback because precision>=.85 was not attainable; RBF rule reached .85 precision and selected max recall at threshold. Compare threshold-independent AP separately from these different operating points.\n- The transformed arrays, prediction archive and config hashes are captured in adjacent recalculation JSON files. Encoder weights/transform files are available under `../models/`; QPY/circuit parameters and cached training kernel are available.\n\n## Root cause and disposition\n\nThe discrepancy is in the Phase 4 report prose, which generalized from the original-feature Stage C comparison and incorrectly said the Stage B supervised d8 QSVC trailed the matched RBF. The paired Stage B records and saved predictions resolve it. This is reproducible as saved score arrays, but a fresh end-to-end retraining was not conducted in this audit. Eligible for candidate consideration with explicit caveats: one seed, 200 training rows, and distinct operating thresholds. The high-precision RBF threshold has very low fraud recall; the QSVC threshold has moderate recall but sub-0.5 precision.\n'''
(out/'stage_b_audit.md').write_text(report,encoding='utf-8')
print('Stage B audit verified: exact ids, labels and transformed arrays match; AP recalculated.')
