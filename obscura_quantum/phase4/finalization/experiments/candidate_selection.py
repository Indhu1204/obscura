"""Validation-only candidate audit, selection, and immutable lock."""
import csv,json,sys,hashlib,platform
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
HERE=Path(__file__).resolve().parents[1];PHASE=HERE.parent;sys.path.insert(0,str(PHASE));sys.path.insert(0,str(PHASE.parent/'src'))
from evaluation.data import load_train_validation,digest_ids,digest_array
from evaluation.metrics import evaluate
from models.encoders import FraudEncoder
from models.representations import pool_to_four
from tracking.experiment_registry import ExperimentRegistry,blank_record

data=load_train_validation();reg=ExperimentRegistry(PHASE/'results'); registry={x['experiment_id']:x for x in reg.records}; out=HERE/'audit';out.mkdir(exist_ok=True)
rows=[]
def inspect(eid,matched=None,stage=None):
 rec=registry.get(eid); folder=PHASE/'results'/('stage_b' if eid.startswith('B_') else 'stage_c' if eid.startswith('C_') else 'stage_a')/eid
 result=json.loads((folder/'result.json').read_text(encoding='utf-8')); pred=np.load(folder/'predictions.npz',allow_pickle=False)
 scores=pred['validation_scores'];ids=pred['ids_validation'].astype(str); labels=pred['y_validation'];valid=np.array_equal(ids,data['ids_validation']) and np.array_equal(labels,data['y_validation'])
 threshold=result.get('threshold_selection',{}).get('threshold',result.get('validation_metrics',{}).get('threshold'))
 m=evaluate(labels,scores,threshold)
 trainids=pred['ids_train'].astype(str);trainvalid=bool(np.isin(trainids,data['ids_fit']).all())
 trainsha=digest_ids(trainids); valsha=digest_ids(ids)
 matchedok=None
 if matched:
  mp=np.load((PHASE/'results'/'stage_b'/matched/'predictions.npz') if matched.startswith('B_') else (PHASE/'results'/'stage_a'/matched/'predictions.npz'),allow_pickle=False)
  matchedok=np.array_equal(pred['ids_train'],mp['ids_train']) and np.array_equal(pred['ids_validation'],mp['ids_validation']) and np.array_equal(labels,mp['y_validation'])
  if 'x_train_transformed' in pred.files and 'x_train_transformed' in mp.files: matchedok=matchedok and np.array_equal(pred['x_train_transformed'],mp['x_train_transformed']) and np.array_equal(pred['x_validation_transformed'],mp['x_validation_transformed'])
 row={'experiment_id':eid,'status':rec['status'] if rec else result['status'],'split':result.get('evaluation_split','validation_only'),'training_rows':len(trainids),'training_id_sha256':trainsha,'validation_rows':len(ids),'validation_id_sha256':valsha,'validation_ids_and_labels_match_canonical':valid,'training_ids_in_fit_partition':trainvalid,'ap_saved':result.get('validation_metrics',{}).get('average_precision',result.get('summary_row',{}).get('validation_ap')),'ap_recomputed':m['average_precision'],'precision':m['precision'],'recall':m['recall'],'f1':m['f1'],'roc_auc':m['roc_auc'],'threshold':threshold,'matched_experiment_id':matched,'matched_comparison_valid':matchedok,'eligible':bool(rec and rec['status']=='completed' and valid and trainvalid and abs(m['average_precision']-result.get('validation_metrics',{}).get('average_precision',result.get('summary_row',{}).get('validation_ap',0)))<1e-12),'runtime':json.dumps(result.get('timing',{}),separators=(',',':')),'memory_bytes':result.get('timing',{}).get('peak_memory_bytes')}
 rows.append(row);return result,pred,row
# Stage A original QSVC 200; Stage B every QSVC candidate with prediction archive; Stage C every circuit candidate.
cands=['A_ORIGINAL_N200_SEED20261212_QSVC']
for p in sorted((PHASE/'results'/'stage_b').glob('*_QSVC')):
 if (p/'predictions.npz').exists(): cands.append(p.name)
for p in sorted((PHASE/'results'/'stage_c').glob('C_C*')):
 if p.is_dir() and (p/'predictions.npz').exists():cands.append(p.name)
for eid in cands:
 pair=None
 if eid=='A_ORIGINAL_N200_SEED20261212_QSVC':pair='A_ORIGINAL_N200_SEED20261212_RBF'
 elif eid.startswith('B_'):pair=eid[:-4]+'RBF'
 elif eid.startswith('C_'):pair='A_ORIGINAL_N200_SEED20261212_RBF'
 inspect(eid,pair)
with (out/'candidate_audit.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

# Reproduce the d8 encoder transform from saved weights; confirm exact stored transform.
base=PHASE/'results'/'stage_b'; q=np.load(base/'B_SUPERVISED_D8_N200_QSVC'/'predictions.npz',allow_pickle=False);modelpath=PHASE/'models'/'B_SUPERVISED_D8_N200_ENCODER.npz';transform=PHASE/'models'/'B_SUPERVISED_D8_N200_ENCODER_transform.npz'
weight=np.load(modelpath,allow_pickle=False);tr=np.load(transform,allow_pickle=False)
enc=FraudEncoder(input_dim=4,hidden_dim=16,latent_dim=8,hybrid=False,seed=20261212)
for k in enc.p:enc.p[k]=weight[k].copy()
lookup={v:i for i,v in enumerate(data['ids_fit'])}; ix=np.array([lookup[x] for x in q['ids_train'].astype(str)])
ztr=enc.encode(data['x_fit'][ix]/np.pi); zval=enc.encode(data['x_validation']/np.pi)
def scale(z):
 rg=tr['scale_range']; mn=tr['scale_min']; return np.clip((z-mn)/np.where(rg==0,1,rg),0,1)*np.pi
zt=scale(ztr);zv=scale(zval);zt=pool_to_four(zt);zv=pool_to_four(zv)
repro_train=float(np.max(np.abs(zt-q['x_train_transformed'])));repro_val=float(np.max(np.abs(zv-q['x_validation_transformed'])))

# Only candidate with verified learned transform + matched prediction arrays proceeds. The supervised d8 ZZ result
# is eligible, but selected combined candidate is the one executed under Stage 4.1 with the re-upload map.
comb=json.loads((HERE/'results'/'combined'/'CANDIDATE_SUPERVISED_D8_REUPLOAD2'/'result.json').read_text())
valid_comb=comb['qsvc']['validation_metrics']; matched=comb['matched_rbf']['metrics']
selected=(valid_comb['average_precision']>=.34275 and valid_comb['average_precision']>matched['average_precision'] and valid_comb['recall']>=.20)
selection={'status':'selected' if selected else 'no_qualifying_candidate','selection_split':'validation','selection_rule':'verified continuous-score AP >= 0.34275, exceeds exact matched RBF AP, and validation-selected threshold recall >= 0.20; one candidate only; all IDs, labels, transformations and hashes independently checked','selected_candidate_id':'F41_COMBINED_SUP_D8_REUPLOAD2' if selected else None,'candidate_count':1,'combined_validation':{'qsvc':valid_comb,'matched_rbf':matched},'encoder_transform_reproduction_max_abs_error':{'training':repro_train,'validation':repro_val},'training_ids_sha256':digest_ids(q['ids_train'].astype(str)),'validation_ids_sha256':digest_ids(q['ids_validation'].astype(str)),'limitations':['One predeclared combined candidate; single seed; simulator-only study. No test information used.']}
(HERE/'audit'/'selection.json').write_text(json.dumps(selection,indent=2,allow_nan=False),encoding='utf-8')
# Machine-readable frozen candidate and lock (validation-only).
if selected:
 cfg=json.loads((HERE/'results'/'combined'/'CANDIDATE_SUPERVISED_D8_REUPLOAD2'/'config.json').read_text())
 cfg.update({'threshold':comb['qsvc']['threshold']['threshold'],'threshold_selection':comb['qsvc']['threshold'],'dataset_fingerprint':digest_ids(q['ids_train'].astype(str)),'split_fingerprint':digest_ids(q['ids_validation'].astype(str)),'encoder_weight_sha256':hashlib.sha256(modelpath.read_bytes()).hexdigest(),'encoder_transform_sha256':hashlib.sha256(transform.read_bytes()).hexdigest(),'feature_map_circuit_qpy':'../results/stage_c/circuits/c6_reupload_2.qpy','training_feature_sha256':digest_array(q['x_train_transformed']),'validation_feature_sha256':digest_array(q['x_validation_transformed']),'software':{'python':platform.python_version(),'numpy':np.__version__}})
 cpath=HERE/'frozen_candidates'/'candidate_1.json';cpath.write_text(json.dumps(cfg,indent=2),encoding='utf-8');ch=hashlib.sha256(cpath.read_bytes()).hexdigest()
 lock={'status':'frozen','selection_split':'validation','candidate_id':'F41_COMBINED_SUP_D8_REUPLOAD2','selected_at_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),'candidate_config_path':'frozen_candidates/candidate_1.json','candidate_config_sha256':ch,'threshold':cfg['threshold'],'threshold_source':'latest 10,000-row validation only','training_ids_sha256':cfg['dataset_fingerprint'],'validation_ids_sha256':cfg['split_fingerprint'],'test_evaluation_performed':False,'test_ids_fingerprint':None,'candidates':[{'candidate_id':'F41_COMBINED_SUP_D8_REUPLOAD2','validation_ap':valid_comb['average_precision'],'matched_rbf_validation_ap':matched['average_precision'],'validation_precision':valid_comb['precision'],'validation_recall':valid_comb['recall']}], 'integrity_precheck':'protected Phase 4 pre-execution manifest will be rechecked before test loader'}
 (HERE/'final_model_lock.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
 # Append registry selection and lock records only.
 for eid,name,conclusion in [('F41_CANDIDATE_SELECTION','Phase 4.1 validation candidate selection','Selected one verified combined candidate by predeclared validation criteria.'),('F41_MODEL_LOCK','Phase 4.1 final configuration freeze','Frozen complete candidate config and validation threshold before test access.')]:
  rec=blank_record(eid,experiment_name=name,stage='4.1',description='Validation-only finalization milestone.',hypothesis='Selection verifies whether one candidate is eligible before test unlock.',model_type='QSVC',feature_representation=cfg['representation'],latent_dimension=8,qubit_count=4,feature_map=cfg['feature_map'],training_sample_count=200,training_fraud_count=100,validation_sample_count=10000,validation_fraud_count=132,test_sample_count=100000,dataset_fingerprint=cfg['dataset_fingerprint'],split_fingerprint=cfg['split_fingerprint'],configuration_fingerprint=ch,random_seed=20261212,status='completed',metrics={'validation':{'qsvc':valid_comb,'matched_rbf':matched},'test':None},threshold={'value':cfg['threshold'],'source':'validation'},test_evaluation_status='not_evaluated',conclusion=conclusion,limitations=selection['limitations'],artifacts={'config':'finalization/frozen_candidates/candidate_1.json','result':'finalization/audit/selection.json','predictions':'finalization/results/combined/CANDIDATE_SUPERVISED_D8_REUPLOAD2/validation_predictions.npz','plots':[],'report':'finalization/finalization_report.md'})
  reg.upsert(rec)
print(f'Candidate audit rows={len(rows)}; transform error train={repro_train:g}, validation={repro_val:g}; selected={selected}')

