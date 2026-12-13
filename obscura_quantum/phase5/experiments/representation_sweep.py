"""Controlled Stage B representation comparison with exact matched inputs."""
import json,sys,time,hashlib,traceback
from pathlib import Path
import numpy as np,joblib,psutil
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler
from qiskit.circuit.library import zz_feature_map
HERE=Path(__file__).resolve().parents[1];QROOT=HERE.parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(QROOT));sys.path.insert(0,str(QROOT.parent));sys.path.insert(0,str(QROOT/'phase4'));sys.path.insert(0,str(QROOT/'src'))
from tracking.registry import Registry,new_record
from phase4.evaluation.metrics import evaluate,select_threshold,thresholds_for_precision
from phase4.evaluation.quantum_cache import QuantumCache,run_qsvc_validation
from phase4.models.quantum_feature_maps import build_feature_map
from phase4.evaluation.kernel_diagnostics import diagnose

split=json.loads((HERE/'results/data_split_audit.json').read_text());data=np.load(HERE/'results/phase5_preprocessed.npz',allow_pickle=False);reg=Registry(HERE)
map4=build_feature_map('reupload_2');map2=zz_feature_map(feature_dimension=2,reps=1,entanglement='linear',insert_barriers=True)
configs=[('original_4',4,['log_amount','amount_deviation','avg_amount_24h','txn_count_1h']),('supervised_latent8_pooled4',4,['pooled(latent_0,1)','pooled(latent_2,3)','pooled(latent_4,5)','pooled(latent_6,7)']),('original_plus_latent8_pca4',4,['PCA0','PCA1','PCA2','PCA3']),('selected2_plus_supervised_latent2',4,['avg_amount_24h','log_amount','latent_0','latent_1']),('selected2_plus_pca2_of_remaining_original_and_latent',4,['avg_amount_24h','log_amount','PCA0','PCA1']),('fraud_aware_hybrid4',4,['hybrid_latent_0','hybrid_latent_1','hybrid_latent_2','hybrid_latent_3']),('feature_selection_top2',2,['avg_amount_24h','log_amount'])]
cache=QuantumCache(HERE/'results/cache');summary=[]
for rep,dim,names in configs:
 try:
  arrays=np.load(HERE/'results'/f'{rep}.npz',allow_pickle=False);xt=arrays['x_train'];xv=arrays['x_validation'];xa=arrays['x_audit']
  # Every representation is explicitly mapped to [0,pi] using classifier-training values only.
  if rep not in ('original_4','supervised_latent8_pooled4','selected2_plus_supervised_latent2','fraud_aware_hybrid4','feature_selection_top2'):
   scaler=MinMaxScaler((0,np.pi),clip=True).fit(xt);xt=scaler.transform(xt);xv=scaler.transform(xv);xa=scaler.transform(xa);joblib.dump(scaler,HERE/'models'/f'{rep}_angle_scaler.joblib')
  fmap=map4 if dim==4 else map2
  for model_kind in ('rbf','qsvc'):
   eid=f'P5_B_{rep.upper()}_{model_kind.upper()}';resdir=HERE/'results'/'stage_b'/eid;resdir.mkdir(parents=True,exist_ok=True)
   train=data['y_classifier_train'];yval=data['y_validation'];ids_train=data['ids_classifier_train'].astype(str);ids_val=data['ids_validation'].astype(str)
   start=time.perf_counter()
   if model_kind=='rbf':
    model=SVC(C=1,class_weight='balanced',gamma='scale');model.fit(xt,train);fit=time.perf_counter()-start;t=time.perf_counter();scores=model.decision_function(xv);predtime=time.perf_counter()-t;kernel_time=None;kd=None
   else:
    qcfg={'map_id':f'phase5_{rep}_reupload' if dim==4 else 'phase5_top2_zzlinear','seed':20261212,'aer_batch_size':512,'prediction_batch_rows':512,'max_kernel_bytes':64*1024*1024}
    run=run_qsvc_validation(xt,train,ids_train,xv,ids_val,yval,fmap,cache,qcfg);scores=run['validation_scores'];fit=run['timing']['fit_seconds'];predtime=run['timing']['validation_prediction_seconds'];kernel_time=run['timing']['kernel_seconds'];kd=run['kernel_diagnostics']
   threshold=select_threshold(yval,scores,.85);metrics=evaluate(yval,scores,threshold['threshold']);targets=thresholds_for_precision(yval,scores,[.8,.85,.9]);
   auditscores=(model.decision_function(xa) if model_kind=='rbf' else None)
   mem=psutil.Process().memory_info().rss;np.savez_compressed(resdir/'predictions.npz',ids_train=ids_train,ids_validation=ids_val,y_validation=yval,x_train=xt,x_validation=xv,scores=scores,binary_predictions=(scores>=threshold['threshold']).astype('int8'),ids_audit=data['ids_audit'].astype(str),y_audit=data['y_audit'],audit_scores=auditscores if auditscores is not None else np.array([],dtype=float))
   result={'experiment_id':eid,'status':'completed','split':'phase5_validation_only','representation':rep,'feature_dimension':dim,'feature_names':names,'training_ids_sha256':split['training_ids_sha256'],'validation_ids_sha256':split['validation_ids_sha256'],'validation_metrics':metrics,'recall_at_precision':targets,'threshold_selection':threshold,'matched_pair_id':f'P5_B_{rep.upper()}_'+('QSVC' if model_kind=='rbf' else 'RBF'),'kernel_diagnostics':kd,'runtime':{'fit_seconds':fit,'prediction_seconds':predtime,'kernel_seconds':kernel_time},'memory_bytes':int(mem),'test_metrics':None,'test_evaluation_status':'not_evaluated','configuration':{'C':1,'class_weight':'balanced','gamma':'scale' if model_kind=='rbf' else None,'feature_map':'reupload_2, four qubits' if dim==4 and model_kind=='qsvc' else ('2q ZZFeatureMap reps=1 linear' if model_kind=='qsvc' else None),'angle_mapping':'[0,pi] train-fitted scaler if required'},'limitations':['Only core-train data and Phase 5 outer validation; no old validation/test partition accessed.']}
   (resdir/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8');np.save(resdir/'scores.npy',scores)
   rec=new_record(eid,'B',status='completed',split_id=hashlib.sha256((split['training_ids_sha256']+split['validation_ids_sha256']).encode()).hexdigest(),representation=rep,feature_names=names,feature_dimension=dim,model_type=model_kind.upper(),circuit_configuration=result['configuration']['feature_map'],hyperparameters=result['configuration'],metrics_validation=metrics,runtime=result['runtime'],memory_bytes=int(mem),reproducibility={'seed':20261212,'training_ids_sha256':split['training_ids_sha256'],'validation_ids_sha256':split['validation_ids_sha256'],'threshold_source':'Phase 5 validation'},artifact_paths={'result':str((resdir/'result.json').relative_to(HERE)),'predictions':str((resdir/'predictions.npz').relative_to(HERE)),'config':'configs/phase5.yaml'},interpretation=f'Validation AP {metrics["average_precision"]:.6f}; test not evaluated.',failure_reason=None);reg.add(rec)
   summary.append(result);print(eid,metrics['average_precision'],metrics['precision'],metrics['recall'])
 except Exception as exc:
  eid=f'P5_B_{rep.upper()}_FAILED';rec=new_record(eid,'B',status='failed',representation=rep,feature_dimension=dim,model_type='QSVC/RBF pair',failure_reason=f'{type(exc).__name__}: {exc}',interpretation='Candidate run failed; no metrics substituted.');
  if not any(r['experiment_id']==eid for r in reg.records):reg.add(rec)
  print('FAILED',rep,type(exc).__name__,exc);traceback.print_exc()
(HERE/'results/stage_b_comparison.json').write_text(json.dumps({'evaluation_split':'phase5 validation only','runs':summary},indent=2,allow_nan=False),encoding='utf-8')



