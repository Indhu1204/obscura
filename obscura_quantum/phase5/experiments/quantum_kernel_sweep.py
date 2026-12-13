"""Small controlled Stage C map sweep on two Stage B leading representations."""
import json,sys,time,hashlib,traceback
from pathlib import Path
import numpy as np,psutil
from qiskit.circuit.library import zz_feature_map
HERE=Path(__file__).resolve().parents[1];Q=HERE.parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(Q));sys.path.insert(0,str(Q/'phase4'));sys.path.insert(0,str(Q/'src'))
from tracking.registry import Registry,new_record
from phase4.models.quantum_feature_maps import build_feature_map,circuit_description
from phase4.evaluation.quantum_cache import QuantumCache,run_qsvc_validation
from phase4.evaluation.metrics import evaluate,select_threshold
D=np.load(HERE/'results/phase5_preprocessed.npz',allow_pickle=False);sids=np.load(HERE/'results/phase5_split_ids.npz',allow_pickle=False);cache=QuantumCache(HERE/'results/cache');reg=Registry(HERE);splitmeta=json.loads((HERE/'results/data_split_audit.json').read_text())
models={'reupload_2':build_feature_map('reupload_2'),'zz_full_r1':zz_feature_map(feature_dimension=4,reps=1,entanglement='full',insert_barriers=True),'zz_linear_r1':zz_feature_map(feature_dimension=4,reps=1,entanglement='linear',insert_barriers=True),'ry_rz_ring':build_feature_map('ry_rz_ring')}
reps=['selected2_plus_supervised_latent2','original_4'];runs=[]
for rep in reps:
 arr=np.load(HERE/'results'/f'{rep}.npz',allow_pickle=False);xtr=arr['x_train'];xv=arr['x_validation'];ytr=D['y_classifier_train'];yv=D['y_validation'];ids=sids['ids_classifier_train'].astype(str);idv=D['ids_validation'].astype(str)
 rbf=json.loads((HERE/'results/stage_b'/f'P5_B_{rep.upper()}_RBF'/'result.json').read_text())
 for mapname,qc in models.items():
  # Stage B has already measured reupload for these exact representations and IDs.
  if mapname=='reupload_2':
   source=json.loads((HERE/'results/stage_b'/f'P5_B_{rep.upper()}_QSVC'/'result.json').read_text())
   row={'experiment_id':f'P5_C_{rep.upper()}_{mapname.upper()}','status':'completed','representation':rep,'feature_dimension':4,'feature_map':mapname,'validation_metrics':source['validation_metrics'],'threshold_selection':source['threshold_selection'],'runtime':source['runtime'],'kernel_diagnostics':source['kernel_diagnostics'],'matched_rbf_ap':rbf['validation_metrics']['average_precision'],'validation_ids_sha256':splitmeta['validation_ids_sha256'],'training_ids_sha256':splitmeta['training_ids_sha256'],'reused_stage_b_result':True}
   runs.append(row);continue
  eid=f'P5_C_{rep.upper()}_{mapname.upper()}';folder=HERE/'results'/'stage_c'/eid;folder.mkdir(parents=True,exist_ok=True)
  try:
   cfg={'map_id':f'phase5_{rep}_{mapname}','seed':20261212,'aer_batch_size':512,'prediction_batch_rows':512,'max_kernel_bytes':64*1024*1024}
   q=run_qsvc_validation(xtr,ytr,ids,xv,idv,yv,qc,cache,cfg);threshold=select_threshold(yv,q['validation_scores'],.85);met=evaluate(yv,q['validation_scores'],threshold['threshold'])
   result={'experiment_id':eid,'status':'completed','split':'phase5_validation_only','representation':rep,'feature_dimension':4,'feature_map':mapname,'qubits':4,'circuit_depth':int(qc.depth()),'gate_counts':{str(k):int(v) for k,v in qc.count_ops().items()},'training_ids_sha256':splitmeta['training_ids_sha256'],'validation_ids_sha256':splitmeta['validation_ids_sha256'],'validation_metrics':met,'threshold_selection':threshold,'matched_rbf_ap':rbf['validation_metrics']['average_precision'],'ap_delta_vs_matched_rbf':float(met['average_precision']-rbf['validation_metrics']['average_precision']),'kernel_diagnostics':q['kernel_diagnostics'],'runtime':q['timing'],'memory_bytes':q['timing']['peak_memory_bytes'],'test_metrics':None,'limitations':['Only Phase 5 core-train and outer validation were read.']}
   np.savez_compressed(folder/'predictions.npz',ids_train=ids,ids_validation=idv,y_validation=yv,x_train=xtr,x_validation=xv,scores=q['validation_scores'])
   (folder/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');runs.append(result)
   reg.add(new_record(eid,'C',status='completed',split_id=hashlib.sha256((splitmeta['training_ids_sha256']+splitmeta['validation_ids_sha256']).encode()).hexdigest(),representation=rep,feature_names=[],feature_dimension=4,model_type='QSVC',circuit_configuration={'name':mapname,'qubits':4,'depth':qc.depth(),'gates':result['gate_counts']},hyperparameters=cfg,metrics_validation=met,runtime=q['timing'],memory_bytes=q['timing']['peak_memory_bytes'],reproducibility={'seed':20261212,'training_ids_sha256':splitmeta['training_ids_sha256'],'validation_ids_sha256':splitmeta['validation_ids_sha256']},artifact_paths={'result':str((folder/'result.json').relative_to(HERE)),'predictions':str((folder/'predictions.npz').relative_to(HERE))},interpretation=f'AP {met["average_precision"]:.6f}; matched RBF AP {rbf["validation_metrics"]["average_precision"]:.6f}.',failure_reason=None))
   print(eid,met['average_precision'],result['ap_delta_vs_matched_rbf'])
  except Exception as e:
   run={'experiment_id':eid,'status':'failed','reason':f'{type(e).__name__}: {e}'};runs.append(run);rid=f'{eid}_FAILED';reg.add(new_record(rid,'C',status='failed',representation=rep,feature_dimension=4,model_type='QSVC',failure_reason=run['reason'],interpretation='No fallback model substituted.'));traceback.print_exc()
(HERE/'results/stage_c_comparison.json').write_text(json.dumps({'runs':runs,'test_evaluated':False},indent=2,allow_nan=False),encoding='utf-8')

