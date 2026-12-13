"""Stage A: original feature RBF/QSVC training-size sweep; validation only."""
from __future__ import annotations
import json,sys,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
import os
HERE=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'logs'/'matplotlib'))
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'src'))
from experiments.common import PHASE4,load_yaml,registry,make_record,persist_result
from evaluation.data import load_train_validation,training_indices,digest_ids,digest_array,load_historical_baseline
from evaluation.metrics import evaluate,select_threshold,thresholds_for_precision
from evaluation.quantum_cache import run_qsvc_validation,QuantumCache
from models.classical_baselines import build_rbf
from models.quantum_feature_maps import build_feature_map,circuit_description
from obscura_quantum.sampling import assert_identical_ids
from sklearn.metrics import average_precision_score
import psutil


def main():
    cfg=load_yaml('data_sweep.yaml');base=load_yaml('baseline.yaml');seed=cfg['experiment']['seed']
    data=load_train_validation();hist=load_historical_baseline();reg=registry();root=PHASE4/'results'/'stage_a';root.mkdir(parents=True,exist_ok=True)
    fmap=build_feature_map('zz_full_r1');desc=circuit_description('zz_full_r1');cache=QuantumCache(PHASE4/'results'/'cache')
    rows=[];prec_target=cfg['experiment']['minimum_validation_precision']
    for n in cfg['experiment']['training_sizes']:
        ix=training_indices(data,n);xtr=data['x_fit'][ix];ytr=data['y_fit'][ix];idtr=data['ids_fit'][ix]
        assert_identical_ids(idtr,data['ids_fit'][ix]);
        if len(np.unique(ytr))!=2:raise ValueError(f'n={n} lacks both classes')
        if n>200:
            baseix=training_indices(data,200)
            if not set(data['ids_fit'][baseix]).issubset(set(idtr)):raise ValueError(f'n={n} is not nested over baseline')
        idsval=data['ids_validation'];xval=data['x_validation'];yval=data['y_validation']
        pair_id=f'A_ORIGINAL_N{n}_SEED{seed}'
        pair_cfg={**cfg['experiment'],'n_train':int(n),'feature_names':data['feature_names'],'preprocessor':'unchanged Phase 2.5 fit partition transform',
            'training_id_sha256':digest_ids(idtr),'validation_id_sha256':digest_ids(idsval),'circuit':desc}
        for model_name,kind in [('Original RBF SVM','rbf'),('Original QSVC','qsvc')]:
            eid=pair_id+'_'+('RBF' if kind=='rbf' else 'QSVC')
            outdir=root/eid
            if (outdir/'result.json').exists():
                result=json.loads((outdir/'result.json').read_text(encoding='utf-8'))
                vm=result['validation_metrics'];tm=result['timing']
                rows.append({'experiment_id':eid,'model':model_name,'training_rows':n,'fraud_rows':result['training_fraud'],
                    'validation_ap':vm['average_precision'],'validation_precision':vm['precision'],'validation_recall':vm['recall'],
                    'validation_f1':vm['f1'],'validation_roc_auc':vm['roc_auc'],
                    'training_seconds':tm.get('training_seconds',tm.get('fit_seconds')),'prediction_seconds':tm['prediction_seconds'] if 'prediction_seconds' in tm else tm.get('validation_prediction_seconds'),
                    'kernel_seconds':tm.get('kernel_seconds'),'peak_memory_bytes':tm.get('peak_memory_bytes'),
                    'threshold':result['threshold_selection']['threshold'],
                    'baseline_validation_score_max_abs_diff':result.get('historical_200_validation_max_abs_score_difference')})
                continue
            previous=[r for r in reg.records if r['experiment_id']==eid]
            if previous:
                attempt=2
                while any(r['experiment_id']==eid+f'_ATTEMPT{attempt}' for r in reg.records):attempt+=1
                eid=eid+f'_ATTEMPT{attempt}'
                outdir=root/eid
            rec=make_record(eid,'A',name=model_name+f' training size {n}',description='Original four Phase 2.5 features and preprocessing; training-size effect measured on validation only.',
                hypothesis='Additional balanced historical labels may improve QSVC and RBF ranking.',model=model_name,representation='original four Phase 2.5 behavior features',
                qubits=4 if kind=='qsvc' else None,feature_map=desc if kind=='qsvc' else None,ntrain=n,nfraud=int(ytr.sum()),
                nval=len(yval),nvalfraud=int(yval.sum()),config=pair_cfg,seed=seed,train_ids=idtr,val_ids=idsval,status='incomplete',
                limitations=['No Phase 4 test rows or labels are loaded in Stage A.'])
            reg.upsert(rec)
            try:
                before=psutil.Process().memory_info().rss
                if kind=='rbf':
                    model=build_rbf(cfg['experiment']['rbf_c'],cfg['experiment']['rbf_gamma'])
                    t=time.perf_counter();model.fit(xtr,ytr);fit=time.perf_counter()-t
                    t=time.perf_counter();sv=model.decision_function(xval);pred=time.perf_counter()-t
                    timing={'training_seconds':fit,'prediction_seconds':pred,'kernel_seconds':None,
                      'peak_memory_bytes':int(getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss)),'rss_before_bytes':before}
                    diag=None;cachemeta=None
                else:
                    qc={**cfg['budget'],'aer_batch_size':cfg['budget']['aer_batch_size'],
                        'prediction_batch_rows':cfg['budget']['prediction_batch_rows'],'seed':seed,'map_id':'zz_full_r1','max_kernel_bytes':cfg['budget']['max_kernel_bytes']}
                    run=run_qsvc_validation(xtr,ytr,idtr,xval,idsval,yval,fmap,cache,qc)
                    model=run['model'];sv=run['validation_scores'];timing=run['timing'];diag=run['kernel_diagnostics'];cachemeta=run['cache']
                    kpath=outdir/'training_kernel.npy';outdir.mkdir(parents=True,exist_ok=True)
                    if not kpath.exists():np.save(kpath,run['kernel'])
                threshold=select_threshold(yval,sv,prec_target)
                vm=evaluate(yval,sv,threshold['threshold'])
                recall_targets={target:{'validation_metric':evaluate(yval,sv,entry['threshold']) if entry['threshold'] is not None else None,**entry}
                    for target,entry in thresholds_for_precision(yval,sv,cfg['experiment'].get('precision_targets',[.8,.85,.9])).items()}
                if n==200:
                    key='Original_RBF_SVM_val_scores' if kind=='rbf' else 'Original_QSVC_val_scores'
                    maxdiff=float(np.max(np.abs(sv-hist[key])))
                else:maxdiff=None
                result={'experiment_id':eid,'stage':'A','status':'completed','evaluation_split':'validation_only',
                    'training_rows':int(n),'training_fraud':int(ytr.sum()),'training_legitimate':int(len(ytr)-ytr.sum()),
                    'training_start':str(data['time_fit'][ix[0]]),'training_end':str(data['time_fit'][ix[-1]]),
                    'training_id_sha256':digest_ids(idtr),'validation_rows':len(yval),'validation_fraud':int(yval.sum()),
                    'validation_id_sha256':digest_ids(idsval),'validation_metrics':vm,'threshold_selection':threshold,
                    'validation_recall_at_precision_targets':recall_targets,'test_metrics':None,'test_evaluation_status':'not_evaluated',
                    'timing':timing,'kernel_diagnostics':diag,'cache':cachemeta,'historical_200_validation_max_abs_score_difference':maxdiff,
                    'config':pair_cfg,'limitations':['Validation metric only; no test arrays or labels read.']}
                result['summary_row']={'experiment_id':eid,'model':model_name,'training_rows':n,'fraud_rows':int(ytr.sum()),
                    'validation_ap':vm['average_precision'],'validation_precision':vm['precision'],'validation_recall':vm['recall'],
                    'validation_f1':vm['f1'],'validation_roc_auc':vm['roc_auc'],
                    'training_seconds':timing.get('training_seconds',timing.get('fit_seconds')),
                    'prediction_seconds':timing.get('prediction_seconds',timing.get('validation_prediction_seconds')),
                    'kernel_seconds':timing.get('kernel_seconds'),'peak_memory_bytes':timing.get('peak_memory_bytes'),
                    'threshold':threshold['threshold'],'baseline_validation_score_max_abs_diff':maxdiff}
                arrays={'ids_train':idtr,'ids_validation':idsval,'y_validation':yval,'validation_scores':sv}
                art=persist_result(eid,'stage_a',pair_cfg,result,arrays)
                rec.update({'metrics':{'validation':vm,'test':None},'runtime':timing,'threshold':{'value':threshold['threshold'],'source':'validation'},
                    'status':'completed','test_evaluation_status':'not_evaluated','conclusion':f"Validation AP {vm['average_precision']:.6f}; test intentionally unopened.",
                    'artifacts':art})
                reg.upsert(rec)
                rows.append(result['summary_row'])
            except Exception as exc:
                rec.update({'status':'failed','conclusion':'Stage A fit/scoring failed before a complete validation result.',
                    'limitations':rec['limitations']+[f'{type(exc).__name__}: {exc}']})
                reg.upsert(rec)
                print(f'FAILED {eid}: {type(exc).__name__}: {exc}',file=sys.stderr)
    summary={'stage':'A','evaluation_split':'validation_only','runs':rows,'test_evaluated':False}
    (root/'training_size_comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    pd.DataFrame(rows).to_csv(root/'training_size_comparison.csv',index=False)
    if rows:
        fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
        for model in ('Original RBF SVM','Original QSVC'):
            subset=[r for r in rows if r['model']==model]
            ax.plot([r['training_rows'] for r in subset],[r['validation_ap'] for r in subset],marker='o',label=model)
        ax.axhline(.32275,color='black',linestyle=':',label='Historical RBF test AP (not same split)')
        ax.set(xlabel='Classifier training transactions',ylabel='Validation average precision',title='Stage A — validation AP only');ax.grid(alpha=.25);ax.legend()
        p='plots/stage_a_ap_vs_training_size.png';fig.savefig(PHASE4/p,dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
        for model in ('Original RBF SVM','Original QSVC'):
            subset=[r for r in rows if r['model']==model]
            ax.plot([r['training_rows'] for r in subset],[r['training_seconds']+ (r['kernel_seconds'] or 0) for r in subset],marker='o',label=model)
        ax.set(xlabel='Classifier training transactions',ylabel='Fit + kernel seconds',title='Stage A — measured training/kernel time');ax.grid(alpha=.25);ax.legend()
        p='plots/stage_a_runtime_vs_training_size.png';fig.savefig(PHASE4/p,dpi=180);plt.close(fig)
    (root/'stage_report.md').write_text('# Stage A — training-size sweep\n\nAll metrics are on the latest 10,000 validation transactions. Test arrays/labels were not loaded. See the CSV/JSON for per-model details. The historical test AP guide line is not directly comparable to validation AP.\n',encoding='utf-8')
    reg.export();print(f'Stage A finished: {len(rows)} model/size records; validation only.')
if __name__=='__main__':main()
