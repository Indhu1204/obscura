"""Stage C: controlled four-qubit feature-map comparison, validation only."""
from __future__ import annotations
import json,sys,time,os,io
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parents[1];os.environ.setdefault('MPLBACKEND','Agg');os.environ.setdefault('MPLCONFIGDIR',str(HERE/'logs'/'matplotlib'))
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qiskit import qpy
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'src'))
from experiments.common import PHASE4,load_yaml,registry,make_record,persist_result
from evaluation.data import load_train_validation,training_indices,digest_ids
from evaluation.metrics import evaluate,select_threshold,thresholds_for_precision
from evaluation.quantum_cache import run_qsvc_validation,QuantumCache
from evaluation.kernel_diagnostics import diagnose
from models.classical_baselines import build_rbf
from models.quantum_feature_maps import build_feature_map,circuit_description


def save_circuit(kind,qc):
    d=PHASE4/'results'/'stage_c'/'circuits';d.mkdir(parents=True,exist_ok=True)
    qpath=d/f'{kind}.qpy'
    if not qpath.exists():
        with qpath.open('wb') as f:qpy.dump(qc,f)
    diagram=PHASE4/'plots'/f'circuit_{kind}.png'
    if not diagram.exists():
        try:
            fig=qc.draw(output='mpl',fold=-1);fig.savefig(diagram,dpi=180,bbox_inches='tight');plt.close(fig)
        except Exception:
            (d/f'{kind}.txt').write_text(str(qc.draw(output='text',fold=-1)),encoding='utf-8')
    return {'qpy':str(qpath.relative_to(PHASE4)).replace('\\','/'),'diagram':str(diagram.relative_to(PHASE4)).replace('\\','/') if diagram.exists() else str((d/f'{kind}.txt').relative_to(PHASE4)).replace('\\','/')}


def main():
    cfg=load_yaml('quantum_circuit_sweep.yaml');data=load_train_validation();ix=training_indices(data,200)
    xtr=data['x_fit'][ix];ytr=data['y_fit'][ix];idtr=data['ids_fit'][ix];xval=data['x_validation'];idsval=data['ids_validation'];yval=data['y_validation']
    reg=registry();cache=QuantumCache(PHASE4/'results'/'cache');root=PHASE4/'results'/'stage_c';root.mkdir(parents=True,exist_ok=True)
    runrows=[];minp=cfg['experiment']['minimum_validation_precision']
    # Original RBF comparator is exactly the Stage A n=200 model and scores.
    a_path=PHASE4/'results'/'stage_a'/'training_size_comparison.json';aj=json.loads(a_path.read_text(encoding='utf-8'))
    rb=[r for r in aj['runs'] if r['training_rows']==200 and r['model']=='Original RBF SVM'][0]
    rbf_id=rb['experiment_id'];rbf_dir=PHASE4/'results'/'stage_a'/rbf_id
    rbf_saved=np.load(rbf_dir/'predictions.npz',allow_pickle=False)
    common_rbf={'validation_ap':rb['validation_ap'],'precision':rb['validation_precision'],'recall':rb['validation_recall'],
        'f1':rb['validation_f1'],'roc_auc':rb['validation_roc_auc'],'threshold':rb['threshold']}
    rbf_rec=make_record('C_RBF_ORIGINAL_N200','C',name='Matched original-feature RBF SVM',description='Exact Stage A n=200 RBF validation result reused for all circuit controls.',
        hypothesis='Reference classical model for controlled circuit comparisons.',model='RBF SVM',representation='original four Phase 2.5 features',
        ntrain=200,nfraud=int(ytr.sum()),nval=len(yval),nvalfraud=int(yval.sum()),config=cfg['experiment'],seed=cfg['experiment']['seed'],
        train_ids=idtr,val_ids=idsval,status='completed',limitations=['Alias of Stage A original RBF; no duplicate fit.'])
    rbf_rec.update({'metrics':{'validation':{'average_precision':common_rbf['validation_ap'],'precision':common_rbf['precision'],
        'recall':common_rbf['recall'],'f1':common_rbf['f1'],'roc_auc':common_rbf['roc_auc']},'test':None},
        'threshold':{'value':common_rbf['threshold'],'source':'validation'},'test_evaluation_status':'not_evaluated',
        'conclusion':'Common validation comparator; identical training and validation IDs for each map.',
        'artifacts':{'config':'configs/quantum_circuit_sweep.yaml','result':f'results/stage_a/{rbf_id}/result.json',
            'predictions':f'results/stage_a/{rbf_id}/predictions.npz','plots':[],'report':None}})
    reg.upsert(rbf_rec)
    map_cfgs=cfg['experiment']['maps']
    for spec in map_cfgs:
        kind=spec['id'];eid='C_'+kind.upper()
        if spec.get('duplicate_of'):
            target='C_'+spec['duplicate_of'].upper()
            rec=make_record(eid,'C',name=kind,description='Configuration is exactly identical to an already executed circuit.',
                hypothesis='No independent comparison is needed for duplicate gate configuration.',model='QSVC',representation='original four features',
                latent=4,qubits=4,feature_map=spec,ntrain=200,nfraud=int(ytr.sum()),nval=len(yval),nvalfraud=int(yval.sum()),
                config=spec,seed=cfg['experiment']['seed'],train_ids=idtr,val_ids=idsval,status='skipped',
                limitations=[f'Exact duplicate of {target}; the shared result is used once, with no second simulator run.'])
            rec['conclusion']=f'Duplicate alias for {target}; no separate computation.'
            rec['artifacts']={'config':'configs/quantum_circuit_sweep.yaml','result':f'results/stage_c/{target}/result.json',
                'predictions':f'results/stage_c/{target}/predictions.npz','plots':[],'report':None}
            reg.upsert(rec);continue
        outdir=root/eid
        if (outdir/'result.json').exists():
            old=json.loads((outdir/'result.json').read_text(encoding='utf-8'));runrows.append(old['summary_row']);continue
        qc=build_feature_map(('zz_full_r1' if spec['entanglement']=='full' and spec['reps']==1 else ('zz_linear_r1' if spec['entanglement']=='linear' else 'zz_full_r2')) if spec['kind']=='zz' else {'rotation':'ry_rz_ring','reupload':'reupload_2'}[spec['kind']])
        desc={**circuit_description({'zz':'zz_full_r1','rotation':'ry_rz_ring','reupload':'reupload_2'}[spec['kind']]),'experiment_id':kind,
            'depth':int(qc.depth()),'gate_counts':{str(k):int(v) for k,v in qc.count_ops().items()},'qubit_count':qc.num_qubits,
            'parameter_count':len(qc.parameters),'input_mapping':'each mapped Phase2.5 feature angle is [0,pi]; every map binds all four inputs'}
        c_art=save_circuit(kind,qc)
        cfg_run={**cfg['experiment'],'selected_map':spec,'circuit_description':desc,'training_id_sha256':digest_ids(idtr),'validation_id_sha256':digest_ids(idsval)}
        rec=make_record(eid,'C',name=kind,description='Four-qubit quantum feature-map control on original Phase 2.5 representation.',
            hypothesis='Entanglement topology, repetitions, or re-uploading may change QSVC validation ranking.',model='QSVC',representation='original four Phase 2.5 features',
            latent=4,qubits=4,feature_map=desc,ntrain=200,nfraud=int(ytr.sum()),nval=len(yval),nvalfraud=int(yval.sum()),config=cfg_run,
            seed=cfg['experiment']['seed'],train_ids=idtr,val_ids=idsval,status='incomplete',limitations=['Validation only; test window remains locked until Stage D.'])
        reg.upsert(rec)
        try:
            qcfg={**cfg['budget'],'aer_batch_size':cfg['budget']['aer_batch_size'],'prediction_batch_rows':cfg['budget']['prediction_batch_rows'],
                'seed':cfg['experiment']['seed'],'map_id':kind,'max_kernel_bytes':cfg['budget']['max_kernel_bytes']}
            q=run_qsvc_validation(xtr,ytr,idtr,xval,idsval,yval,qc,cache,qcfg)
            threshold=select_threshold(yval,q['validation_scores'],minp);vm=evaluate(yval,q['validation_scores'],threshold['threshold'])
            targets={t:{'selection':v,'metrics':evaluate(yval,q['validation_scores'],v['threshold']) if v['threshold'] is not None else None}
                for t,v in thresholds_for_precision(yval,q['validation_scores'],[.8,.85,.9]).items()}
            # Kernel matrix PSD diagnostics are recorded as computed; no silent repair.
            result={'experiment_id':eid,'stage':'C','status':'completed','evaluation_split':'validation_only','circuit':desc,
                'training_rows':200,'training_fraud':int(ytr.sum()),'training_id_sha256':digest_ids(idtr),'validation_rows':len(yval),
                'validation_fraud':int(yval.sum()),'validation_id_sha256':digest_ids(idsval),'validation_metrics':vm,
                'validation_recall_at_precision_targets':targets,'threshold_selection':threshold,'matched_rbf_validation':common_rbf,
                'quantum_minus_rbf_validation_ap':float(vm['average_precision']-common_rbf['validation_ap']),
                'kernel_diagnostics':q['kernel_diagnostics'],'timing':q['timing'],'cache':q['cache'],
                'test_metrics':None,'test_evaluation_status':'not_evaluated','config':cfg_run,
                'limitations':['No test arrays or labels read; Stage C is validation-only.']}
            result['summary_row']={'experiment_id':eid,'circuit_id':kind,'validation_ap':vm['average_precision'],
                'matched_rbf_validation_ap':common_rbf['validation_ap'],'ap_delta_vs_rbf':result['quantum_minus_rbf_validation_ap'],
                'precision':vm['precision'],'recall':vm['recall'],'f1':vm['f1'],'roc_auc':vm['roc_auc'],
                'kernel_seconds':q['timing']['kernel_seconds'],'encoding_seconds':q['timing']['state_encoding_seconds'],
                'fit_seconds':q['timing']['fit_seconds'],'prediction_seconds':q['timing']['validation_prediction_seconds'],
                'peak_memory_bytes':q['timing']['peak_memory_bytes'],'min_eigenvalue':q['kernel_diagnostics']['min_eigenvalue'],
                'symmetric':q['kernel_diagnostics']['symmetric'],'psd_within_tolerance':q['kernel_diagnostics']['positive_semidefinite_within_tolerance'],
                'circuit_depth':desc['depth'],'gate_counts':desc['gate_counts']}
            arrays={'ids_train':idtr,'ids_validation':idsval,'y_validation':yval,'validation_scores':q['validation_scores']}
            art=persist_result(eid,'stage_c',cfg_run,result,arrays,plots=[c_art['diagram']])
            if not (outdir/'training_kernel.npy').exists():np.save(outdir/'training_kernel.npy',q['kernel'])
            rec.update({'metrics':{'validation':vm,'test':None},'runtime':q['timing'],'threshold':{'value':threshold['threshold'],'source':'validation'},
                'test_evaluation_status':'not_evaluated','status':'completed','conclusion':f'Validation AP {vm["average_precision"]:.6f}; AP delta vs same-feature RBF {result["quantum_minus_rbf_validation_ap"]:+.6f}.',
                'artifacts':art});reg.upsert(rec);runrows.append(result['summary_row'])
        except Exception as exc:
            rec.update({'status':'failed','conclusion':'Quantum map execution or validation evaluation failed; no classical fallback used.',
                'limitations':rec['limitations']+[f'{type(exc).__name__}: {exc}']});reg.upsert(rec)
            print(f'FAILED {eid}: {type(exc).__name__}: {exc}',file=sys.stderr)
    summary={'stage':'C','evaluation_split':'validation_only','runs':runrows,'test_evaluated':False,
        'duplicate_circuit':'C3 aliases C1 and is not counted as an independent execution.'}
    (root/'circuit_comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    pd.DataFrame(runrows).to_csv(root/'circuit_comparison.csv',index=False)
    if runrows:
        fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True);ax.bar([r['circuit_id'] for r in runrows],[r['validation_ap'] for r in runrows])
        ax.axhline(common_rbf['validation_ap'],color='red',ls='--',label='Matched RBF validation AP');ax.set_ylabel('Validation AP');ax.set_title('Stage C — feature-map comparison; validation only');ax.grid(axis='y',alpha=.25);ax.legend()
        fig.savefig(PHASE4/'plots'/'stage_c_circuit_ap.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True);ax.bar([r['circuit_id'] for r in runrows],[r['encoding_seconds']+r['kernel_seconds'] for r in runrows])
        ax.set_ylabel('State encoding + Gram kernel seconds');ax.set_title('Stage C — measured quantum runtime');ax.grid(axis='y',alpha=.25)
        fig.savefig(PHASE4/'plots'/'stage_c_runtime.png',dpi=180);plt.close(fig)
    (root/'stage_report.md').write_text('# Stage C — quantum feature-map sweep\n\nControlled circuit comparisons use four original angles and n=200. All metrics are validation-only. C3 is an exact duplicate of C1 and is recorded as an alias/skip. The full matrix diagnostics were measured without PSD correction.\n',encoding='utf-8')
    reg.export();print(f'Stage C finished: {len(runrows)} unique circuits on validation only.')
if __name__=='__main__':main()

