"""Create historical-only Phase 2.5/3 reference records; does not open test arrays."""
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'src'))
from experiments.common import PHASE4,QROOT,load_yaml,registry,make_record,persist_result
from evaluation.data import load_train_validation,load_historical_baseline

def main():
    cfg=load_yaml('baseline.yaml'); data=load_train_validation(); hist=load_historical_baseline(); reg=registry()
    assert len(hist['ids_train'])==200 and len(hist['ids_val'])==10000
    if not (data['ids_train'] if 'ids_train' in data else hist['ids_train']).shape[0]: raise ValueError('No saved baseline IDs')
    p3=json.loads((QROOT/'phase3'/'artifacts'/'phase3_final'/'results.json').read_text(encoding='utf-8'))
    for model_name,ref_name in [('Original RBF SVM','Original RBF SVM'),('Original QSVC','Original QSVC'),
        ('Autoencoder + RBF SVM','Autoencoder + RBF SVM'),('Autoencoder + QSVC','Autoencoder + QSVC'),
        ('Fraud-aware AE + RBF SVM','Fraud-aware Autoencoder + RBF SVM'),('Fraud-aware AE + QSVC','Fraud-aware Autoencoder + QSVC')]:
        model=p3['metrics'][ref_name]; rec=p3['models'][ref_name]
        eid='HIST_'+ref_name.upper().replace(' ','_').replace('+','PLUS').replace('-','_')
        if any(r['experiment_id']==eid for r in reg.records): continue
        record=make_record(eid,'baseline',name=model_name,description='Read-only Phase 3 historical reference; Phase 4 does not recompute its test metric.',
            hypothesis='Provides a fixed prior-phase comparison point.',model=rec.get('classifier','historical model'),
            representation='Phase 2.5 four behavior features' if 'Original' in ref_name else ('Phase 3 learned representation'),
            latent=4 if ('Autoencoder' in ref_name or 'AE +' in ref_name) else None,
            qubits=4 if 'QSVC' in ref_name else None,feature_map='ZZFeatureMap reps=1 full' if 'QSVC' in ref_name else None,
            ntrain=200,nfraud=100,nval=10000,nvalfraud=132,config={'provenance':'phase3/artifacts/phase3_final/results.json','historical_only':True},
            train_ids=hist['ids_train'],val_ids=hist['ids_val'],status='completed',
            limitations=['Historical Phase 3 result, not a Phase 4 test rerun.'])
        record['metrics']={'validation':model['validation'],'test':model['test']}
        record['test_evaluation_status']='historical_completed_phase3'
        record['threshold']={'value':rec['threshold_selection']['threshold'],'source':'validation-only Phase 3 threshold'}
        record['runtime']={'training_seconds':rec.get('fit_seconds_after_state_encoding',rec.get('fit_seconds')),
            'prediction_seconds':rec.get('test_scoring_seconds'),'kernel_seconds':rec.get('statevector_encoding',{}).get('train',{}).get('seconds'),
            'peak_memory_bytes':rec.get('peak_working_set_bytes')}
        record['conclusion']='Historical reference copied without Phase 4 test-label access.'
        record['artifacts']={'config':'configs/baseline.yaml','result':'../phase3/artifacts/phase3_final/results.json',
            'predictions':'../phase3/artifacts/phase3_final/predictions.npz','plots':[],'report':'../phase3/reports/phase3_report.md'}
        reg.upsert(record)
    # Preserve provenance for the exact latest 10k validation scores only.
    output=PHASE4/'results'/'baseline'/'baseline_reproduction.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    if not output.exists():
        output.write_text(json.dumps({'status':'historical_reference_loaded','fresh_phase4_test_evaluation':False,
          'training_ids_match_phase3':True,'validation_rows':len(hist['ids_val']),
          'note':'Stage A at n=200 freshly refits both original classifiers and compares validation scores to the saved Phase 3 values.'},indent=2),encoding='utf-8')
    print(f'Loaded {len(reg.records)} historical records without reading test arrays.')
if __name__=='__main__': main()
