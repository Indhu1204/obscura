"""Stage B: PCA, supervised and hybrid representations; validation only."""
from __future__ import annotations
import json,sys,time,os,hashlib
from pathlib import Path
import numpy as np,pandas as pd
import joblib
HERE=Path(__file__).resolve().parents[1];os.environ.setdefault('MPLBACKEND','Agg');os.environ.setdefault('MPLCONFIGDIR',str(HERE/'logs'/'matplotlib'))
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'src'))
from experiments.common import PHASE4,load_yaml,registry,make_record,persist_result
from evaluation.data import load_train_validation,training_indices,digest_ids
from evaluation.metrics import evaluate,select_threshold,thresholds_for_precision
from evaluation.quantum_cache import run_qsvc_validation,QuantumCache
from evaluation.leakage_checks import assert_disjoint_ids
from models.classical_baselines import build_rbf,fit_pca_features
from models.encoders import FraudEncoder
from models.quantum_feature_maps import build_feature_map,circuit_description
from models.representations import pool_to_four
from obscura_quantum.sampling import assert_identical_ids


def add_pair(rep_name,kind,dim,xtr,xval,ytr,ids_tr,ids_val,data,cfg,reg,cache,fmap,desc):
    root=PHASE4/'results'/'stage_b';outrows=[];threshold_min=cfg['experiment']['minimum_validation_precision']
    n=len(xtr)
    for modelname,modelkind in [(f'{rep_name} + RBF SVM','rbf'),(f'{rep_name} + QSVC','qsvc')]:
        eid=f'B_{kind.upper()}_D{dim or 0}_N{n}_'+('RBF' if modelkind=='rbf' else 'QSVC')
        outdir=root/eid
        if (outdir/'result.json').exists():
            old=json.loads((outdir/'result.json').read_text(encoding='utf-8'));outrows.append(old['summary_row']);continue
        cfg_run={**cfg['experiment'],'representation':rep_name,'representation_kind':kind,'latent_dim':dim,'training_rows':n,
            'training_id_sha256':digest_ids(ids_tr),'validation_id_sha256':digest_ids(ids_val),'mapped_dim':xtr.shape[1],
            'map':desc if modelkind=='qsvc' else None,'group_pool':'adjacent pairs mean' if dim==8 else None}
        eid_attempt=eid
        if any(r['experiment_id']==eid for r in reg.records):
            k=2
            while any(r['experiment_id']==eid+f'_ATTEMPT{k}' for r in reg.records):k+=1
            eid_attempt=eid+f'_ATTEMPT{k}';outdir=root/eid_attempt
        rec=make_record(eid_attempt,'B',name=modelname,description=f'{kind} representation to same four-angle features for matched RBF/QSVC.',
            hypothesis='A fraud-directed representation may improve validation fraud ranking.',model=modelname,representation=rep_name,latent=dim,
            qubits=4 if modelkind=='qsvc' else None,feature_map=desc if modelkind=='qsvc' else None,ntrain=n,nfraud=int(ytr.sum()),
            nval=len(data['y_validation']),nvalfraud=int(data['y_validation'].sum()),config=cfg_run,seed=cfg['experiment']['seed'],
            train_ids=ids_tr,val_ids=ids_val,status='incomplete',limitations=['Validation only; final test is locked until Stage D freeze.'])
        reg.upsert(rec)
        try:
            if modelkind=='rbf':
                model=build_rbf(cfg['experiment']['rbf_c'],'scale');t=time.perf_counter();model.fit(xtr,ytr);fit=time.perf_counter()-t
                import joblib
                outdir.mkdir(parents=True,exist_ok=True)
                model_path=outdir/'rbf_model.joblib'
                if not model_path.exists():joblib.dump(model,model_path)
                t=time.perf_counter();sv=model.decision_function(xval);pred=time.perf_counter()-t
                import psutil
                timing={'training_seconds':fit,'prediction_seconds':pred,'kernel_seconds':None,'peak_memory_bytes':int(getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss))}
                kd=None;cmeta=None
            else:
                qcfg={**cfg['experiment'],'aer_batch_size':512,'prediction_batch_rows':512,'seed':cfg['experiment']['seed'],
                    'map_id':'zz_full_r1','max_kernel_bytes':64*1024*1024}
                run=run_qsvc_validation(xtr,ytr,ids_tr,xval,ids_val,data['y_validation'],fmap,cache,qcfg)
                model=run['model'];sv=run['validation_scores'];timing=run['timing'];kd=run['kernel_diagnostics'];cmeta=run['cache']
                outdir.mkdir(parents=True,exist_ok=True)
                if not (outdir/'training_kernel.npy').exists():np.save(outdir/'training_kernel.npy',run['kernel'])
            threshold=select_threshold(data['y_validation'],sv,threshold_min)
            vm=evaluate(data['y_validation'],sv,threshold['threshold'])
            atp={t:{'selection':v,'validation_metrics':evaluate(data['y_validation'],sv,v['threshold']) if v['threshold'] is not None else None}
                for t,v in thresholds_for_precision(data['y_validation'],sv,[.8,.85,.9]).items()}
            result={'experiment_id':eid_attempt,'stage':'B','status':'completed','evaluation_split':'validation_only',
                'representation':rep_name,'representation_kind':kind,'latent_dim':dim,'training_rows':n,'training_fraud':int(ytr.sum()),
                'training_id_sha256':digest_ids(ids_tr),'validation_rows':len(data['y_validation']),'validation_fraud':int(data['y_validation'].sum()),
                'validation_id_sha256':digest_ids(ids_val),'transformed_feature_count':int(xtr.shape[1]),'validation_metrics':vm,
                'validation_recall_at_precision_targets':atp,'threshold_selection':threshold,'test_metrics':None,'test_evaluation_status':'not_evaluated',
                'timing':timing,'kernel_diagnostics':kd,'cache':cmeta,'config':cfg_run,
                'limitations':['Validation only; no Phase 4 test arrays or labels loaded.']}
            result['summary_row']={'experiment_id':eid_attempt,'representation':rep_name,'kind':kind,'latent_dim':dim,'model':modelkind,
                'training_rows':n,'validation_ap':vm['average_precision'],'precision':vm['precision'],'recall':vm['recall'],'f1':vm['f1'],
                'roc_auc':vm['roc_auc'],'training_seconds':timing.get('training_seconds',timing.get('fit_seconds')),
                'prediction_seconds':timing.get('prediction_seconds',timing.get('validation_prediction_seconds')),'kernel_seconds':timing.get('kernel_seconds'),
                'peak_memory_bytes':timing.get('peak_memory_bytes'),'threshold':threshold['threshold']}
            art=persist_result(eid_attempt,'stage_b',cfg_run,result,{'ids_train':ids_tr,'ids_validation':ids_val,
                'y_validation':data['y_validation'],'validation_scores':sv,'x_train_transformed':xtr,'x_validation_transformed':xval})
            rec.update({'metrics':{'validation':vm,'test':None},'runtime':timing,'threshold':{'value':threshold['threshold'],'source':'validation'},
                'status':'completed','test_evaluation_status':'not_evaluated','conclusion':f'Validation AP {vm["average_precision"]:.6f}; no test evaluation.',
                'artifacts':art})
            reg.upsert(rec);outrows.append(result['summary_row'])
        except Exception as exc:
            rec.update({'status':'failed','conclusion':'Representation/classifier run did not finish validation evaluation.',
                'limitations':rec['limitations']+[f'{type(exc).__name__}: {exc}']});reg.upsert(rec)
            print(f'FAILED {eid_attempt}: {type(exc).__name__}: {exc}',file=sys.stderr)
    return outrows


def main():
    cfg=load_yaml('representation_sweep.yaml');a_cfg=json.loads((PHASE4/'results'/'stage_a'/'training_size_comparison.json').read_text(encoding='utf-8'))
    qrows=[r for r in a_cfg['runs'] if r['model']=='Original QSVC']
    if not qrows:raise RuntimeError('Stage A has no completed QSVC runs')
    chosen=max(qrows,key=lambda r:(r['validation_ap'],-r['training_rows']))['training_rows']
    data=load_train_validation();ix=training_indices(data,chosen);xtr=data['x_fit'][ix];ytr=data['y_fit'][ix];ids=data['ids_fit'][ix]
    xval=data['x_validation'];idsval=data['ids_validation'];assert_disjoint_ids(ids,idsval)
    hist=load_yaml('baseline.yaml'); fmap=build_feature_map('zz_full_r1');desc=circuit_description('zz_full_r1')
    reg=registry();cache=QuantumCache(PHASE4/'results'/'cache');root=PHASE4/'results'/'stage_b';root.mkdir(parents=True,exist_ok=True)
    rows=[]
    # B1 original uses the exact Stage A size-selected record; no duplicate fit.
    original=[r for r in a_cfg['runs'] if r['training_rows']==chosen]
    for r in original:
        rows.append({'experiment_id':r['experiment_id'],'representation':'Original features','kind':'original','latent_dim':4,
            'model':'rbf' if r['model']=='Original RBF SVM' else 'qsvc','training_rows':chosen,
            'validation_ap':r['validation_ap'],'precision':r['validation_precision'],'recall':r['validation_recall'],
            'f1':r['validation_f1'],'roc_auc':r['validation_roc_auc'],'training_seconds':r['training_seconds'],
            'prediction_seconds':r['prediction_seconds'],'kernel_seconds':r['kernel_seconds'],
            'peak_memory_bytes':r['peak_memory_bytes'],'threshold':r['threshold']})
    # B2 PCA4 retains all input dimensions; PCA8 is not feasible with four actual features.
    p4tr,p4all,pca,scaler=fit_pca_features(xtr,np.vstack((xval,xval[:0])),4)
    p4val=scaler.transform(pca.transform(xval))
    pca_path=PHASE4/'models'/f'B_PCA_D4_N{chosen}.joblib';pca_path.parent.mkdir(parents=True,exist_ok=True)
    if not pca_path.exists():joblib.dump({'pca':pca,'scaler':scaler},pca_path)
    rows.extend(add_pair('PCA-4','pca',4,p4tr,p4val,ytr,ids,idsval,data,cfg,reg,cache,fmap,desc))
    skipped_cfg={**cfg['experiment'],'representation':'PCA-8','input_features':len(data['feature_names'])}
    eid='B_PCA_D8_N'+str(chosen)
    skip=make_record(eid,'B',name='PCA-8',description='Requested PCA dimensionality exceeds available feature rank.',
        hypothesis='PCA may preserve useful feature variation.',model='PCA',representation='PCA-8',latent=8,ntrain=chosen,nfraud=int(ytr.sum()),
        nval=len(data['y_validation']),nvalfraud=int(data['y_validation'].sum()),config=skipped_cfg,seed=cfg['experiment']['seed'],train_ids=ids,val_ids=idsval,
        status='skipped',limitations=['Only four original numeric features are available; PCA cannot produce eight components without fabricated/expanded inputs.'])
    skip['conclusion']='Skipped as mathematically unsupported by the supplied four-column feature matrix.';reg.upsert(skip)
    for kind in ('supervised','hybrid'):
        for dim in (4,8):
            repname=f'{kind.title()} encoder d={dim}'
            eid=f'B_{kind.upper()}_D{dim}_N{chosen}'
            enc_cfg={**cfg['experiment'],'kind':kind,'latent_dim':dim,'training_rows':chosen,'training_ids_sha256':digest_ids(ids),
                'hidden_dim':cfg['experiment']['hidden_dim'],'internal_validation_fraction':cfg['experiment']['internal_validation_fraction']}
            enc_id=eid+'_ENCODER'
            rec=make_record(enc_id,'B',name=repname+' encoder',description='Train-only supervised representation with internal training holdback.',
                hypothesis='Fraud-directed latent coordinates can improve validation ranking.',model='NumPy fraud-aware MLP encoder',representation=repname,latent=dim,
                ntrain=chosen,nfraud=int(ytr.sum()),nval=len(data['y_validation']),nvalfraud=int(data['y_validation'].sum()),config=enc_cfg,
                seed=cfg['experiment']['seed'],train_ids=ids,val_ids=idsval,status='incomplete',limitations=['Internal holdback is carved from training IDs; final validation/test labels are not encoder targets.'])
            reg.upsert(rec)
            try:
                ixtr,ixhold=train_test_split(np.arange(chosen),test_size=cfg['experiment']['internal_validation_fraction'],random_state=cfg['experiment']['seed'],stratify=ytr)
                enc=FraudEncoder(input_dim=4,hidden_dim=cfg['experiment']['hidden_dim'],latent_dim=dim,hybrid=(kind=='hybrid'),
                    seed=cfg['experiment']['seed'],learning_rate=cfg['experiment']['learning_rate'],l2=cfg['experiment']['l2'],
                    reconstruction_weight=cfg['experiment']['hybrid_reconstruction_weight'])
                fit=enc.fit(xtr[ixtr]/np.pi,ytr[ixtr],xtr[ixhold]/np.pi,ytr[ixhold],epochs=cfg['experiment']['max_epochs'],
                    batch_size=cfg['experiment']['batch_size'],patience=cfg['experiment']['patience'],seed=cfg['experiment']['seed'])
                models_dir=PHASE4/'models';models_dir.mkdir(exist_ok=True)
                wpath=models_dir/f'{enc_id}.npz';enc.save(wpath,kind=kind,latent_dim=dim,seed=cfg['experiment']['seed'],config=enc_cfg)
                ztrain=enc.encode(xtr/np.pi);zval=enc.encode(xval/np.pi)
                zscale=MinMaxScaler(feature_range=(0.0,np.pi),clip=True).fit(ztrain)
                ztrain=zscale.transform(ztrain);zval=zscale.transform(zval)
                if dim==8:
                    # Pairwise averaging uses every learned coordinate and returns four qubit/classical inputs.
                    ztrain=pool_to_four(ztrain);zval=pool_to_four(zval)
                np.savez(models_dir/f'{enc_id}_transform.npz',scale_min=zscale.data_min_,scale_range=zscale.data_range_,
                    holdout_ids=ids[ixhold],fit_ids=ids[ixtr],latent_dim=np.asarray(dim))
                result={'experiment_id':enc_id,'stage':'B','status':'completed','kind':kind,'latent_dim':dim,
                    'architecture':f'4-{cfg["experiment"]["hidden_dim"]}-{dim}-fraud-head'+('-decoder4' if kind=='hybrid' else ''),
                    'training_ids':{'gradient_fit':ids[ixtr].astype(str).tolist(),'early_stop_holdout':ids[ixhold].astype(str).tolist()},
                    'training_class_counts':{'gradient_fraud':int(ytr[ixtr].sum()),'holdout_fraud':int(ytr[ixhold].sum())},
                    'fit':fit,'test_evaluation_status':'not_evaluated','weights_path':str(wpath.relative_to(PHASE4)).replace('\\','/')}
                ep=PHASE4/'results'/'stage_b'/enc_id;ep.mkdir(parents=True,exist_ok=True)
                (ep/'config.yaml').write_text(__import__('yaml').safe_dump(enc_cfg,sort_keys=False),encoding='utf-8')
                (ep/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
                rec.update({'status':'completed','conclusion':f'Encoder selected epoch {fit["best_epoch"]} on internal training holdback.',
                    'runtime':{'training_seconds':fit['training_seconds'],'prediction_seconds':None,'kernel_seconds':None,'peak_memory_bytes':None},
                    'artifacts':{'config':str((ep/'config.yaml').relative_to(PHASE4)).replace('\\','/'),'result':str((ep/'result.json').relative_to(PHASE4)).replace('\\','/'),
                        'predictions':None,'plots':[],'report':None}});reg.upsert(rec)
                rows.extend(add_pair(repname,kind,dim,ztrain,zval,ytr,ids,idsval,data,cfg,reg,cache,fmap,desc))
            except Exception as exc:
                rec.update({'status':'failed','conclusion':'Encoder fit or representation export failed.',
                    'limitations':rec['limitations']+[f'{type(exc).__name__}: {exc}']});reg.upsert(rec)
                print(f'FAILED {enc_id}: {type(exc).__name__}: {exc}',file=sys.stderr)
    summary={'stage':'B','evaluation_split':'validation_only','selected_training_rows':int(chosen),'runs':rows,
        'skipped':[{'representation':'PCA-8','reason':'Only four source features are available.'}],
        'selection_rule_for_training_rows':'Highest Stage A QSVC validation AP; ties prefer smaller n.','test_evaluated':False}
    (root/'representation_comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    pd.DataFrame(rows).to_csv(root/'representation_comparison.csv',index=False)
    if rows:
        fig,ax=plt.subplots(figsize=(11,5),constrained_layout=True)
        for model in ('rbf','qsvc'):
            subset=[r for r in rows if r.get('model')==model]
            ax.bar([r['representation']+'\n'+str(r.get('latent_dim')) for r in subset], [r['validation_ap'] for r in subset],label=model,alpha=.8)
        ax.set_ylabel('Validation AP');ax.set_title('Stage B representation comparison — test not opened');ax.tick_params(axis='x',rotation=35);ax.legend();ax.grid(axis='y',alpha=.25)
        fig.savefig(PHASE4/'plots'/'stage_b_representation_ap.png',dpi=180);plt.close(fig)
    (root/'stage_report.md').write_text('# Stage B — representation sweep\n\nAll comparisons use the same Stage-A-selected classifier rows, latest 10k validation IDs, and four angle inputs after train-fitted transforms. PCA(8) is skipped because input rank is four. The test set was not loaded.\n',encoding='utf-8')
    reg.export();print(f'Stage B finished: {len(rows)} classifier comparisons on validation only; train rows={chosen}.')
if __name__=='__main__':main()
