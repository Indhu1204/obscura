"""Train Phase 5-only encoders on core development rows and export fixed 4/2-angle variants."""
import json,sys,hashlib
from pathlib import Path
import numpy as np,joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
HERE=Path(__file__).resolve().parents[1];QROOT=HERE.parent;sys.path.insert(0,str(QROOT));sys.path.insert(0,str(QROOT/'src'))
from phase4.models.encoders import FraudEncoder
from phase4.models.representations import pool_to_four

src=np.load(HERE/'results'/'phase5_preprocessed.npz',allow_pickle=False); split=np.load(HERE/'results'/'phase5_split_ids.npz',allow_pickle=False)
xrep=src['x_representation_train'];yrep=src['y_representation_train'];xtr=src['x_classifier_train'];xval=src['x_validation'];xa=src['x_audit'];ytr=src['y_classifier_train']
# Train encoders on one deterministic 20k chronological core sample; labels/holdout are core-only.
encoders={}; configs={}
for kind,dim in [('supervised',8),('supervised',2),('hybrid',4)]:
 key=f'{kind}_d{dim}';fitix,holdix=train_test_split(np.arange(len(yrep)),test_size=.2,random_state=20261212,stratify=yrep)
 enc=FraudEncoder(input_dim=4,hidden_dim=16,latent_dim=dim,hybrid=(kind=='hybrid'),seed=20261212,learning_rate=.005,l2=1e-4,reconstruction_weight=.5)
 fit=enc.fit(xrep[fitix]/np.pi,yrep[fitix],xrep[holdix]/np.pi,yrep[holdix],epochs=80,batch_size=128,patience=8,seed=20261212)
 weight=HERE/'models'/f'{key}.npz';weight.parent.mkdir(exist_ok=True);enc.save(weight,phase=5,seed=20261212,kind=kind,latent_dim=dim,fit_ids_sha256=hashlib.sha256('\n'.join(src['ids_representation_train'][fitix].astype(str)).encode()).hexdigest())
 zfit=enc.encode(xrep[fitix]/np.pi);sc=MinMaxScaler((0,np.pi),clip=True).fit(zfit);zrep=sc.transform(enc.encode(xrep/np.pi));ztr=sc.transform(enc.encode(xtr/np.pi));zval=sc.transform(enc.encode(xval/np.pi));za=sc.transform(enc.encode(xa/np.pi))
 joblib.dump(sc,HERE/'models'/f'{key}_scaler.joblib')
 np.savez_compressed(HERE/'models'/f'{key}_outputs.npz',z_rep=zrep,z_train=ztr,z_validation=zval,z_audit=za,fit_ids=src['ids_representation_train'][fitix],holdout_ids=src['ids_representation_train'][holdix])
 encoders[key]={'fit':fit,'weights':f'models/{key}.npz','scaler':f'models/{key}_scaler.joblib','fit_ids_sha256':hashlib.sha256('\n'.join(src['ids_representation_train'][fitix].astype(str)).encode()).hexdigest(),'holdout_ids_sha256':hashlib.sha256('\n'.join(src['ids_representation_train'][holdix].astype(str)).encode()).hexdigest()}

# Preliminary selected features from Stage A development-only permutation importances (written by audit script).
imp=json.loads((HERE/'results'/'feature_information_audit.json').read_text())['original_feature_importance'];top2=[r['feature'] for r in sorted(imp,key=lambda r:r['permutation_ap_drop'],reverse=True)[:2]];names=['log_amount','amount_deviation','avg_amount_24h','txn_count_1h'];idx=[names.index(n) for n in top2];other=[i for i in range(4) if i not in idx]
z8=np.load(HERE/'models'/'supervised_d8_outputs.npz',allow_pickle=False);z2=np.load(HERE/'models'/'supervised_d2_outputs.npz',allow_pickle=False);hy=np.load(HERE/'models'/'hybrid_d4_outputs.npz',allow_pickle=False)
# Train-only PCA transforms are fitted on encoder representation-learning rows, never audit/outer validation.
base8=z8['z_rep']; concat=np.concatenate([xrep,base8],axis=1); pca12=PCA(n_components=4,random_state=20261212).fit(concat)
rem=np.concatenate([xrep[:,other],base8],axis=1); pca_rem=PCA(n_components=2,random_state=20261212).fit(rem)
joblib.dump(pca12,HERE/'models'/'pca_original_plus_latent12_to4.joblib');joblib.dump(pca_rem,HERE/'models'/'pca_partial10_to2.joblib')
def make(x,z8a,z2a,hya,mode):
 if mode=='original_4':return x.copy()
 if mode=='supervised_latent8_pooled4':return pool_to_four(z8a)
 if mode=='original_plus_latent8_pca4':return pca12.transform(np.concatenate([x,z8a],axis=1))
 if mode=='selected2_plus_supervised_latent2':return np.concatenate([x[:,idx],z2a],axis=1)
 if mode=='selected2_plus_pca2_of_remaining_original_and_latent':return np.concatenate([x[:,idx],pca_rem.transform(np.concatenate([x[:,other],z8a],axis=1))],axis=1)
 if mode=='fraud_aware_hybrid4':return hya.copy()
 if mode=='feature_selection_top2':return x[:,idx].copy()
 raise ValueError(mode)
out={'feature_order':names,'selected_features':top2,'representations':{},'encoder_training':encoders}
for mode in ['original_4','supervised_latent8_pooled4','original_plus_latent8_pca4','selected2_plus_supervised_latent2','selected2_plus_pca2_of_remaining_original_and_latent','fraud_aware_hybrid4','feature_selection_top2']:
 def zpick(f,dim):return f['z_'+dim]
 vals=(make(xtr,z8['z_train'],z2['z_train'],hy['z_train'],mode),make(xval,z8['z_validation'],z2['z_validation'],hy['z_validation'],mode),make(xa,z8['z_audit'],z2['z_audit'],hy['z_audit'],mode))
 out['representations'][mode]={'dimension':vals[0].shape[1],'feature_order':top2 if mode=='feature_selection_top2' else (['raw-selected:'+n for n in top2]+(['supervised-latent:'+str(i) for i in range(2)] if mode=='selected2_plus_supervised_latent2' else [])),'transformation':'documented in phase5_methodology.md','training_feature_sha256':hashlib.sha256(vals[0].tobytes()).hexdigest()}
 np.savez_compressed(HERE/'results'/f'{mode}.npz',x_train=vals[0],x_validation=vals[1],x_audit=vals[2])
out['top_features_source']='development_audit block only';(HERE/'results'/'representation_manifest.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(out['representations'],indent=2))

