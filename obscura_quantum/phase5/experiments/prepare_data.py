"""Create an isolated chronological Phase 5 split from the prior fit partition only."""
import json,sys,hashlib
from pathlib import Path
import numpy as np,joblib,yaml
HERE=Path(__file__).resolve().parents[1];QROOT=HERE.parent;sys.path.insert(0,str(QROOT/'src'))
from obscura_quantum.preprocessing import AnglePreprocessor
from obscura_quantum.chronological_features import FEATURES
from obscura_quantum.sampling import nested_evenly_spaced_class_sample
from sklearn.model_selection import train_test_split

cfg=yaml.safe_load((HERE/'configs/phase5.yaml').read_text(encoding='utf-8-sig'))
with np.load(QROOT/'artifacts/chronological_features.npz',allow_pickle=False) as d:
 raw=d['x_fit'];y=d['y_fit'].astype(np.int8);ids=d['ids_fit'].astype(str);times=d['time_fit'].astype(str);names=d['feature_names'].astype(str).tolist()
n=len(y);a=int(n*.8);b=int(n*.9);ix_core=np.arange(a);ix_audit=np.arange(a,b);ix_val=np.arange(b,n)
# Last 10k rows within the Phase 5 validation block are the registered outer validation set.
ix_val_eval=ix_val[-10000:]
if not (times[ix_core[-1]]<times[ix_audit[0]]<=times[ix_audit[-1]]<times[ix_val[0]]):raise RuntimeError('Chronological split boundaries invalid')
prep=AnglePreprocessor(.01,.99).fit(raw[ix_core]);xcore=prep.transform(raw[ix_core]);xaudit=prep.transform(raw[ix_audit]);xval=prep.transform(raw[ix_val_eval])
# Balanced classifier sample is nested/evenly spaced and restricted to core training.
train_local=nested_evenly_spaced_class_sample(y[ix_core],250);tr_ids=ids[ix_core][train_local]
# Representer pool is evenly spaced across core training rows; all labels are core-only.
rep_local=np.linspace(0,len(ix_core)-1,20000,dtype=int);rep_ix=ix_core[rep_local]
manifest={'phase5_protocol':'fit partition only; no prior validation/test rows loaded','source_fit_rows':n,'source_fit_fraud':int(y.sum()),'core_train_rows':len(ix_core),'core_train_fraud':int(y[ix_core].sum()),'development_audit_rows':len(ix_audit),'development_audit_fraud':int(y[ix_audit].sum()),'validation_block_rows':len(ix_val),'validation_block_fraud':int(y[ix_val].sum()),'outer_validation_rows':len(ix_val_eval),'outer_validation_fraud':int(y[ix_val_eval].sum()),'time_ranges':{'core_train':[str(times[ix_core[0]]),str(times[ix_core[-1]])],'development_audit':[str(times[ix_audit[0]]),str(times[ix_audit[-1]])],'validation_block':[str(times[ix_val[0]]),str(times[ix_val[-1]])],'outer_validation':[str(times[ix_val_eval[0]]),str(times[ix_val_eval[-1]])]},'feature_names':names,'preprocessor':prep.metadata(tuple(names)),'classifier_train_rows':len(train_local),'classifier_train_fraud':int(y[ix_core][train_local].sum()),'training_ids_sha256':hashlib.sha256('\n'.join(tr_ids).encode()).hexdigest(),'core_ids_sha256':hashlib.sha256('\n'.join(ids[ix_core]).encode()).hexdigest(),'audit_ids_sha256':hashlib.sha256('\n'.join(ids[ix_audit]).encode()).hexdigest(),'validation_ids_sha256':hashlib.sha256('\n'.join(ids[ix_val_eval]).encode()).hexdigest(),'representation_learning_rows':len(rep_ix),'representation_learning_fraud':int(y[rep_ix].sum()),'test_gate':'blocked: no new chronological future data beyond existing Phase 4.1 test period'}
out=HERE/'results';out.mkdir(exist_ok=True);(out/'data_split_audit.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');np.savez_compressed(out/'phase5_split_ids.npz',ids_core=ids[ix_core],times_core=times[ix_core],ids_classifier_train=tr_ids,ids_development_audit=ids[ix_audit],y_development_audit=y[ix_audit],times_development_audit=times[ix_audit],ids_validation=ids[ix_val_eval],y_validation=y[ix_val_eval],times_validation=times[ix_val_eval],classifier_train_indices=ix_core[train_local],representation_indices=rep_ix)
joblib.dump(prep,out/'phase5_preprocessor.joblib');np.savez_compressed(out/'phase5_preprocessed.npz',x_classifier_train=xcore[train_local],y_classifier_train=y[ix_core][train_local],ids_classifier_train=tr_ids,x_representation_train=prep.transform(raw[rep_ix]),y_representation_train=y[rep_ix],ids_representation_train=ids[rep_ix],x_audit=xaudit[-10000:],y_audit=y[ix_audit][-10000:],ids_audit=ids[ix_audit][-10000:],x_validation=xval,y_validation=y[ix_val_eval],ids_validation=ids[ix_val_eval])
print(json.dumps(manifest,indent=2))
