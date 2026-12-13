"""Phase 4 read-only data views. Test arrays have a separate gated loader."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import joblib,numpy as np
from obscura_quantum.sampling import nested_evenly_spaced_class_sample
from evaluation.leakage_checks import assert_chronological,assert_disjoint_ids

WORKSPACE=Path(__file__).resolve().parents[2].parent
QROOT=WORKSPACE/'obscura_quantum'
FEATURES=QROOT/'artifacts'/'chronological_features.npz'
SAMPLES=QROOT/'phase3'/'artifacts'/'phase3_final'/'predictions.npz'
PHASE3_RESULTS=QROOT/'phase3'/'artifacts'/'phase3_final'/'results.json'
PREPROCESSOR=QROOT/'artifacts'/'feature_preprocessor.joblib'

def digest_ids(values):
    a=np.asarray(values).astype(str)
    return hashlib.sha256('\n'.join(a.tolist()).encode()).hexdigest()

def digest_array(values):
    a=np.ascontiguousarray(values)
    return hashlib.sha256(a.view(np.uint8)).hexdigest()

def load_train_validation():
    with np.load(FEATURES,allow_pickle=False) as d:
        xfit=d['x_fit']; yfit=d['y_fit'].astype(np.int8); idsfit=d['ids_fit'].astype(str); tfit=d['time_fit'].astype(str)
        xval=d['x_validation']; yval=d['y_validation'].astype(np.int8); idsval=d['ids_validation'].astype(str); tval=d['time_validation'].astype(str)
        names=d['feature_names'].astype(str).tolist()
    assert_chronological(tfit,'fit'); assert_chronological(tval,'validation'); assert_disjoint_ids(idsfit,idsval)
    prep=joblib.load(PREPROCESSOR)
    return {'x_fit':prep.transform(xfit),'y_fit':yfit,'ids_fit':idsfit,'time_fit':tfit,
        'x_validation':prep.transform(xval[-10000:]),'y_validation':yval[-10000:],
        'ids_validation':idsval[-10000:],'time_validation':tval[-10000:],
        'feature_names':names,'preprocessor':prep}

def load_historical_baseline():
    # Load only Phase 3 train/validation IDs/scores; test labels/predictions are not read here.
    with np.load(SAMPLES,allow_pickle=False) as p:
        return {k:p[k].copy() for k in ('ids_train','ids_val','y_val','Original_RBF_SVM_val_scores','Original_QSVC_val_scores')}

def load_test_after_freeze(freeze_marker):
    from evaluation.leakage_checks import require_frozen_selection
    require_frozen_selection(freeze_marker)
    with np.load(FEATURES,allow_pickle=False) as d:
        raw=d['x_test'][:100000]; y=d['y_test'][:100000].astype(np.int8)
        ids=d['ids_test'][:100000].astype(str); times=d['time_test'][:100000].astype(str)
    assert_chronological(times,'test')
    return {'x_test':joblib.load(PREPROCESSOR).transform(raw),'y_test':y,'ids_test':ids,'time_test':times}

def training_indices(data,n):
    if n==200:
        hist=load_historical_baseline()
        ids=hist['ids_train'].astype(str)
        lut={v:i for i,v in enumerate(data['ids_fit'])}
        ix=np.array([lut[v] for v in ids],dtype=np.int64)
        return ix
    if n%2: raise ValueError('Nested balanced classifier size must be even')
    return nested_evenly_spaced_class_sample(data['y_fit'],n//2)

def fingerprints(data,train_ids=None):
    ids=data['ids_fit'] if train_ids is None else train_ids
    return {'fit_ids_sha256':digest_ids(ids),'validation_ids_sha256':digest_ids(data['ids_validation']),
        'validation_feature_sha256':digest_array(data['x_validation']),
        'source_feature_names':data['feature_names'],'validation_rows':len(data['ids_validation'])}
