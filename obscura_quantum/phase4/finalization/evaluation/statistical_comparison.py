"""Paired 3-day moving-block bootstrap for frozen test scores."""
import json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
HERE=Path(__file__).resolve().parents[1]; PHASE=HERE.parent;sys.path.insert(0,str(PHASE));sys.path.insert(0,str(PHASE.parent/'src'))
from evaluation.data import load_test_after_freeze
lockp=HERE/'final_model_lock.json';test=load_test_after_freeze(lockp);ids=test['ids_test']; y=test['y_test']; day=np.asarray(test['time_test']).astype('datetime64[D]')
# Convert time values to chronological contiguous day blocks; retain actual test row order.
starts=np.r_[0,np.flatnonzero(day[1:]!=day[:-1])+1,len(day)];groups=[np.arange(starts[i],starts[i+1]) for i in range(len(starts)-1)]
if len(groups)<4:raise RuntimeError('Too few chronological days for 3-day moving block bootstrap')
resdir=HERE/'results'/'final_test'/'frozen_candidate';p=np.load(resdir/'test_predictions.npz',allow_pickle=False)
q=p['Optimized_QSVC'];orig=p['Original_RBF_SVM'];matched=p['Matched_RBF_SVM'];rng=np.random.default_rng(20261213);B=2000;L=3;deltas={'optimized_qsvc_minus_original_rbf':[],'optimized_qsvc_minus_matched_rbf':[]};skipped=0
for b in range(B):
 chosen=[]
 while len(chosen)<len(groups):
  st=int(rng.integers(0,len(groups)))
  chosen.extend([(st+j)%len(groups) for j in range(L)])
 chosen=chosen[:len(groups)];ix=np.concatenate([groups[i] for i in chosen]);yb=y[ix]
 if yb.sum()==0 or yb.sum()==len(yb):skipped+=1;continue
 apq=average_precision_score(yb,q[ix]);apo=average_precision_score(yb,orig[ix]);apm=average_precision_score(yb,matched[ix])
 deltas['optimized_qsvc_minus_original_rbf'].append(float(apq-apo));deltas['optimized_qsvc_minus_matched_rbf'].append(float(apq-apm))
summary={'method':'paired chronological moving-block bootstrap over contiguous 3-calendar-day blocks','block_length_days':L,'rationale':'Preserves short-range temporal dependence across adjacent calendar days; blocks are sampled in circular chronological order and concatenated to original test-day count.','replicates_requested':B,'replicates_used':len(next(iter(deltas.values()))),'replicates_skipped_no_class_variation':skipped,'seed':20261213,'test_rows':len(y),'test_fraud':int(y.sum()),'test_id_sha256':__import__('hashlib').sha256('\n'.join(ids.astype(str)).encode()).hexdigest(),'comparisons':{}}
for k,v in deltas.items():
 a=np.asarray(v);summary['comparisons'][k]={'mean_ap_difference':float(a.mean()),'percentile_95_ci':[float(np.quantile(a,.025)),float(np.quantile(a,.975))],'fraction_qsvc_better':float(np.mean(a>0)),'fraction_tied':float(np.mean(a==0)),'fraction_qsvc_worse':float(np.mean(a<0))}
out=HERE/'results'/'bootstrap';out.mkdir(exist_ok=True);(out/'paired_block_bootstrap.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8');np.savez_compressed(out/'paired_ap_differences.npz',**{k:np.asarray(v) for k,v in deltas.items()})
print(json.dumps(summary,indent=2))
