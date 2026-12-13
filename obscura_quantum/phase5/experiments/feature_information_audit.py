"""Development-only feature information and permutation audit; outer validation untouched."""
import json,hashlib,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import average_precision_score
from sklearn.feature_selection import mutual_info_classif
HERE=Path(__file__).resolve().parents[1];P=HERE.parent;sys.path.insert(0,str(P));sys.path.insert(0,str(P/'../src'))
from phase4.evaluation.data import digest_ids
src=np.load(HERE/'results/phase5_preprocessed.npz',allow_pickle=False);reps=np.load(HERE/'models/supervised_d8_outputs.npz',allow_pickle=False)
ytr=src['y_classifier_train'];ya=src['y_audit'];xtr=src['x_classifier_train'];xa=src['x_audit'];ztr=reps['z_train'];za=reps['z_audit'];rng=np.random.default_rng(20261212);names=['log_amount','amount_deviation','avg_amount_24h','txn_count_1h']
def audit(train,audit,features,labels):
 model=SVC(C=1,class_weight='balanced',gamma='scale');model.fit(train,labels);base=average_precision_score(ya,model.decision_function(audit));rows=[]
 for j,name in enumerate(features):
  vals=[]
  for _ in range(3):
   perm=rng.permutation(len(audit));xx=audit.copy();xx[:,j]=audit[perm,j];vals.append(base-average_precision_score(ya,model.decision_function(xx)))
  rows.append({'feature':name,'baseline_audit_ap':float(base),'permutation_ap_drop':float(np.mean(vals)),'permutation_std':float(np.std(vals))})
 return rows
orig=audit(xtr,xa,names,ytr);latent_names=[f'latent_{i}' for i in range(8)];latent=audit(ztr,za,latent_names,ytr)
# Mutual information and redundancy are descriptive calculations on core representation-training rows only.
rep=np.load(HERE/'results/phase5_preprocessed.npz',allow_pickle=False);xrep=rep['x_representation_train'];yrep=rep['y_representation_train'];zrep=reps['z_rep']
mi_x=mutual_info_classif(xrep,yrep,discrete_features=False,random_state=20261212);mi_z=mutual_info_classif(zrep,yrep,discrete_features=False,random_state=20261212)
cor=np.corrcoef(np.column_stack([xrep,zrep]),rowvar=False);fn=names+latent_names;groups=[]
for i in range(len(fn)):
 for j in range(i+1,len(fn)):
  if abs(cor[i,j])>=.90:groups.append({'feature_a':fn[i],'feature_b':fn[j],'correlation':float(cor[i,j])})
result={'scope':'development-only core train for MI/correlation and subsequent development audit block for permutation; outer validation excluded','original_feature_importance':orig,'latent_dimension_importance':latent,'mutual_information_core_only':{'original':{n:float(v) for n,v in zip(names,mi_x)},'latent':{n:float(v) for n,v in zip(latent_names,mi_z)}},'high_correlation_pairs_abs_ge_0_90':groups,'limitations':['Permutation importance is model- and sample-dependent, not causal. The latent feature model was trained on 500 classifier rows drawn from core train.','Phase 4.1 saved encoder cannot be evaluated out of sample here: its balanced training IDs span the prior full fit period and overlap this Phase 5 split. A Phase 5 encoder with same architecture was retrained using core-train-only data.']}
(HERE/'results/feature_information_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8');pd.DataFrame(orig).to_csv(HERE/'results/original_feature_importance.csv',index=False);pd.DataFrame(latent).to_csv(HERE/'results/latent_dimension_importance.csv',index=False)
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True);ax.bar([x['feature'] for x in orig],[x['permutation_ap_drop'] for x in orig]);ax.set_ylabel('Development audit AP decrease');ax.set_title('Original feature permutation importance (development only)');ax.tick_params(axis='x',rotation=25);fig.savefig(HERE/'plots/feature_importance.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True);ax.bar(latent_names,[x['permutation_ap_drop'] for x in latent]);ax.set_ylabel('Development audit AP decrease');ax.set_title('Supervised d8 latent permutation importance');fig.savefig(HERE/'plots/latent_importance.png',dpi=160);plt.close(fig)
print(json.dumps({'original':orig,'latent':latent},indent=2))
