"""Paired test AP comparisons between quantum and same-representation RBF models."""
import json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
HERE=Path(__file__).resolve().parents[1]
run=HERE/'artifacts'/(sys.argv[1] if len(sys.argv)>1 else 'initial_retry1')
with np.load(run/'predictions.npz',allow_pickle=False) as p:
    y=p['y_test'].astype(np.int8)
    pairs={
      'autoencoder_representation':('Autoencoder + QSVC','Autoencoder + RBF SVM'),
      'latent_plus_error_representation':('Latent + reconstruction error + QSVC','Latent + reconstruction error + RBF SVM'),
      'fraud_aware_representation':('Fraud-aware Autoencoder + QSVC','Fraud-aware Autoencoder + RBF SVM'),
    }
    scores={k.replace(' ','_'):p[k.replace(' ','_')+'_test_scores'] for pair in pairs.values() for k in pair}
    pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0); rng=np.random.default_rng(20261214)
    out={}
    for label,(qname,rname) in pairs.items():
        q=scores[qname.replace(' ','_')]; c=scores[rname.replace(' ','_')]
        deltas=[]
        for _ in range(500):
            ix=np.concatenate((rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)))
            deltas.append(average_precision_score(y[ix],q[ix])-average_precision_score(y[ix],c[ix]))
        point=average_precision_score(y,q)-average_precision_score(y,c)
        out[label]={"qsvc_model":qname,"same_representation_rbf_model":rname,"test_ap_difference_qsvc_minus_rbf":float(point),
          "paired_stratified_bootstrap_replicates":len(deltas),"delta_ci95":[float(v) for v in np.quantile(deltas,[.025,.975])],
          "bootstrap_seed":20261214,"same_test_rows":True}
result=json.loads((run/'results.json').read_text(encoding='utf-8'))
result['paired_ap_bootstrap_quantum_vs_same_representation_rbf']=out
(run/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
