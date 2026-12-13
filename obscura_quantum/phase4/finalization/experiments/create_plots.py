import json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parents[1];PHASE=HERE.parent;sys.path.insert(0,str(PHASE))
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
base=HERE/'results'/'final_test'/'frozen_candidate';p=np.load(base/'test_predictions.npz',allow_pickle=False);met=json.loads((base/'test_metrics.json').read_text());boot=json.loads((HERE/'results'/'bootstrap'/'paired_block_bootstrap.json').read_text());out=HERE/'plots';out.mkdir(exist_ok=True)
models=['Original RBF SVM','Original QSVC','Optimized QSVC','Matched RBF SVM'];keys=[m.replace(' ','_') for m in models];names=['Original RBF','Original QSVC','Optimized QSVC','Matched RBF']
fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True);ax.bar(names,[met['models'][m]['average_precision'] for m in models],color=['#4472c4','#999999','#70ad47','#ed7d31']);ax.axhline(.32275,color='black',ls='--',label='Historical RBF AP 0.32275');ax.set_ylabel('Test average precision');ax.set_title('Frozen 100k test comparison');ax.legend();fig.savefig(out/'final_test_comparison.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,6),constrained_layout=True)
for m,k in zip(models,keys):
 pr,re,_=precision_recall_curve(p['y_test'],p[k]);ax.plot(re,pr,label=m,alpha=.85)
ax.set_xlabel('Recall');ax.set_ylabel('Precision');ax.set_title('Precision–recall curves on frozen test');ax.legend();fig.savefig(out/'precision_recall_curves.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(8,7),constrained_layout=True)
for ax,m in zip(axs.flat,models):
 cm=np.asarray(met['models'][m]['confusion_matrix_tn_fp_fn_tp']);im=ax.imshow(cm,cmap='Blues');ax.set_title(m);ax.set_xticks([0,1],['legit','fraud']);ax.set_yticks([0,1],['legit','fraud']);
 for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha='center',va='center')
fig.suptitle('Test confusion matrices; validation-frozen thresholds');fig.savefig(out/'confusion_matrices.png',dpi=180);plt.close(fig)
arr=np.load(HERE/'results'/'bootstrap'/'paired_ap_differences.npz',allow_pickle=False)
fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True);labels=['vs original RBF','vs matched RBF'];vals=[arr['optimized_qsvc_minus_original_rbf'],arr['optimized_qsvc_minus_matched_rbf']]
parts=ax.violinplot(vals,showmeans=True,showmedians=True);ax.axhline(0,color='black',ls='--');ax.set_xticks([1,2],labels);ax.set_ylabel('Paired AP difference');ax.set_title('Three-day paired block bootstrap (2,000 replicates)');fig.savefig(out/'bootstrap_ap_differences.png',dpi=180);plt.close(fig)
print('Created four finalization plots')
