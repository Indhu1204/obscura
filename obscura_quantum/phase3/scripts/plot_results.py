"""Phase 3 plots and tables from the saved predictions and cached Aer states."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
os.environ.setdefault("MPLBACKEND","Agg")
HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve, roc_curve
from obscura_quantum.aer_statevectors import fidelity_matrix
from obscura_quantum.quantum_kernel import diagnose_kernel

run_id=sys.argv[1] if len(sys.argv)>1 else "initial_retry1"
run_dir=HERE/"artifacts"/run_id
out=run_dir/"plots"; out.mkdir(exist_ok=True)
results=json.loads((run_dir/"results.json").read_text(encoding="utf-8"))
with np.load(run_dir/"predictions.npz",allow_pickle=False) as p:
    y=p["y_test"].astype(np.int8)
    names=list(results["metrics"])
    keys={n:n.replace(" ","_") for n in names}
    scores={n:p[keys[n]+"_test_scores"] for n in names}
    val_scores={n:p[keys[n]+"_val_scores"] for n in names}
metrics=results["metrics"]
paired=results.get("paired_ap_bootstrap_quantum_vs_same_representation_rbf",{})
short={
"Original RBF SVM":"Original RBF", "Original QSVC":"Original QSVC",
"Autoencoder + RBF SVM":"AE + RBF", "Latent + reconstruction error + RBF SVM":"AE + error + RBF",
"Fraud-aware Autoencoder + RBF SVM":"Fraud-aware AE + RBF", "Autoencoder + QSVC":"AE + QSVC",
"Latent + reconstruction error + QSVC":"AE + error + QSVC", "Fraud-aware Autoencoder + QSVC":"Fraud-aware AE + QSVC"}
colors=plt.get_cmap("tab10").colors
color_by={n:colors[i%len(colors)] for i,n in enumerate(names)}

# Machine-readable comparison table.
rows=[]
for n in names:
    m=metrics[n]["test"]
    ci=metrics[n]["test_average_precision_bootstrap"]["ci95"]
    rows.append({"model":n,"average_precision":m["average_precision"],"ap_ci95_low":ci[0],"ap_ci95_high":ci[1],
        "precision":m["precision"],"recall":m["recall"],"f1":m["f1"],"roc_auc":m["roc_auc"],
        "false_positive_rate":m["false_positive_rate"],"fraud_detected":m["fraud_detected"],"fraud_missed":m["fraud_missed"],
        "false_alerts":m["false_alerts"],"threshold":m["threshold"]})
pd.DataFrame(rows).to_csv(run_dir/"model_comparison.csv",index=False)

fig,ax=plt.subplots(figsize=(12,6),constrained_layout=True)
for i,n in enumerate(names):
    m=metrics[n]["test"]; ci=metrics[n]["test_average_precision_bootstrap"]["ci95"]
    ax.errorbar(i,m["average_precision"],yerr=[[m["average_precision"]-ci[0]],[ci[1]-m["average_precision"]]],fmt='o',capsize=4,color=color_by[n])
ax.set_xticks(range(len(names)),[short[n] for n in names],rotation=35,ha='right')
ax.set_ylabel("Average precision"); ax.set_title("Exact 100k chronological holdout — AP with stratified bootstrap 95% CI")
ax.grid(axis='y',alpha=.25); fig.savefig(out/"average_precision_comparison.png",dpi=180); plt.close(fig)

if paired:
    fig,ax=plt.subplots(figsize=(9,4.8),constrained_layout=True)
    labels=["AE latent","Latent + error","Fraud-aware latent"]
    rows=list(paired.values())
    for i,(label,row) in enumerate(zip(labels,rows)):
        lo,hi=row["delta_ci95"]; point=row["test_ap_difference_qsvc_minus_rbf"]
        ax.errorbar(point,i,xerr=[[point-lo],[hi-point]],fmt='o',capsize=5,color=colors[i])
    ax.axvline(0,color='black',lw=1,ls='--')
    ax.set_yticks(range(len(labels)),labels); ax.set_xlabel("Paired test AP difference (QSVC − RBF SVM)")
    ax.set_title("Quantum versus classical kernel on identical learned representations\n500 paired stratified bootstrap replicates")
    ax.grid(axis='x',alpha=.25); fig.savefig(out/"paired_quantum_vs_rbf_ap.png",dpi=180); plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(15,6),constrained_layout=True)
for n in names:
    prec,rec,_=precision_recall_curve(y,scores[n])
    axes[0].plot(rec,prec,label=short[n],color=color_by[n],alpha=.9)
    fpr,tpr,_=roc_curve(y,scores[n])
    axes[1].plot(fpr,tpr,label=short[n],color=color_by[n],alpha=.9)
axes[0].set(title="100k holdout precision–recall",xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1))
axes[1].set(title="100k holdout ROC",xlabel="False positive rate",ylabel="True positive rate",xlim=(0,1),ylim=(0,1))
for ax in axes: ax.grid(alpha=.25); ax.legend(fontsize=8)
fig.savefig(out/"pr_roc_all_models.png",dpi=180); plt.close(fig)

fig,axes=plt.subplots(2,4,figsize=(16,8),constrained_layout=True)
for ax,n in zip(axes.flat,names):
    cm=np.asarray(metrics[n]["test"]["confusion_matrix_tn_fp_fn_tp"])
    norm=cm/np.maximum(cm.sum(axis=1,keepdims=True),1)
    ax.imshow(norm,vmin=0,vmax=1,cmap="Blues")
    ax.set(title=short[n],xticks=[0,1],yticks=[0,1],xlabel="Predicted",ylabel="Actual")
    for (r,c),v in np.ndenumerate(cm): ax.text(c,r,f"{v:,}",ha="center",va="center")
fig.suptitle("Frozen validation-threshold confusion matrices; counts shown, color row-normalized")
fig.savefig(out/"confusion_matrices.png",dpi=180); plt.close(fig)

# Threshold/validation operating points by model.
fig,ax=plt.subplots(figsize=(9,6),constrained_layout=True)
for n in names:
    prec,rec,_=precision_recall_curve(results["metadata"] and np.load(ROOT/"artifacts"/"chronological_features.npz",allow_pickle=False)["y_validation"][-len(val_scores[n]):],val_scores[n])
    sel=results["models"][n]["threshold_selection"]
    ax.plot(rec,prec,color=color_by[n],alpha=.45)
    ax.scatter(sel["validation_recall"],sel["validation_precision"],label=short[n],color=color_by[n],s=38)
ax.axhline(.85,ls='--',color='black',lw=1,label='precision target .85')
ax.set(title="Validation PR curves and selected operating points",xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1)); ax.grid(alpha=.25); ax.legend(fontsize=8)
fig.savefig(out/"validation_thresholds.png",dpi=180); plt.close(fig)

# Fit/inference/encoding time and measured process peak working set.
fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
rt=[]
for n in names:
    rec=results["models"][n]
    fit=rec.get("fit_seconds",rec.get("fit_seconds_after_state_encoding",0.0))
    encoding=sum(v["seconds"] for v in rec.get("statevector_encoding",{}).values())
    prediction=rec.get("test_scoring_seconds",0.0)
    if "statevector_encoding" not in rec: prediction=rec.get("test_scoring_seconds",0.0)
    rt.append((short[n],fit,encoding,prediction))
ix=np.arange(len(rt)); axes[0].bar(ix,[r[1] for r in rt],label='fit'); axes[0].bar(ix,[r[2] for r in rt],bottom=[r[1] for r in rt],label='Aer encoding'); axes[0].bar(ix,[r[3] for r in rt],bottom=[r[1]+r[2] for r in rt],label='test scoring')
axes[0].set_xticks(ix,[r[0] for r in rt],rotation=35,ha='right'); axes[0].set_ylabel('Seconds'); axes[0].set_title('Fit, quantum encoding and prediction runtime'); axes[0].legend()
mem=[results["models"][n].get("peak_working_set_bytes",0)/1e9 for n in names]
axes[1].bar(range(len(names)),mem,color=[color_by[n] for n in names]); axes[1].set_xticks(range(len(names)),[short[n] for n in names],rotation=35,ha='right'); axes[1].set_ylabel('Peak working set (GB)'); axes[1].set_title('Measured QSVC process peak; RBF model shares process')
for ax in axes: ax.grid(axis='y',alpha=.25)
fig.savefig(out/"runtime_memory.png",dpi=180); plt.close(fig)

# Latent PCA from validation rows only; this is descriptive and does not affect models.
with np.load(run_dir/"plain_representation_diagnostics.npz",allow_pickle=False) as z:
    zv=z["z_val"]
with np.load(ROOT/"artifacts"/"chronological_features.npz",allow_pickle=False) as d:
    yv=d["y_validation"][-len(zv):]
pca=PCA(n_components=2,random_state=20261212); points=pca.fit_transform(zv)
fig,ax=plt.subplots(figsize=(8,6),constrained_layout=True)
for cls,label,color in ((0,"Genuine","#4c78a8"),(1,"Fraud","#e45756")):
    mask=yv==cls; ax.scatter(points[mask,0],points[mask,1],s=8,alpha=.35,label=f"{label} (n={int(mask.sum())})",color=color)
ax.set(title="Autoencoder latent PCA — validation only",xlabel="PC1",ylabel="PC2"); ax.legend(); ax.grid(alpha=.2)
fig.savefig(out/"latent_pca_validation.png",dpi=180); plt.close(fig)

# Reconstruction error distributions by class, clearly test-only and descriptive.
fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
for ax,(file,title) in zip(axes,[("plain_representation_diagnostics.npz","Reconstruction AE"),("fraud_aware_representation_diagnostics.npz","Fraud-aware AE")]):
    with np.load(run_dir/file,allow_pickle=False) as a: err=a["anomaly_test"]
    for cls,label,color in ((0,"Genuine","#4c78a8"),(1,"Fraud","#e45756")):
        ax.hist(err[y==cls],bins=50,density=True,histtype='step',lw=1.5,label=label,color=color)
    ax.set(title=title,xlabel="Per-row normalized MSE",ylabel="Density"); ax.legend(); ax.grid(alpha=.2)
fig.suptitle("Test reconstruction error distributions (descriptive only; not used for selection)")
fig.savefig(out/"reconstruction_error_test.png",dpi=180); plt.close(fig)

# Exact saved Aer training kernels and diagnostics for each QSVC representation.
quantum_names=["Autoencoder + QSVC","Latent + reconstruction error + QSVC","Fraud-aware Autoencoder + QSVC"]
fig,axes=plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
for ax,n in zip(axes,quantum_names):
    key=results["models"][n]["statevector_cache_keys"]["train"]
    states=np.load(run_dir/"cache"/f"states_{key}.npy",mmap_mode='r',allow_pickle=False)
    kernel=fidelity_matrix(states)
    diag=diagnose_kernel(kernel)
    slug=n.lower().replace(' ','_').replace('+','plus')
    np.save(run_dir/f"{slug}_training_kernel.npy",kernel)
    ax.imshow(kernel,vmin=0,vmax=1,cmap='viridis',interpolation='nearest'); ax.set(title=short[n],xlabel='Training row',ylabel='Training row')
    results["models"][n]["training_kernel_diagnostics"] = diag
fig.suptitle("Measured exact Aer fidelity kernels (200 training transactions each)")
fig.savefig(out/"quantum_kernel_heatmaps.png",dpi=180); plt.close(fig)
(run_dir/"results.json").write_text(json.dumps(results,indent=2),encoding='utf-8')
print(f"Created Phase 3 plots and model_comparison.csv under {run_dir}")
