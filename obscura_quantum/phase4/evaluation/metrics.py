"""Validation-selected operating points and classification metrics."""
from __future__ import annotations
import math
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score)


def select_threshold(y, scores, min_precision=0.85):
    y=np.asarray(y,dtype=np.int8); s=np.asarray(scores,dtype=np.float64)
    p,r,t=precision_recall_curve(y,s)
    eligible=np.flatnonzero(p[:-1]>=min_precision)
    if len(eligible):
        best_r=np.max(r[eligible]); tied=eligible[r[eligible]==best_r]
        i=tied[np.argmax(p[tied])]
        rule=f"max validation recall at precision >= {min_precision:.2f}"
    else:
        f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-15)
        i=int(np.argmax(f)); rule="fallback: maximum validation F1; precision target unavailable"
    return {"threshold":float(t[i]),"rule":rule,"validation_precision":float(p[i]),"validation_recall":float(r[i])}


def thresholds_for_precision(y,scores,targets):
    p,r,t=precision_recall_curve(np.asarray(y,dtype=np.int8),np.asarray(scores,dtype=np.float64))
    out={}
    for target in targets:
        ix=np.flatnonzero(p[:-1]>=float(target))
        if not len(ix): out[str(target)]={"threshold":None,"validation_recall":None,"validation_precision":None,"estimable_on_validation":False}; continue
        best=np.max(r[ix]); tied=ix[r[ix]==best]; i=tied[np.argmax(p[tied])]
        out[str(target)]={"threshold":float(t[i]),"validation_recall":float(r[i]),"validation_precision":float(p[i]),"estimable_on_validation":True}
    return out


def evaluate(y,scores,threshold):
    y=np.asarray(y,dtype=np.int8); s=np.asarray(scores,dtype=np.float64)
    pred=s>=float(threshold); cm=confusion_matrix(y,pred,labels=[0,1]); tn,fp,fn,tp=map(int,cm.ravel())
    return {"rows":int(len(y)),"fraud":int(y.sum()),"fraud_prevalence":float(y.mean()),
        "average_precision":float(average_precision_score(y,s)) if y.sum() else None,
        "roc_auc":float(roc_auc_score(y,s)) if len(np.unique(y))>1 else None,
        "precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),
        "f1":float(f1_score(y,pred,zero_division=0)),"false_positive_rate":float(fp/(fp+tn)) if fp+tn else None,
        "confusion_matrix_tn_fp_fn_tp":[[tn,fp],[fn,tp]],"fraud_detected":tp,"fraud_missed":fn,
        "false_alerts":fp,"threshold":float(threshold)}


def metrics_match(a,b,atol=1e-12):
    if a.keys()!=b.keys(): return False
    for k,v in a.items():
        w=b[k]
        if isinstance(v,float):
            if not math.isclose(v,w,abs_tol=atol,rel_tol=0): return False
        elif v!=w: return False
    return True
