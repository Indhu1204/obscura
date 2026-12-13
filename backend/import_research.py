"""Import validated, curated quantum experiment metadata into a server-side catalogue."""
from __future__ import annotations
import json, math, hashlib, re, os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "backend" / "data"
CATALOG = DATA / "quantum_research.json"
PHASES = {
    "2.5": {"name":"Initial QSVC benchmarking", "objective":"Establish chronological Sparkov QSVC and RBF baselines and training-size behavior.", "methodology":"Training-only behavioral preprocessing; chronological validation and contiguous test windows; exact Aer statevector fidelity kernel.", "findings":"Results vary by sample size and window. The 100k test-window original RBF reference AP is about 0.32275; simulator runs do not establish quantum advantage."},
    "3": {"name":"Learned representations", "objective":"Test plain and fraud-aware autoencoders with QSVC and matched RBF models.", "methodology":"Train-only learned representations, validation-selected thresholds, same chronological 100k test IDs across compared models.", "findings":"Fraud-aware QSVC had a small matched-RBF AP edge in one holdout; it did not beat original RBF and detected no fraud at its saved operating threshold."},
    "4": {"name":"Training-size and kernel optimization", "objective":"Compare classifier training sizes, feature representations, and four-qubit feature maps.", "methodology":"Validation-only staged sweeps; matched RBF comparisons; test access locked pending final selection.", "findings":"Best Stage B supervised d8 QSVC validation AP was 0.43005 versus matched RBF 0.36678. An earlier report sentence contradicted these artifacts; the saved scores resolve it."},
    "4.1": {"name":"Candidate verification and final evaluation", "objective":"Audit Stage B, combine supervised d8 representation with a re-upload map, freeze and evaluate once.", "methodology":"Validation-only candidate freeze; exact original chronological 100k test window; paired three-day moving-block bootstrap, 2,000 replicates.", "findings":"Optimized QSVC test AP 0.24745: below original RBF 0.32275, above matched RBF 0.16218. Classification: no improvement against the original benchmark."},
    "5": {"name":"Hybrid feature preservation", "objective":"Investigate original-feature preservation with learned features and controlled kernel comparisons.", "methodology":"New chronological split entirely within the previous fit partition; 80/10/10 core/audit/validation; no prior validation or test data used for selection.", "findings":"Selected original features plus a two-dimensional latent representation with RY/RZ + CZ ring reached validation AP 0.40579 versus matched RBF 0.10608. Single-seed validation only; future evaluation is blocked."},
}
PHASE_ORDER={"2.5":0,"3":1,"4":2,"4.1":3,"5":4}
VALID_STATUSES={"completed","failed","incomplete","skipped","not_yet_executed","blocked"}


def read_json(path: Path):
    with path.open("r", encoding="utf-8-sig") as f: return json.load(f)

def finite_number(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(float(x))

def metrics(m: Any):
    if not isinstance(m,dict): return None
    aliases={"average_precision":("average_precision","ap","pr_auc","pr-auc"),"roc_auc":("roc_auc","roc-auc"),"precision":("precision",),"recall":("recall",),"f1":("f1","f1_score"),"accuracy":("accuracy",),"false_positive_rate":("false_positive_rate","fpr"),"threshold":("threshold",),"rows":("rows","samples","test_rows"),"fraud_cases":("fraud_cases","fraud","fraud_rows"),"fraud_detected":("fraud_detected","true_positives"),"fraud_missed":("fraud_missed","false_negatives"),"false_alerts":("false_alerts","false_positives"),"confusion_matrix":("confusion_matrix_tn_fp_fn_tp","confusion_matrix")}
    out={}
    for target,keys in aliases.items():
        for k in keys:
            v=m.get(k)
            if v is not None:
                if target=="confusion_matrix":
                    if isinstance(v,list):out[target]=v
                elif finite_number(v):out[target]=float(v) if isinstance(v,float) else int(v)
                break
    if "average_precision" in out and not (0<=out["average_precision"]<=1): raise ValueError("AP out of range")
    for k in ("roc_auc","precision","recall","f1","accuracy","false_positive_rate"):
        if k in out and not 0<=out[k]<=1: raise ValueError(f"{k} out of range")
    return out or None

def rec(*,eid,phase,stage,name,model,representation,status="completed",val=None,test=None,
        evaluation_window=None,validation_window=None,train_rows=None,train_fraud=None,
        val_rows=None,val_fraud=None,test_rows=None,test_fraud=None,feature_dim=None,feature_names=None,
        circuit=None,hyperparameters=None,runtime=None,memory=None,threshold=None,seed=None,
        split_id=None,train_id_hash=None,val_id_hash=None,config_hash=None,interpretation="",
        limitations=None,source=None,comparison_group=None,comparison_role=None,report_slug=None,
        record_kind="experiment",single_seed=None,source_status=None):
    if status not in VALID_STATUSES: status="incomplete"
    return {"experiment_id":str(eid),"phase_id":phase,"phase_name":PHASES.get(phase,{}).get("name",f"Phase {phase}"),
        "stage":stage,"name":name or str(eid),"model_type":model or "unknown","representation":representation or "unspecified",
        "feature_dimension":feature_dim if isinstance(feature_dim,int) else None,"feature_names":feature_names or [],
        "circuit":circuit,"dataset":{"id":"Sparkov chronological transaction features","train_rows":train_rows,"train_fraud":train_fraud,
        "validation_rows":val_rows,"validation_fraud":val_fraud,"test_rows":test_rows,"test_fraud":test_fraud},
        "evaluation":{"validation_window_id":validation_window,"test_window_id":evaluation_window,"validation_split_id":val_id_hash,
        "test_evaluation_status":"complete" if test is not None else ("blocked" if status=="blocked" else "not_evaluated"),
        "split_label":"validation and test windows are phase-specific"},
        "metrics":{"validation":metrics(val),"test":metrics(test)},"runtime":runtime or {},"memory_bytes":memory if finite_number(memory) else None,
        "threshold":{"value":threshold if finite_number(threshold) else None,"source":"validation" if finite_number(threshold) else None},
        "hyperparameters":hyperparameters or {},"random_seed":seed,"status":status,"source_status":source_status or status,
        "record_kind":record_kind,"single_seed":single_seed,"quantum_execution":"classical_simulation" if "qsvc" in (model or "").lower() or circuit else None,
        "interpretation":interpretation or "","limitations":limitations or [],"artifact_refs":[],"report_slug":report_slug,
        "source_metadata":source or {},"comparison_group":comparison_group,"comparison_role":comparison_role,
        "training_ids_sha256":train_id_hash,"validation_ids_sha256":val_id_hash,"configuration_fingerprint":config_hash}

def load_phase25(out):
    root=ROOT/"obscura_quantum"; result=read_json(root/"artifacts"/"experiment_results.json"); cfg=result.get("configuration",{}); sample=result.get("sampling_manifest",{}); hashes=result.get("sample_id_hashes",{})
    base_group="p25-original-10k-test"
    for key,model in [("QSVC_Aer_fidelity","QSVC"),("classical_RBF_SVM","RBF SVM")]:
        d=result["models"][key]; vm=d.get("validation_metrics",{}); tm=d.get("test_metrics",{})
        out.append(rec(eid=f"P25_BASE_{'QSVC' if model=='QSVC' else 'RBF'}",phase="2.5",stage="baseline",name=f"Phase 2.5 original {model}",model=model,representation="Four behavioral features",status="completed",val=vm,test=tm,
            evaluation_window="phase2.5-original-10k-test-window",validation_window="phase2.5-validation-10k",train_rows=200,train_fraud=100,val_rows=vm.get("rows"),val_fraud=vm.get("fraud_cases"),test_rows=tm.get("rows"),test_fraud=tm.get("fraud_cases"),feature_dim=4,feature_names=result.get("features_order"),
            circuit=result.get("circuit") if model=="QSVC" else None,hyperparameters=cfg,runtime={"fit_seconds":d.get("fit_seconds_including_kernel_calls",d.get("fit_seconds")),"prediction_seconds":d.get("test_decision_seconds")},threshold=(d.get("threshold_selection") or {}).get("threshold"),seed=cfg.get("seed"),train_id_hash=hashes.get("train"),val_id_hash=hashes.get("validation"),comparison_group=base_group,comparison_role=model,
            interpretation="Original Phase 2.5 reference; 10k test prefix, not the later 100k benchmark window.",source={"source_file":"artifacts/experiment_results.json","source_model_key":key,"sampling_manifest":sample},report_slug="phase-2-5"))
    sweep=read_json(root/"artifacts"/"training_size_sweep.json")
    for row in sweep.get("training_size_results",[]):
        n=row.get("training_rows"); windows=row.get("test_windows",[]); w=next((w for w in windows if w.get("rows")==100000),windows[-1] if windows else {})
        window_id="phase2.5-training-sweep-100k-"+str(w.get("id_sha256","unknown"))
        for kind,label in [("qsvc","QSVC"),("classical","RBF SVM")]:
            vk=f"{kind}_validation_threshold_sweep"; tk=f"{kind}_metrics_at_frozen_validation_threshold"
            vlist=row.get(vk,[]); vm=vlist[0] if vlist else None
            tm=w.get(tk) if isinstance(w,dict) else None
            threshold=row.get(f"{kind}_threshold_selection",{}).get("threshold")
            out.append(rec(eid=f"P25_SIZE_{n}_{kind.upper()}_100K",phase="2.5",stage="training_size_sweep",name=f"Phase 2.5 {label} — {n} training rows",model=label,representation="Four behavioral features",status="completed" if vm else "incomplete",val=vm,test=tm,
                evaluation_window=window_id,validation_window="phase2.5-full-validation",train_rows=n,train_fraud=row.get("training_fraud"),val_rows=row.get("validation_rows"),val_fraud=row.get("validation_fraud"),test_rows=w.get("rows"),test_fraud=w.get("fraud"),feature_dim=4,feature_names=sweep.get("features_order"),circuit=result.get("circuit") if kind=="qsvc" else None,
                runtime={"fit_seconds":row.get("qsvc_fit_seconds_after_statevector_encoding") if kind=="qsvc" else row.get("classical_fit_seconds"),"kernel_seconds":row.get("aer_training_kernel_matrix_seconds") if kind=="qsvc" else None,"prediction_seconds":row.get("qsvc_test_decision_seconds") if kind=="qsvc" else row.get("classical_test_decision_seconds")},memory=row.get("process_peak_working_set_bytes"),threshold=threshold,seed=cfg.get("seed"),train_id_hash=row.get("training_ids_sha256"),comparison_group=f"p25-size-{n}-{window_id}",comparison_role=label,
                interpretation="Nested training-size experiment; the 100k prefix is a prior-phase test window.",source={"source_file":"artifacts/training_size_sweep.json","training_rows":n,"test_window":w},report_slug="phase-2-5"))

def load_phase3(out):
    root=ROOT/"obscura_quantum"; data=read_json(root/"phase3"/"artifacts"/"phase3_final"/"results.json");m=data.get("metrics",{});md=data.get("metadata",{});cfg=data.get("configuration",{})
    for name,metric in m.items():
        model="QSVC" if "QSVC" in name else "RBF SVM" if "RBF" in name else "classical"
        rep="original four behavioral features" if name in ("Original RBF SVM","Original QSVC") else name.replace(" + QSVC","").replace(" + RBF SVM","")
        group=f"phase3-{rep}-{md.get('test_id_sha256','100k')}"
        out.append(rec(eid=f"P3_{re.sub('[^A-Za-z0-9]+','_',name).strip('_').upper()}",phase="3",stage="representation_comparison",name=name,model=model,representation=rep,status="completed",val=metric.get("validation"),test=metric.get("test"),
            evaluation_window="phase3-original-100k-test-window",validation_window="phase3-latest-10k-validation",train_rows=md.get("classifier_training_rows"),train_fraud=md.get("classifier_training_fraud"),val_rows=md.get("validation_rows"),val_fraud=md.get("validation_fraud"),test_rows=md.get("test_rows"),test_fraud=md.get("test_fraud"),
            feature_dim=4,circuit={"qubits":4,"feature_map":"ZZFeatureMap","reps":1,"entanglement":"full"} if model=="QSVC" else None,hyperparameters=cfg,runtime=data.get("runtime",{}),threshold=metric.get("validation",{}).get("threshold"),seed=md.get("seed"),train_id_hash=md.get("classifier_training_id_sha256"),val_id_hash=md.get("validation_id_sha256"),comparison_group=group,comparison_role=model,
            interpretation="Phase 3 saved result. Simulator-based; not quantum hardware.",source={"source_file":"phase3/artifacts/phase3_final/results.json","source_model_name":name},report_slug="phase-3",single_seed=True))

def load_phase4(out):
    root=ROOT/"obscura_quantum"; rows=read_json(root/"phase4"/"results"/"experiment_registry.json")
    for d in rows:
        eid=d.get("experiment_id","");stage=str(d.get("stage","4"));phase="4.1" if stage.startswith("4.1") or eid.startswith("F41_") else "3" if eid.startswith("HIST_") else "4"
        model=d.get("model_type") or "unknown";rep=d.get("feature_representation") or "unspecified"; mm=d.get("metrics") or {}
        vm=mm.get("validation");tm=mm.get("test")
        if isinstance(vm,dict) and not any(k in vm for k in ("average_precision","pr_auc")):
            vm=vm.get("qsvc") or vm.get("QSVC") or next((v for v in vm.values() if isinstance(v,dict) and "average_precision" in v),None)
        if isinstance(tm,dict) and not any(k in tm for k in ("average_precision","pr_auc")):
            tm=tm.get("Optimized QSVC") or tm.get("qsvc") or next((v for v in tm.values() if isinstance(v,dict) and "average_precision" in v),None)
        val_hash=(d.get("dataset_fingerprint") or "")
        comparison_group=None
        if phase=="4" and stage=="B":comparison_group=f"phase4-B-{rep}-{d.get('validation_sample_count')}-{val_hash}"
        elif phase=="4" and stage=="C":comparison_group=f"phase4-C-{d.get('validation_sample_count')}-{val_hash}"
        role="QSVC" if "qsvc" in model.lower() else "RBF SVM" if "rbf" in model.lower() else model
        if comparison_group and stage=="B":comparison_group += "-matched"
        out.append(rec(eid=eid,phase=phase,stage=stage,name=d.get("experiment_name",eid),model=model,representation=rep,status=d.get("status","incomplete"),val=vm,test=tm,
            evaluation_window=(d.get("split_fingerprint") if d.get("test_evaluation_status")=="complete" else None),validation_window=d.get("split_fingerprint"),train_rows=d.get("training_sample_count"),train_fraud=d.get("training_fraud_count"),val_rows=d.get("validation_sample_count"),val_fraud=d.get("validation_fraud_count"),test_rows=d.get("test_sample_count"),test_fraud=d.get("test_fraud_count"),feature_dim=d.get("latent_dimension"),circuit=d.get("feature_map"),hyperparameters={"configuration_fingerprint":d.get("configuration_fingerprint"),"random_seed":d.get("random_seed")},runtime=d.get("runtime"),memory=(d.get("runtime") or {}).get("peak_memory_bytes") if isinstance(d.get("runtime"),dict) else None,threshold=(d.get("threshold") or {}).get("value"),seed=d.get("random_seed"),train_id_hash=None,val_id_hash=d.get("split_fingerprint"),comparison_group=comparison_group,comparison_role=role,
            interpretation=d.get("conclusion",d.get("description","")),limitations=d.get("limitations",[]),source={"source_file":"phase4/results/experiment_registry.json","original_record":d},report_slug="phase-4-1" if phase=="4.1" else "phase-4",record_kind="historical_reference" if eid.startswith("HIST_") else "experiment",single_seed=True))
    # Explicit Phase 4.1 leaderboard comes from its frozen evaluation artifact, not flattened registry aliases.
    final=read_json(root/"phase4"/"finalization"/"results"/"final_test"/"frozen_candidate"/"test_metrics.json")
    p3=read_json(root/"phase3"/"artifacts"/"phase3_final"/"results.json")
    comb=read_json(root/"phase4"/"finalization"/"results"/"combined"/"CANDIDATE_SUPERVISED_D8_REUPLOAD2"/"result.json")
    testhash=final.get("test_id_sha256");valhash=comb.get("validation_ids_sha256");group="phase4.1-final-100k-"+str(testhash)
    for name in ["Original RBF SVM","Original QSVC","Optimized QSVC","Matched RBF SVM"]:
        p3name=name
        if name=="Optimized QSVC":vm=comb["qsvc"]["validation_metrics"]
        elif name=="Matched RBF SVM":vm=comb["matched_rbf"]["metrics"]
        else:vm=p3["metrics"][p3name]["validation"]
        tm=final["models"][name]
        model="QSVC" if "QSVC" in name else "RBF SVM"
        out.append(rec(eid="F41_TEST_"+re.sub('[^A-Za-z0-9]+','_',name).strip('_').upper(),phase="4.1",stage="final_test",name=name,model=model,representation="Supervised d8 + two-block re-upload" if name in ("Optimized QSVC","Matched RBF SVM") else "Original four features",status="completed",val=vm,test=tm,evaluation_window=group,validation_window="phase4.1-validation-10k-"+str(valhash),train_rows=200,train_fraud=100,val_rows=10000,val_fraud=132,test_rows=final.get("test_rows"),test_fraud=final.get("test_fraud"),feature_dim=8 if name in ("Optimized QSVC","Matched RBF SVM") else 4,circuit={"feature_map":"RY/RZ two-block re-upload with CX ring","qubits":4,"simulator":"Aer statevector"} if model=="QSVC" and name=="Optimized QSVC" else None,
            runtime={"test_prediction_seconds":final.get("runtime_seconds",{}).get("optimized_qsvc_test_prediction") if name=="Optimized QSVC" else None},threshold=final.get("thresholds_validation_only",{}).get(name),seed=20261212,train_id_hash=comb.get("training_ids_sha256"),val_id_hash=valhash,comparison_group=group,comparison_role=name,interpretation="Phase 4.1 exact 100k chronological test. Optimized QSVC beat its matched RBF AP but did not beat original RBF AP; not quantum advantage.",limitations=final.get("limitations",[]),source={"source_file":"phase4/finalization/results/final_test/frozen_candidate/test_metrics.json","frozen_candidate_id":final.get("frozen_candidate_id"),"test_id_sha256":testhash},report_slug="phase-4-1",single_seed=True))
    boot=read_json(root/"phase4"/"finalization"/"results"/"bootstrap"/"paired_block_bootstrap.json")
    out.append(rec(eid="F41_PAIRED_BOOTSTRAP",phase="4.1",stage="statistical_comparison",name="Paired chronological moving-block bootstrap",model="statistical analysis",representation="Optimized QSVC",status="completed",test=None,evaluation_window=group,test_rows=boot.get("test_rows"),test_fraud=boot.get("test_fraud"),hyperparameters={"method":boot.get("method"),"block_length_days":boot.get("block_length_days"),"replicates":boot.get("replicates_used"),"seed":boot.get("seed"),"comparisons":boot.get("comparisons")},interpretation="Confidence intervals are conditional on one test period and one trained seed.",source={"source_file":"phase4/finalization/results/bootstrap/paired_block_bootstrap.json"},report_slug="phase-4-1",record_kind="statistical_comparison"))

def load_phase5(out):
    root=ROOT/"obscura_quantum"/"phase5"; data=read_json(root/"phase5_experiment_registry.json")
    for d in data.get("records",[]):
        phase="5"; model=d.get("model_type") or "unknown";rep=d.get("representation") or "unspecified"
        val=d.get("metrics_validation"); test=d.get("metrics_test") # null is kept null
        out.append(rec(eid=d.get("experiment_id"),phase=phase,stage=d.get("stage"),name=d.get("experiment_id"),model=model,representation=rep,status=d.get("status","incomplete"),val=val,test=test,
            evaluation_window=None,validation_window=d.get("split_id"),train_rows=None,val_rows=(val or {}).get("rows") if isinstance(val,dict) else None,val_fraud=(val or {}).get("fraud_cases",(val or {}).get("fraud")) if isinstance(val,dict) else None,test_rows=None,test_fraud=None,feature_dim=d.get("feature_dimension"),feature_names=d.get("feature_names"),circuit=d.get("circuit_configuration"),hyperparameters=d.get("hyperparameters"),runtime=d.get("runtime"),memory=d.get("memory_bytes"),threshold=(val or {}).get("threshold") if isinstance(val,dict) else None,seed=(d.get("reproducibility") or {}).get("seed"),val_id_hash=(d.get("reproducibility") or {}).get("validation_ids_sha256"),interpretation=d.get("interpretation", ""),limitations=[d.get("failure_reason")] if d.get("failure_reason") else [],source={"source_file":"phase5/phase5_experiment_registry.json","source_status":d.get("status"),"test_metrics_null":test is None},report_slug="phase-5",single_seed=True,source_status=d.get("status")))
    lock=read_json(root/"final_model_lock.json")
    return lock

def build_catalog():
 out=[];load_phase25(out);load_phase3(out);load_phase4(out);lock=load_phase5(out)
 ids=set()
 for d in out:
  key=f"{d['phase_id']}:{d['experiment_id']}"
  if not d['experiment_id'] or key in ids:raise ValueError(f"Duplicate normalized experiment key {key}")
  ids.add(key)
  if d['metrics']['test'] is None and d['evaluation']['test_evaluation_status']=="complete":raise ValueError("Test status says complete while test metric is null: " + key)
 # Phase 5 lock embeds safe summary IDs and config hashes, but no local paths in public payload.
 return {"schema_version":"1.0","generated_at":datetime.now(timezone.utc).isoformat(),"phase_order":["2.5","3","4","4.1","5"],"phases":PHASES,"experiments":out,
         "phase5_gate":{"status":lock.get("evaluation_gate"),"test_data_accessed":lock.get("test_data_accessed"),"finalists":[{"candidate_id":x.get("candidate_id"),"validation_ap":x.get("validation_ap")} for x in lock.get("finalists",[])]},
         "import_count":len(out)}

def sync():
 DATA.mkdir(parents=True,exist_ok=True);obj=build_catalog();tmp=CATALOG.with_suffix(".json.tmp");tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8");os.replace(tmp,CATALOG);return obj
if __name__=="__main__":
 d=sync();print(f"Imported {len(d['experiments'])} experiment records into {CATALOG.relative_to(ROOT)}")




