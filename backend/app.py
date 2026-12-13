"""Dependency-free WSGI API for the curated quantum research catalogue."""
from __future__ import annotations
import json, re, os, logging, hashlib, math
import mimetypes
import time, secrets, threading
from array import array
from pathlib import Path
from collections import defaultdict, OrderedDict
from urllib.parse import parse_qs
from .catalog import load_catalog, public_record
from .simulation_service import SimulationError, SimulationService
from .rf_v2_adapter import RFV2Adapter, RFV2Error, RAW_FIELDS
from .dataset_evaluation import evaluation_response
from .quantum_kernel import fit_quantum_kernel
from .qsvc_adapter import QSVCAdapter, QSVCUnavailable
from .circuit_studio import (configurations as circuit_configurations,
                             custom_preview as custom_circuit_preview,
                             dataset_preview as dataset_circuit_preview,
                             preview as circuit_preview)

REPORTS = {
 "phase-2-5": {"slug":"phase-2-5","title":"Phase 2.5 — Initial QSVC benchmarking","summary":"Chronological baseline and training-size experiments. Test windows differ by experiment; the 100k training-sweep prefix is a prior-phase window."},
 "phase-3": {"slug":"phase-3","title":"Phase 3 — Learned representations","summary":"Plain and fraud-aware autoencoder representations compared with QSVC and RBF baselines on a chronological holdout."},
 "phase-4": {"slug":"phase-4","title":"Phase 4 — Training-size and kernel optimization","summary":"Validation-only candidate and representation optimization; candidate test access remained gated."},
 "phase-4-1": {"slug":"phase-4-1","title":"Phase 4.1 — Candidate verification","summary":"Frozen 100k chronological evaluation and paired three-day moving-block bootstrap. The optimized QSVC beat matched RBF AP but not original RBF AP; this does not establish quantum advantage."},
 "phase-5": {"slug":"phase-5","title":"Phase 5 — Hybrid feature preservation","summary":"Validation-only selection with three frozen finalists. No future test window has been evaluated."}}

def _json(start_response, status, body):
    payload=json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    start_response(status, [("Content-Type","application/json; charset=utf-8"),("Content-Length",str(len(payload))),
        ("Cache-Control","no-store"),("X-Content-Type-Options","nosniff")])
    return [payload]

def _comparisons(data):
    groups=defaultdict(list)
    for r in data["experiments"]:
        if r.get("comparison_group") and r.get("record_kind")=="experiment": groups[r["comparison_group"]].append(r)
    pairs=[]
    for key, rows in groups.items():
        # Pair only records whose group key is identical and which have the same exact test window.
        test=[r for r in rows if r.get("metrics",{}).get("test") is not None]
        for i,a in enumerate(test):
            for b in test[i+1:]:
                if a.get("evaluation",{}).get("test_window_id") != b.get("evaluation",{}).get("test_window_id"): continue
                left, right = public_record(a), public_record(b)
                pairs.append({"phase_id":a["phase_id"],"comparison_group":f"phase-{a['phase_id']}-matched-test-pair","window_id":left["evaluation"].get("test_window_id"),
                  "left":left,"right":right})
    boot=next((r for r in data["experiments"] if r["experiment_id"]=="F41_PAIRED_BOOTSTRAP"),None)
    p5=[r for r in data["experiments"] if r["phase_id"]=="5" and r["stage"]=="C" and r["metrics"].get("validation")]
    phase5q=next((r for r in data["experiments"] if r["experiment_id"]=="P5_C_SELECTED2_PLUS_SUPERVISED_LATENT2_RY_RZ_RING"),None)
    phase5rbf=next((r for r in data["experiments"] if r["experiment_id"]=="P5_B_SELECTED2_PLUS_SUPERVISED_LATENT2_RBF"),None)
    p5_pair=None
    if phase5q and phase5rbf and phase5q["evaluation"].get("validation_window_id")==phase5rbf["evaluation"].get("validation_window_id"):
        p5_pair={"validation_window_id":public_record(phase5q)["evaluation"].get("validation_window_id"),"qsvc":public_record(phase5q),"matched_rbf":public_record(phase5rbf)}
    return {"paired_test_comparisons":pairs,"phase4_1_bootstrap":public_record(boot) if boot else None,
      "phase5_validation_only":[public_record(r) for r in p5],
      "phase5_validation_comparison":p5_pair,
      "phase5_notice":"Validation result only — future evaluation pending."}

def create_app(catalog=None, allowed_origins=None, simulation_service=None, rf_v2_adapter=None, qsvc_adapter=None):
    data=catalog or load_catalog(); rows=data["experiments"]
    simulations=simulation_service or SimulationService()
    rf_v2=rf_v2_adapter or RFV2Adapter()
    qsvc=qsvc_adapter or QSVCAdapter()
    max_body_bytes=16_384
    dataset_sessions={}
    dataset_run_cache=OrderedDict()
    dataset_run_requests={}
    quantum_fit_requests={}
    qsvc_infer_requests={}
    qsvc_status_cache={"until":0.0,"body":None,"status":"503 Service Unavailable"}
    qsvc_status_lock=threading.Lock()
    allowed_origins=set(allowed_origins if allowed_origins is not None else filter(None,(x.strip() for x in os.environ.get("OBSCURA_ALLOWED_ORIGINS","").split(","))))
    def app(environ,start_response):
        origin=environ.get("HTTP_ORIGIN","")
        def respond(status,headers):
            headers=list(headers)
            if environ.get("PATH_INFO","").startswith("/api/"):
                headers.append(("Vary","Origin"))
                if origin and origin in allowed_origins:
                    headers.extend([("Access-Control-Allow-Origin",origin),("Access-Control-Allow-Methods","GET, POST, OPTIONS"),("Access-Control-Allow-Headers","Accept, Content-Type, X-Obscura-Session, Idempotency-Key"),("Access-Control-Max-Age","600")])
            start_response(status,headers)
        def current_qsvc_status():
            now=time.monotonic()
            if qsvc_status_cache["until"]>now:
                return qsvc_status_cache["status"],qsvc_status_cache["body"]
            with qsvc_status_lock:
                now=time.monotonic()
                if qsvc_status_cache["until"]>now:
                    return qsvc_status_cache["status"],qsvc_status_cache["body"]
                try:
                    body=qsvc.status()
                    qsvc_status_cache.update({"until":now+30,"status":"200 OK","body":body})
                    return "200 OK",body
                except QSVCUnavailable as error:
                    body={"status":"unavailable","error":str(error)}
                    qsvc_status_cache.update({"until":now+15,"status":"503 Service Unavailable","body":body})
                    return "503 Service Unavailable",body
                except Exception:
                    logging.getLogger(__name__).exception("Saved QSVC availability check failed")
                    body={"status":"unavailable","error":"Saved QSVC availability could not be verified."}
                    qsvc_status_cache.update({"until":now+15,"status":"503 Service Unavailable","body":body})
                    return "503 Service Unavailable",body
        path=environ.get("PATH_INFO","")
        if path in ("/healthz","/api/health"):
            return _json(respond,"200 OK",{"status":"ok","service":"obscura-research-api","records":len(rows)})
        if path.startswith("/api/") and environ.get("REQUEST_METHOD")=="OPTIONS":
            respond("204 No Content",[("Content-Length","0"),("Cache-Control","no-store")]); return [b""]
        if path=="/api/datasets/register" and environ.get("REQUEST_METHOD")=="POST":
            try:length=int(environ.get("CONTENT_LENGTH") or "")
            except ValueError:return _json(respond,"411 Length Required",{"error":"Content-Length is required."})
            if length<1:return _json(respond,"400 Bad Request",{"error":"Dataset registration request is required."})
            if length>20_000_000:return _json(respond,"413 Content Too Large",{"error":"Encoded dataset registration exceeds the 20 MB limit."})
            if environ.get("CONTENT_TYPE","").split(";",1)[0].strip().lower()!="application/json":return _json(respond,"415 Unsupported Media Type",{"error":"Content-Type must be application/json."})
            raw=environ["wsgi.input"].read(length)
            if len(raw)!=length:return _json(respond,"400 Bad Request",{"error":"Incomplete dataset registration request."})
            try:body=json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError,json.JSONDecodeError):return _json(respond,"400 Bad Request",{"error":"Request body must contain valid UTF-8 JSON."})
            owner=environ.get("HTTP_X_OBSCURA_SESSION","")
            if not isinstance(body,dict) or set(body)!={"dataset_name","feature_names","samples"}:return _json(respond,"400 Bad Request",{"error":"Registration accepts only dataset name, encoded feature names and encoded sample angles. Raw transaction rows and labels are not accepted."})
            if not owner or len(owner)>128:return _json(respond,"400 Bad Request",{"error":"A valid browser session is required."})
            name=body.get("dataset_name");names=body.get("feature_names");samples=body.get("samples")
            if not isinstance(name,str) or not name.strip() or len(name)>200:return _json(respond,"400 Bad Request",{"error":"Dataset name must contain 1 to 200 characters."})
            forbidden=re.compile(r"(^|_)(id|cc_num|card|card_number|trans_num|transaction_id|unix_time|dob|ssn|email|phone|address|zip|zipcode|street|city|state|country|lat|long|longitude|latitude|is_fraud|fraud|label|target|class)(_|$)",re.I)
            if not isinstance(names,list) or not 1<=len(names)<=64 or any(not isinstance(n,str) or not n or len(n)>160 or forbidden.search(n) for n in names) or len(set(names))!=len(names):return _json(respond,"400 Bad Request",{"error":"Provide one to 64 distinct, eligible encoded feature names. Labels, identifiers and sensitive fields are excluded."})
            if not isinstance(samples,list) or not 1<=len(samples)<=5000:return _json(respond,"400 Bad Request",{"error":"Provide between 1 and 5,000 encoded samples."})
            if len(names)*len(samples)>320_000:return _json(respond,"413 Content Too Large",{"error":"Dataset exceeds the bounded feature-by-sample limit."})
            stored=[]
            for row_index,row in enumerate(samples):
                if not isinstance(row,list) or len(row)!=len(names):return _json(respond,"400 Bad Request",{"error":f"Encoded sample {row_index+1} does not match the feature count."})
                try:values=[float(v) for v in row]
                except (TypeError,ValueError,OverflowError):return _json(respond,"400 Bad Request",{"error":f"Encoded sample {row_index+1} contains a non-numeric angle."})
                if any(isinstance(v,bool) or not math.isfinite(v) or not 0<=v<=math.pi for v in row):return _json(respond,"400 Bad Request",{"error":f"Encoded sample {row_index+1} angles must be finite and between zero and pi."})
                stored.append(array("d",values))
            now=time.monotonic()
            dataset_sessions.update({k:v for k,v in dataset_sessions.items() if v["expires"]>now})
            owned=[k for k,v in dataset_sessions.items() if v["owner"]==owner]
            while len(owned)>=4:dataset_sessions.pop(owned.pop(0),None)
            while len(dataset_sessions)>=32:dataset_sessions.pop(next(iter(dataset_sessions)))
            dataset_ref=secrets.token_urlsafe(24)
            dataset_sessions[dataset_ref]={"owner":owner,"dataset_ref":dataset_ref,"dataset_name":name.strip(),"feature_names":names,"features":set(names),"samples":stored,"sample_count":len(stored),"expires":now+1800}
            return _json(respond,"201 Created",{"dataset_ref":dataset_ref,"dataset_name":name.strip(),"row_count":len(stored),"feature_count":len(names),"feature_names":names,"expires_in_seconds":1800})
        if path.startswith("/api/datasets/"):
            method=environ.get("REQUEST_METHOD","")
            if method=="GET":
                dataset_ref=path.rsplit("/",1)[-1];session=dataset_sessions.get(dataset_ref)
                if not session or session["expires"]<=time.monotonic():
                    if session:dataset_sessions.pop(dataset_ref,None)
                    return _json(respond,"410 Gone",{"error":"This registered dataset session expired. Return to Intelligence Lab or Model Arena and register the CSV again."})
                if session["owner"]!=environ.get("HTTP_X_OBSCURA_SESSION",""):return _json(respond,"403 Forbidden",{"error":"This dataset belongs to a different browser session."})
                return _json(respond,"200 OK",{"dataset_ref":dataset_ref,"dataset_name":session["dataset_name"],"row_count":session["sample_count"],"feature_count":len(session["feature_names"]),"feature_names":session["feature_names"],"expires_in_seconds":max(0,int(session["expires"]-time.monotonic()))})
            return _json(respond,"405 Method Not Allowed",{"error":"Use POST to register a dataset and GET to inspect its session."})
        if path.startswith("/api/circuit-studio"):
            method=environ.get("REQUEST_METHOD","")
            if path=="/api/circuit-studio/dataset-session":
                return _json(respond,"410 Gone",{"error":"Dataset registration moved to the shared /api/datasets/register endpoint."})
            if path=="/api/circuit-studio/configurations" and method=="GET":
                return _json(respond,"200 OK",{"configurations":circuit_configurations(),"execution_available":True,"execution_backend":"ideal_cpu_statevector"})
            if path=="/api/circuit-studio/preview" and method=="POST":
                try: length=int(environ.get("CONTENT_LENGTH") or "")
                except ValueError: return _json(respond,"411 Length Required",{"error":"Content-Length is required."})
                if length<1:return _json(respond,"400 Bad Request",{"error":"JSON request body is required."})
                if length>max_body_bytes:return _json(respond,"413 Content Too Large",{"error":"Request body exceeds the 16 KB limit."})
                if environ.get("CONTENT_TYPE","").split(";",1)[0].strip().lower()!="application/json":
                    return _json(respond,"415 Unsupported Media Type",{"error":"Content-Type must be application/json."})
                raw=environ["wsgi.input"].read(length)
                if len(raw)!=length:return _json(respond,"400 Bad Request",{"error":"Incomplete request body."})
                try: body=json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError,json.JSONDecodeError):return _json(respond,"400 Bad Request",{"error":"Request body must contain valid UTF-8 JSON."})
                try:
                    if isinstance(body,dict) and body.get("mode")=="dataset":
                        dataset_id=body.get("dataset_ref")
                        session=dataset_sessions.get(dataset_id) if isinstance(dataset_id,str) else None
                        if not session or session["expires"]<=time.monotonic():
                            if isinstance(dataset_id,str):dataset_sessions.pop(dataset_id,None)
                            return _json(respond,"410 Gone",{"error":"This registered dataset session has expired. Return to Intelligence Lab or Model Arena and register the CSV again."})
                        if session["owner"]!=environ.get("HTTP_X_OBSCURA_SESSION",""):
                            return _json(respond,"403 Forbidden",{"error":"This dataset circuit session belongs to a different browser session."})
                        required={"mode","dataset_ref","sample_index","feature_names","qubits","depth","rotation_gate","rotation_qubits","entanglement","entangler_gate"}
                        if set(body)!=required:return _json(respond,"400 Bad Request",{"error":"Dataset preview accepts a registered dataset reference, sample index, selected feature names and circuit configuration only."})
                        if isinstance(body.get("sample_index"),bool) or not isinstance(body.get("sample_index"),int) or not 0<=body["sample_index"]<session["sample_count"]:
                            return _json(respond,"400 Bad Request",{"error":"Sample index is outside this dataset session."})
                        names=body.get("feature_names")
                        if not isinstance(names,list) or not 1<=len(names)<=8 or len(set(names))!=len(names) or any(name not in session["features"] for name in names):
                            return _json(respond,"400 Bad Request",{"error":"One or more selected features do not belong to this registered dataset."})
                        positions={name:i for i,name in enumerate(session["feature_names"])}
                        values=[session["samples"][body["sample_index"]][positions[name]] for name in names]
                        preview_body={k:v for k,v in body.items() if k not in {"dataset_ref","sample_index"}}
                        preview_body.update({"dataset_id":dataset_id,"sample_index":body["sample_index"],"features":values})
                        return _json(respond,"200 OK",dataset_circuit_preview(preview_body,session["features"]))
                    if isinstance(body,dict) and body.get("mode")=="custom":
                        return _json(respond,"200 OK",custom_circuit_preview(body))
                    return _json(respond,"200 OK",circuit_preview(body.get("feature_map") if isinstance(body,dict) else None,body.get("features") if isinstance(body,dict) else None))
                except ValueError as error:return _json(respond,"400 Bad Request",{"error":str(error)})
            if path in ("/api/circuit-studio/configurations","/api/circuit-studio/preview","/api/circuit-studio/dataset-session"):
                return _json(respond,"405 Method Not Allowed",{"error":"Circuit configurations use GET and previews use POST."})
            return _json(respond,"404 Not Found",{"error":"Circuit Studio endpoint not found."})
        if path=="/api/quantum-kernel/fit":
            if environ.get("REQUEST_METHOD")!="POST":
                return _json(respond,"405 Method Not Allowed",{"error":"Use POST to fit a quantum kernel experiment."})
            try:length=int(environ.get("CONTENT_LENGTH") or "")
            except ValueError:return _json(respond,"411 Length Required",{"error":"Content-Length is required."})
            if length<1:return _json(respond,"400 Bad Request",{"error":"Quantum-kernel experiment data is required."})
            if length>2_000_000:return _json(respond,"413 Content Too Large",{"error":"Encoded quantum experiment exceeds the 2 MB limit."})
            if environ.get("CONTENT_TYPE","").split(";",1)[0].strip().lower()!="application/json":
                return _json(respond,"415 Unsupported Media Type",{"error":"Content-Type must be application/json."})
            owner=environ.get("HTTP_X_OBSCURA_SESSION","")
            if not owner or len(owner)>128:return _json(respond,"400 Bad Request",{"error":"A valid browser session is required."})
            raw=environ["wsgi.input"].read(length)
            if len(raw)!=length:return _json(respond,"400 Bad Request",{"error":"Incomplete quantum-kernel request."})
            try:body=json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError,json.JSONDecodeError):return _json(respond,"400 Bad Request",{"error":"Request body must contain valid UTF-8 JSON."})
            now=time.monotonic()
            for key,times in list(quantum_fit_requests.items()):
                keep=[t for t in times if now-t<60]
                if keep:quantum_fit_requests[key]=keep
                else:quantum_fit_requests.pop(key,None)
            recent=quantum_fit_requests.get(owner,[])
            if len(recent)>=3:return _json(respond,"429 Too Many Requests",{"error":"This browser session reached the quantum experiment limit. Wait one minute before retrying."})
            if owner not in quantum_fit_requests and len(quantum_fit_requests)>=2048:
                quantum_fit_requests.pop(next(iter(quantum_fit_requests)))
            try:
                result=fit_quantum_kernel(body)
            except (ValueError,TypeError,OverflowError) as error:
                return _json(respond,"400 Bad Request",{"error":str(error)})
            except Exception:
                logging.getLogger(__name__).exception("Quantum kernel fit failed")
                return _json(respond,"500 Internal Server Error",{"error":"Quantum-kernel fitting failed. Check the selected features and retry."})
            recent.append(now);quantum_fit_requests[owner]=recent
            return _json(respond,"200 OK",result)
        if path=="/api/qsvc/status":
            if environ.get("REQUEST_METHOD")!="GET":
                return _json(respond,"405 Method Not Allowed",{"error":"Use GET to check saved QSVC availability."})
            status,body=current_qsvc_status()
            return _json(respond,status,body)
        if path=="/api/qsvc/predict":
            if environ.get("REQUEST_METHOD")!="POST":
                return _json(respond,"405 Method Not Allowed",{"error":"Use POST for saved QSVC inference."})
            try:length=int(environ.get("CONTENT_LENGTH") or "")
            except ValueError:return _json(respond,"411 Length Required",{"error":"Content-Length is required."})
            if length<1:return _json(respond,"400 Bad Request",{"error":"Historical QSVC features are required."})
            if length>2_000_000:return _json(respond,"413 Content Too Large",{"error":"QSVC feature batch exceeds the 2 MB limit."})
            if environ.get("CONTENT_TYPE","").split(";",1)[0].strip().lower()!="application/json":
                return _json(respond,"415 Unsupported Media Type",{"error":"Content-Type must be application/json."})
            owner=environ.get("HTTP_X_OBSCURA_SESSION","")
            if not re.fullmatch(r"[a-f0-9]{32}",owner):return _json(respond,"400 Bad Request",{"error":"A valid browser session is required."})
            raw=environ["wsgi.input"].read(length)
            if len(raw)!=length:return _json(respond,"400 Bad Request",{"error":"Incomplete QSVC feature request."})
            try:body=json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError,json.JSONDecodeError):return _json(respond,"400 Bad Request",{"error":"Request body must contain valid UTF-8 JSON."})
            if not isinstance(body,dict) or set(body)!={"features"}:
                return _json(respond,"400 Bad Request",{"error":"Saved QSVC accepts historical engineered features only; labels, identifiers and transaction rows are not accepted."})
            now=time.monotonic()
            for key,times in list(qsvc_infer_requests.items()):
                keep=[t for t in times if now-t<60]
                if keep:qsvc_infer_requests[key]=keep
                else:qsvc_infer_requests.pop(key,None)
            recent=qsvc_infer_requests.get(owner,[])
            if len(recent)>=3:return _json(respond,"429 Too Many Requests",{"error":"This browser session reached the QSVC inference limit. Wait one minute before retrying."})
            if owner not in qsvc_infer_requests and len(qsvc_infer_requests)>=2048:qsvc_infer_requests.pop(next(iter(qsvc_infer_requests)))
            try:result=qsvc.infer(body["features"])
            except ValueError as error:return _json(respond,"400 Bad Request",{"error":str(error)})
            except QSVCUnavailable as error:return _json(respond,"503 Service Unavailable",{"error":str(error)})
            except Exception:
                logging.getLogger(__name__).exception("Saved QSVC inference failed")
                return _json(respond,"500 Internal Server Error",{"error":"Saved QSVC inference failed. No replacement model was used."})
            try:
                aer_probabilities=result.pop("_aer_state_probabilities")
                preview_result=circuit_preview("zz_full_r1",result["angles"][0])
                preview_probabilities=[item["probability"] for item in preview_result["execution"]["probabilities"]]
                if len(aer_probabilities)!=len(preview_probabilities):
                    raise ValueError("State probability dimensions do not match.")
                probability_error=max(abs(a-b) for a,b in zip(aer_probabilities,preview_probabilities))
                if probability_error>1e-10:
                    raise ValueError("Saved Aer map does not match the verified preview simulation.")
                result["circuit_preview"]=preview_result
                result["circuit_simulation_parity"]={"verified":True,"max_probability_difference":probability_error,
                    "comparison":"saved QSVC Aer statevector and matching ideal CPU circuit simulator"}
            except (KeyError,IndexError,TypeError,ValueError):
                logging.getLogger(__name__).exception("Saved QSVC circuit preview could not be built")
                return _json(respond,"500 Internal Server Error",{"error":"Saved QSVC returned angles that could not be rendered as its verified circuit configuration."})
            recent.append(now);qsvc_infer_requests[owner]=recent
            return _json(respond,"200 OK",result)
        if path.startswith("/api/transactions"):
            method=environ.get("REQUEST_METHOD","")
            session_id=environ.get("HTTP_X_OBSCURA_SESSION","")
            try:
                if path=="/api/transactions/evaluate" and method=="POST":
                    try: length=int(environ.get("CONTENT_LENGTH") or "")
                    except ValueError:return _json(respond,"411 Length Required",{"error":"Content-Length is required."})
                    if length<1:return _json(respond,"400 Bad Request",{"error":"A dataset evaluation request is required."})
                    if length>10_000_000:return _json(respond,"413 Content Too Large",{"error":"Dataset evaluation request exceeds the 10 MB limit."})
                    if environ.get("CONTENT_TYPE","").split(";",1)[0].strip().lower()!="application/json":return _json(respond,"415 Unsupported Media Type",{"error":"Content-Type must be application/json."})
                    raw=environ["wsgi.input"].read(length)
                    if len(raw)!=length:return _json(respond,"400 Bad Request",{"error":"Incomplete dataset evaluation request."})
                    try: body=json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError,json.JSONDecodeError):return _json(respond,"400 Bad Request",{"error":"Dataset request must contain valid UTF-8 JSON."})
                    if not isinstance(body,dict) or set(body)!={"records","label_field","field_mapping"}:return _json(respond,"400 Bad Request",{"error":"Dataset request must contain records, field_mapping, and label_field only."})
                    records=body["records"];label_field=body["label_field"];field_mapping=body["field_mapping"]
                    if not isinstance(records,list) or not 1<=len(records)<=5000:return _json(respond,"400 Bad Request",{"error":"Provide between 1 and 5,000 dataset records."})
                    if label_field is not None and (not isinstance(label_field,str) or not label_field or len(label_field)>128):return _json(respond,"400 Bad Request",{"error":"label_field must be a column name or null."})
                    if not isinstance(field_mapping,dict) or set(field_mapping)!=set(RAW_FIELDS) or any(not isinstance(v,str) or not v or len(v)>128 for v in field_mapping.values()) or len(set(field_mapping.values()))!=len(RAW_FIELDS):return _json(respond,"400 Bad Request",{"error":"Map each RF V2 input to a distinct source column."})
                    if label_field is not None and label_field in field_mapping.values():return _json(respond,"400 Bad Request",{"error":"Ground-truth label cannot be mapped to an RF V2 input feature."})
                    if not re.fullmatch(r"[a-f0-9]{32}",session_id):return _json(respond,"400 Bad Request",{"error":"A valid X-Obscura-Session UUID is required."})
                    idem=environ.get("HTTP_IDEMPOTENCY_KEY","")
                    if not re.fullmatch(r"[A-Za-z0-9_-]{16,80}",idem):return _json(respond,"400 Bad Request",{"error":"A valid Idempotency-Key is required."})
                    now=time.monotonic()
                    for cache_key in list(dataset_run_cache):
                        if dataset_run_cache[cache_key][1]<=now:dataset_run_cache.pop(cache_key,None)
                    cache_key=(session_id,idem);digest=hashlib.sha256(raw).hexdigest()
                    previous=dataset_run_cache.get(cache_key)
                    if previous:
                        if previous[0]!=digest:return _json(respond,"409 Conflict",{"error":"This Idempotency-Key was already used for a different dataset evaluation."})
                        dataset_run_cache.move_to_end(cache_key)
                        cached=dict(previous[2]);cached["idempotent_replay"]=True
                        return _json(respond,"200 OK",cached)
                    normalized=[]
                    for record in records:
                        if not isinstance(record,dict) or set(record) not in ({"row_index","features","label"},{"row_index","features","label","source_error"}):return _json(respond,"400 Bad Request",{"error":"Each dataset record must contain row_index, mapped features, label, and optional source_error only."})
                        if record["label"] is not None and (isinstance(record["label"],(dict,list)) or len(str(record["label"]))>256):return _json(respond,"400 Bad Request",{"error":"Fraud labels must be scalar values no longer than 256 characters."})
                        if label_field is None and record["label"] is not None:return _json(respond,"400 Bad Request",{"error":"Labels cannot be supplied when label_field is null."})
                        if record.get("source_error") is not None and (not isinstance(record["source_error"],str) or not record["source_error"] or len(record["source_error"])>200):return _json(respond,"400 Bad Request",{"error":"source_error must be a short row validation reason."})
                        clean={"row_index":record["row_index"],"features":record["features"]}
                        if record.get("source_error") is not None:clean["source_error"]=record["source_error"]
                        normalized.append(clean)
                    for run_session,requests in list(dataset_run_requests.items()):
                        recent_requests=[t for t in requests if now-t<60]
                        if recent_requests:dataset_run_requests[run_session]=recent_requests
                        else:dataset_run_requests.pop(run_session,None)
                    recent=[t for t in dataset_run_requests.get(session_id,[]) if now-t<60]
                    if len(recent)>=5:return _json(respond,"429 Too Many Requests",{"error":"This browser session reached the dataset evaluation limit. Wait one minute before retrying."})
                    if session_id not in dataset_run_requests and len(dataset_run_requests)>=2048:
                        dataset_run_requests.pop(next(iter(dataset_run_requests)))
                    recent.append(now);dataset_run_requests[session_id]=recent
                    started=time.perf_counter()
                    inference=rf_v2.score_dataset(normalized)
                    result=evaluation_response(inference,records,label_field,(time.perf_counter()-started)*1000)
                    result["idempotent_replay"]=False
                    dataset_run_cache[cache_key]=(digest,now+1800,result)
                    while len(dataset_run_cache)>64:dataset_run_cache.popitem(last=False)
                    return _json(respond,"200 OK",result)
                if path=="/api/transactions/models" and method=="GET":
                    rf_status=rf_v2.status()
                    models=[
                        {"id":"educational_simulation","name":"Educational Fraud Simulation","status":"available","provenance":"Session-scoped deterministic demonstration rules."},
                        rf_status]
                    query=parse_qs(environ.get("QUERY_STRING",""),keep_blank_values=True)
                    include_qsvc=query.get("include_qsvc",["true"])[0].strip().lower() not in ("0","false","no")
                    if include_qsvc:
                        qsvc_http_status,qsvc_status=current_qsvc_status()
                        models.append({"id":"qsvc_research","name":"Saved Phase 2.5 QSVC","status":"available" if qsvc_http_status=="200 OK" else "unavailable",
                         "inference_available":qsvc_http_status=="200 OK","threshold":qsvc_status.get("threshold"),
                         "provenance":"Frozen saved model and preprocessing; isolated CPU statevector inference, no retraining or QPU execution.",
                         **({} if qsvc_http_status=="200 OK" else {"error":qsvc_status.get("error","Saved QSVC is unavailable.")})})
                    return _json(respond,"200 OK",{"models":models,
                        "default_model":"educational_simulation"})
                if path=="/api/transactions/models":
                    return _json(respond,"405 Method Not Allowed",{"error":"Use GET to inspect model availability."})
                if path=="/api/transactions/evaluate":
                    return _json(respond,"405 Method Not Allowed",{"error":"Use POST to evaluate a transaction dataset."})
                if path=="/api/transactions/simulate" and method=="POST":
                    try: length=int(environ.get("CONTENT_LENGTH") or "")
                    except ValueError: return _json(respond,"411 Length Required",{"error":"Content-Length is required."})
                    if length<1: return _json(respond,"400 Bad Request",{"error":"JSON request body is required."})
                    if length>max_body_bytes: return _json(respond,"413 Content Too Large",{"error":"Request body exceeds the 16 KB demo limit."})
                    if environ.get("CONTENT_TYPE","").split(";",1)[0].strip().lower()!="application/json":
                        return _json(respond,"415 Unsupported Media Type",{"error":"Content-Type must be application/json."})
                    raw=environ["wsgi.input"].read(length)
                    if len(raw)!=length: return _json(respond,"400 Bad Request",{"error":"Incomplete request body."})
                    try: payload=json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError,json.JSONDecodeError): return _json(respond,"400 Bad Request",{"error":"Request body must contain valid UTF-8 JSON."})
                    result=simulations.simulate(session_id,environ.get("HTTP_IDEMPOTENCY_KEY",""),payload)
                    return _json(respond,"200 OK",result)
                if path=="/api/transactions/rf-v2" and method=="POST":
                    try: length=int(environ.get("CONTENT_LENGTH") or "")
                    except ValueError:return _json(respond,"411 Length Required",{"error":"Content-Length is required."})
                    if length<1:return _json(respond,"400 Bad Request",{"error":"JSON request body is required."})
                    if length>max_body_bytes:return _json(respond,"413 Content Too Large",{"error":"Request body exceeds the 16 KB demo limit."})
                    if environ.get("CONTENT_TYPE","").split(";",1)[0].strip().lower()!="application/json":
                        return _json(respond,"415 Unsupported Media Type",{"error":"Content-Type must be application/json."})
                    raw=environ["wsgi.input"].read(length)
                    if len(raw)!=length:return _json(respond,"400 Bad Request",{"error":"Incomplete request body."})
                    try: payload=json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError,json.JSONDecodeError):return _json(respond,"400 Bad Request",{"error":"Request body must contain valid UTF-8 JSON."})
                    return _json(respond,"200 OK",rf_v2.score(session_id,environ.get("HTTP_IDEMPOTENCY_KEY",""),payload))
                if path=="/api/transactions/rf-v2":
                    return _json(respond,"405 Method Not Allowed",{"error":"Use POST for RF V2 inference."})
                if path=="/api/transactions/simulate":
                    return _json(respond,"405 Method Not Allowed",{"error":"Use POST for transaction simulation."})
                if path=="/api/transactions/session" and method=="GET":
                    return _json(respond,"200 OK",{"source":"educational_simulation","transactions":simulations.session_transactions(session_id)})
                if path=="/api/transactions/session":
                    return _json(respond,"405 Method Not Allowed",{"error":"Use GET for session history."})
                if path=="/api/transactions/reset" and method=="POST":
                    rf_v2.reset(session_id)
                    return _json(respond,"200 OK",simulations.reset(session_id))
                if path=="/api/transactions/reset":
                    return _json(respond,"405 Method Not Allowed",{"error":"Use POST to reset the session."})
                match=re.fullmatch(r"/api/transactions/(demo_tx_[a-f0-9]{32})(/replay)?",path)
                if match and method=="GET" and not match.group(2):
                    return _json(respond,"200 OK",simulations.get_transaction(session_id,match.group(1)))
                if match and method=="POST" and match.group(2):
                    return _json(respond,"200 OK",simulations.replay(session_id,match.group(1)))
                if match:
                    return _json(respond,"405 Method Not Allowed",{"error":"Use GET to retrieve a transaction or POST to replay it."})
                return _json(respond,"404 Not Found",{"error":"Transaction endpoint not found."})
            except SimulationError as error:
                phrase={400:"Bad Request",404:"Not Found",409:"Conflict",429:"Too Many Requests",503:"Service Unavailable"}.get(error.status,"Bad Request")
                return _json(respond,f"{error.status} {phrase}",{"error":error.message})
            except RFV2Error as error:
                phrase={400:"Bad Request",404:"Not Found",409:"Conflict",429:"Too Many Requests",503:"Service Unavailable"}.get(error.status,"Bad Request")
                return _json(respond,f"{error.status} {phrase}",{"error":error.message})
        if environ.get("REQUEST_METHOD")!="GET": return _json(respond,"405 Method Not Allowed",{"error":"GET only"})
        query=environ.get("QUERY_STRING","")
        if re.search(r"%(?![0-9a-fA-F]{2})",query): return _json(respond,"400 Bad Request",{"error":"Malformed query encoding"})
        try: q=parse_qs(query,keep_blank_values=True,strict_parsing=True,max_num_fields=30,encoding="utf-8",errors="strict")
        except (ValueError,UnicodeDecodeError): return _json(respond,"400 Bad Request",{"error":"Malformed query string"})
        if path.startswith("/api/") and not path.startswith("/api/quantum/"):
            return _json(respond,"404 Not Found",{"error":"Not found"})
        if not path.startswith("/api/"):
            # Serve only files rooted under the existing public directory.
            public=(Path(__file__).resolve().parents[1]/"public").resolve()
            rel="index.html" if path in ("", "/") else path.lstrip("/")
            target=(public/rel).resolve()
            if not target.is_relative_to(public) or not target.is_file():
                return _json(respond,"404 Not Found",{"error":"Not found"})
            raw=target.read_bytes(); mime=mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            respond("200 OK",[("Content-Type",mime),("Content-Length",str(len(raw))),("X-Content-Type-Options","nosniff")])
            return [raw]
        endpoint=path[len("/api/quantum/"):]
        if endpoint=="overview":
            statuses=defaultdict(int)
            for r in rows: statuses[r["status"]]+=1
            best=max((r for r in rows if isinstance(r["metrics"].get("validation"),dict) and r["metrics"]["validation"].get("average_precision") is not None),key=lambda r:r["metrics"]["validation"]["average_precision"],default=None)
            return _json(respond,"200 OK",{"experiment_count":len(rows),"phases":len(data["phases"]),"status_counts":dict(statuses),"best_validation":public_record(best) if best else None,"phase5_gate":data["phase5_gate"],"phase5_notice":"Validation result only — future evaluation pending."})
        if endpoint=="phases": return _json(respond,"200 OK",{"phases":[{"phase_id":k,**v} for k,v in data["phases"].items()]})
        if endpoint=="comparisons": return _json(respond,"200 OK",_comparisons(data))
        if endpoint=="reports": return _json(respond,"200 OK",{"reports":list(REPORTS.values())})
        if endpoint.startswith("reports/"):
            slug=endpoint[8:]
            if slug not in REPORTS: return _json(respond,"404 Not Found",{"error":"Report not found"})
            return _json(respond,"200 OK",REPORTS[slug])
        if endpoint=="experiments":
            allowed={"phase","model","status","evaluation_split","q","sort","order","offset","limit"}
            if set(q)-allowed: return _json(respond,"400 Bad Request",{"error":"Unsupported query parameter"})
            if any(len(v)!=1 for v in q.values()): return _json(respond,"400 Bad Request",{"error":"Duplicate query parameters are not allowed"})
            get=lambda key,default="":q.get(key,[default])[0]
            for field,values in (("phase",{r["phase_id"] for r in rows}), ("status",{r["status"] for r in rows}), ("evaluation_split",{"validation","test","none"})):
                if get(field) and get(field) not in values:return _json(respond,"400 Bad Request",{"error":f"Invalid {field}"})
            model=get("model"); models={r["model_type"] for r in rows}
            if model and model not in models:return _json(respond,"400 Bad Request",{"error":"Invalid model"})
            search=get("q").lower()
            if len(search)>120:return _json(respond,"400 Bad Request",{"error":"Search too long"})
            filtered=[]
            for r in rows:
                if get("phase") and r["phase_id"]!=get("phase"):continue
                if model and r["model_type"]!=model:continue
                if get("status") and r["status"]!=get("status"):continue
                if get("evaluation_split")=="validation" and r["metrics"].get("validation") is None:continue
                if get("evaluation_split")=="test" and r["metrics"].get("test") is None:continue
                if get("evaluation_split")=="none" and (r["metrics"].get("validation") is not None or r["metrics"].get("test") is not None):continue
                if search and search not in (r["name"]+" "+r["representation"]+" "+r["phase_name"]).lower():continue
                filtered.append(r)
            sort=get("sort","phase"); order=get("order","asc")
            if sort not in {"phase","name","status","validation_ap","test_ap","rows"} or order not in {"asc","desc"}:return _json(respond,"400 Bad Request",{"error":"Invalid sort"})
            def key(r):
                if sort=="phase":return (list(data["phase_order"]).index(r["phase_id"]),r["stage"] or "",r["experiment_id"])
                if sort in ("validation_ap","test_ap"):return (r["metrics"]["validation" if sort=="validation_ap" else "test"] or {}).get("average_precision",-1)
                if sort=="rows":return r["dataset"].get("test_rows") or r["dataset"].get("validation_rows") or 0
                return str(r["name"] if sort=="name" else r["status"]).lower()
            filtered.sort(key=key,reverse=order=="desc")
            try: offset=int(get("offset","0"));limit=int(get("limit","25"))
            except ValueError:return _json(respond,"400 Bad Request",{"error":"offset and limit must be integers"})
            if offset<0 or limit<1 or limit>100:return _json(respond,"400 Bad Request",{"error":"offset >= 0 and limit 1..100 required"})
            return _json(respond,"200 OK",{"total":len(filtered),"offset":offset,"limit":limit,"experiments":[public_record(r) for r in filtered[offset:offset+limit]]})
        match=re.fullmatch(r"experiments/([A-Za-z0-9._-]{1,128})",endpoint)
        if match:
            row=next((r for r in rows if r["experiment_id"]==match.group(1)),None)
            return _json(respond,"200 OK",{"experiment":public_record(row)}) if row else _json(respond,"404 Not Found",{"error":"Experiment not found"})
        return _json(respond,"404 Not Found",{"error":"Not found"})
    def safe_app(environ,start_response):
        try: return app(environ,start_response)
        except Exception:
            logging.exception("Unhandled research API error")
            payload=b'{"error":"Internal server error"}'
            headers=[("Content-Type","application/json; charset=utf-8"),("Content-Length",str(len(payload))),("Cache-Control","no-store"),("Vary","Origin")]
            origin=environ.get("HTTP_ORIGIN","")
            if origin in allowed_origins: headers.append(("Access-Control-Allow-Origin",origin))
            start_response("500 Internal Server Error",headers)
            return [payload]
    return safe_app

application=create_app()
