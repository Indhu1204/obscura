"""Run the isolated Phase 3 representation and hybrid-classifier study."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time, traceback
from pathlib import Path

import joblib
import numpy as np
import psutil
import yaml
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
ACTIVE_RUN_DIR: Path | None = None
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(ROOT / "src"))
from obscura_phase3.autoencoder import DenseAutoencoder
from obscura_phase3.encoding import LatentScaler, anomaly_angles, fit_anomaly_scaler, fit_classical_scaler
from obscura_quantum.aer_statevectors import AerFeatureStateEncoder, AerStatevectorKernel
from obscura_quantum.evaluation import evaluate, select_threshold
from obscura_quantum.feature_map import build_feature_map
from obscura_quantum.qsvc_model import build_qsvc
from obscura_quantum.quantum_kernel import diagnose_kernel
from obscura_quantum.sampling import assert_identical_ids


def sha(arr):
    x = np.ascontiguousarray(arr)
    return hashlib.sha256(x.view(np.uint8)).hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def atomic_npz(path, **values):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **values)
    os.replace(tmp, path)


def cache_states(encoder, angles, cache_dir, label):
    key = sha(angles) + "_q4_zz_reps1_full_aer_statevector"
    dest = cache_dir / f"states_{key}.npy"
    if dest.exists():
        states = np.load(dest, mmap_mode="r", allow_pickle=False)
        if states.shape != (len(angles), 16) or states.dtype != np.complex128:
            raise ValueError(f"Cached Aer statevectors have an invalid shape: {dest}")
        return states, 0.0, True, key
    # Persist progress between moderate chunks. An interruption only loses the
    # current chunk; rerunning with --resume continues from the saved row count.
    temp = dest.with_suffix(".partial.npy")
    progress_path = dest.with_suffix(".partial.json")
    chunk_rows = max(encoder.batch_size, 4096)
    done = 0
    if temp.exists() and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("key") != key:
            raise ValueError("Partial Aer cache key differs from requested circuit/input")
        done = int(progress["rows_completed"])
        states = np.lib.format.open_memmap(temp, mode="r+")
        if states.shape != (len(angles), 16) or done < 0 or done > len(angles):
            raise ValueError("Partial Aer statevector checkpoint has invalid shape/progress")
    else:
        states = np.lib.format.open_memmap(temp, mode="w+", dtype=np.complex128, shape=(len(angles), 16))
        atomic_json(progress_path, {"key": key, "rows_completed": 0, "rows_total": len(angles), "label": label})
    tick = time.perf_counter()
    for start in range(done, len(angles), chunk_rows):
        end = min(start + chunk_rows, len(angles))
        states[start:end] = encoder.encode(angles[start:end])
        states.flush()
        atomic_json(progress_path, {"key": key, "rows_completed": end, "rows_total": len(angles), "label": label})
        if ACTIVE_RUN_DIR is not None:
            atomic_json(ACTIVE_RUN_DIR / "progress.json", {"stage": "aer_statevector_encoding", "representation": label,
                "rows_completed": end, "rows_total": len(angles), "cache_key": key})
    elapsed = time.perf_counter() - tick
    states.flush()
    del states
    os.replace(temp, dest)
    completed_states = np.load(dest, mmap_mode="r", allow_pickle=False)
    print(f"[{label}] Aer encoded {len(angles):,} rows in {elapsed:.1f}s; state cache saved", flush=True)
    return completed_states, elapsed, False, key


def score_batched(model, values, rows, label):
    out = np.empty(len(values), dtype=np.float64)
    tick = time.perf_counter()
    for lo in range(0, len(values), rows):
        hi = min(lo + rows, len(values))
        out[lo:hi] = model.decision_function(values[lo:hi])
        if hi == len(values) or hi % max(rows * 20, rows) == 0:
            print(f"[{label}] scored {hi:,}/{len(values):,} rows", flush=True)
    return out, time.perf_counter() - tick


def fit_rbf(name, xtr, ytr, xval, xtest, cfg, arrays, result):
    model_cfg = cfg["models"]["rbf_svm"]
    model = SVC(C=model_cfg["c"], gamma=model_cfg["gamma"], class_weight=model_cfg["class_weight"])
    tick = time.perf_counter(); model.fit(xtr, ytr); fit_seconds = time.perf_counter() - tick
    val_scores, val_seconds = score_batched(model, xval, cfg["experiment"]["score_batch_rows"], name + "/validation")
    threshold = select_threshold(arrays["y_val"], val_scores, cfg["experiment"]["minimum_validation_precision"])
    test_scores, test_seconds = score_batched(model, xtest, cfg["experiment"]["score_batch_rows"], name + "/test")
    score_key = name.replace(" ", "_")
    arrays[score_key + "_val_scores"] = val_scores
    arrays[score_key + "_test_scores"] = test_scores
    result[name] = {"classifier": "sklearn.svm.SVC(RBF)", "fit_seconds": fit_seconds,
                    "validation_scoring_seconds": val_seconds, "test_scoring_seconds": test_seconds,
                    "threshold_selection": threshold, "threshold_source": "validation window only"}


def fit_qsvc(name, train_angles, val_angles, test_angles, y_train, cfg, feature_map,
             encoder, cache_dir, arrays, result, timer):
    qcfg = cfg["experiment"]
    process = psutil.Process()
    kernel = AerStatevectorKernel(feature_map)
    start_memory = process.memory_info().rss
    state_timing = {}
    state_keys = {}
    for part, x in (("train", train_angles), ("val", val_angles)):
        states, seconds, cached, key = cache_states(encoder, x, cache_dir, name + "/" + part)
        state_timing[part] = {"seconds": seconds, "cached": cached, "rows": len(x)}
        state_keys[part] = key
        if part == "train": train_states = states
        else: val_states = states
    kernel.register(train_angles, train_states)
    k_train = kernel.evaluate(train_angles)
    diagnostics = diagnose_kernel(k_train)
    if list(k_train.shape) != [len(train_angles), len(train_angles)] or not diagnostics["finite"] or not diagnostics["symmetric_within_tolerance"]:
        raise RuntimeError(f"Invalid {name} training quantum kernel: {diagnostics}")
    qsvc = build_qsvc(kernel)
    tick = time.perf_counter(); qsvc.fit(train_angles, y_train); fit_seconds = time.perf_counter() - tick
    # Validation is exposed only after the supervised fit is complete.
    kernel.register(val_angles, val_states)
    val_scores, val_seconds = score_batched(qsvc, val_angles, qcfg["score_batch_rows"], name + "/validation")
    threshold = select_threshold(arrays["y_val"], val_scores, qcfg["minimum_validation_precision"])
    # The untouched test representation is encoded and registered only after
    # fitting and validation-only operating-threshold selection are complete.
    test_states, test_encode_seconds, test_cached, test_key = cache_states(
        encoder, test_angles, cache_dir, name + "/test")
    state_timing["test"] = {"seconds": test_encode_seconds, "cached": test_cached, "rows": len(test_angles)}
    state_keys["test"] = test_key
    encoded_seconds = sum(v["seconds"] for v in state_timing.values())
    timer["quantum_encoding_seconds"] += encoded_seconds
    if encoded_seconds > qcfg["max_quantum_encoding_seconds_per_representation"]:
        raise RuntimeError(f"{name} exceeded per-representation quantum encoding budget")
    if timer["quantum_encoding_seconds"] > qcfg["max_total_quantum_encoding_seconds"]:
        raise RuntimeError("Phase 3 exceeded total quantum encoding budget")
    kernel.register(test_angles, test_states)
    test_scores, test_seconds = score_batched(qsvc, test_angles, qcfg["score_batch_rows"], name + "/test")
    score_key = name.replace(" ", "_")
    arrays[score_key + "_val_scores"] = val_scores
    arrays[score_key + "_test_scores"] = test_scores
    result[name] = {"classifier": "Qiskit QSVC with exact cached Aer ZZ fidelity kernel",
                    "qubits": feature_map.num_qubits, "feature_map_reps": 1,
                    "training_kernel_diagnostics": diagnostics,
                    "training_kernel_shape": list(k_train.shape),
                    "training_kernel_bytes": int(k_train.nbytes),
                    "statevector_encoding": state_timing,
                    "statevector_cache_keys": state_keys,
                    "test_statevectors_encoded_after_fit_and_validation_threshold": True,
                    "fit_seconds_after_state_encoding": fit_seconds,
                    "validation_scoring_seconds": val_seconds, "test_scoring_seconds": test_seconds,
                    "peak_working_set_bytes": int(getattr(process.memory_info(), "peak_wset", process.memory_info().rss)),
                    "rss_before_bytes": int(start_memory),
                    "threshold_selection": threshold, "threshold_source": "validation window only"}


def bootstrap_ap(y, scores, seed=20261212, replicates=200):
    """Paired stratified bootstrap over fixed test examples; descriptive 95% CI."""
    from sklearn.metrics import average_precision_score
    y = np.asarray(y, dtype=np.int8); scores = np.asarray(scores, dtype=np.float64)
    pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
    if len(pos) < 2 or len(neg) < 2:
        return {"replicates": 0, "ci95": None}
    rng = np.random.default_rng(seed)
    values = np.empty(replicates)
    for i in range(replicates):
        ix = np.concatenate((rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)))
        values[i] = average_precision_score(y[ix], scores[ix])
    return {"replicates": replicates, "ci95": [float(v) for v in np.quantile(values, [0.025, 0.975])],
            "bootstrap_mean": float(values.mean()), "seed": seed, "stratified": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", help="Unique output run folder; existing folders are never overwritten")
    parser.add_argument("--resume", action="store_true", help="Resume an incomplete Phase 3 run and reuse completed Aer caches")
    args = parser.parse_args()
    cfg = yaml.safe_load((HERE / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    exp = cfg["experiment"]
    run_id = args.run_id or exp["run_id"]
    if not run_id.replace("_", "").replace("-", "").isalnum():
        raise SystemExit("run-id may contain only letters, digits, underscore and hyphen")
    run_dir = HERE / "artifacts" / run_id
    global ACTIVE_RUN_DIR
    ACTIVE_RUN_DIR = run_dir
    if run_dir.exists() and not args.resume:
        raise SystemExit(f"Refusing to overwrite existing Phase 3 run directory: {run_dir}")
    (run_dir / "cache").mkdir(parents=True, exist_ok=True)
    (HERE / "models" / run_id).mkdir(parents=True, exist_ok=True)
    atomic_json(run_dir / "status.json", {"status": "running", "run_id": run_id})
    data_path = ROOT / "artifacts" / "chronological_features.npz"
    old_samples_path = ROOT / "artifacts" / "experiment_samples.npz"
    sweep_path = ROOT / "artifacts" / "training_size_predictions.npz"
    sweep_json_path = ROOT / "artifacts" / "training_size_sweep.json"
    with np.load(data_path, allow_pickle=False) as d, np.load(old_samples_path, allow_pickle=False) as old, np.load(sweep_path, allow_pickle=False) as sw:
        ids_fit, times_fit = d["ids_fit"].astype(str), d["time_fit"].astype(str)
        ids_val_full, times_val_full = d["ids_validation"].astype(str), d["time_validation"].astype(str)
        ids_test_full, times_test_full = d["ids_test"].astype(str), d["time_test"].astype(str)
        y_fit = d["y_fit"].astype(np.int8)
        raw_fit = d["x_fit"]
        raw_val = d["x_validation"]
        y_val_full = d["y_validation"].astype(np.int8)
        raw_test = d["x_test"][:exp["test_rows"]]
        y_test = d["y_test"][:exp["test_rows"]].astype(np.int8)
        expected_train_ids = sw["ids_train_200"].astype(str)
        expected_val_ids = sw["ids_validation"][-exp["validation_rows"]:].astype(str)
        expected_test_ids = sw["ids_test"][:exp["test_rows"]].astype(str)
        assert_identical_ids(expected_train_ids, old["ids_train"])
        val_start = len(ids_val_full) - exp["validation_rows"]
        ids_val = ids_val_full[val_start:]
        times_val = times_val_full[val_start:]
        y_val = y_val_full[val_start:]
        assert_identical_ids(ids_val, expected_val_ids)
        assert_identical_ids(ids_test_full[:exp["test_rows"]], expected_test_ids)
        if not np.all(times_val[1:] >= times_val[:-1]) or not np.all(times_test_full[1:exp["test_rows"]] >= times_test_full[:exp["test_rows"]-1]):
            raise ValueError("Validation or test window is not chronological")
        if times_val[-1] >= times_test_full[0]:
            raise ValueError("Validation and test windows overlap in time")
        train_lookup = {key: i for i, key in enumerate(ids_fit)}
        if len(train_lookup) != len(ids_fit):
            raise ValueError("Training transaction IDs are not unique")
        cls_ix = np.asarray([train_lookup[x] for x in expected_train_ids], dtype=np.int64)
        rep_n = min(cfg["autoencoder"]["representation_training_rows"], len(raw_fit))
        rep_ix = np.linspace(0, len(raw_fit) - 1, rep_n, dtype=np.int64)
        rep_ids, cls_ids = ids_fit[rep_ix], ids_fit[cls_ix]
        if len(np.unique(y_fit[cls_ix])) != 2:
            raise ValueError("Classifier training sample must contain both classes")
        y_cls, y_rep = y_fit[cls_ix], y_fit[rep_ix]
        # Only the latest configured validation monitor rows are used for AE early stopping.
        monitor_n = min(cfg["autoencoder"]["validation_monitor_rows"], len(y_val))
        x_val_raw_monitor = raw_val[-monitor_n:]
        y_val_monitor = y_val_full[-monitor_n:]
        x_val_raw_window = raw_val[val_start:]
        x_test_raw_window = raw_test
        preprocessor = joblib.load(ROOT / "artifacts" / "feature_preprocessor.joblib")
        x_rep = preprocessor.transform(raw_fit[rep_ix]) / np.pi
        x_cls = preprocessor.transform(raw_fit[cls_ix]) / np.pi
        x_val_monitor = preprocessor.transform(x_val_raw_monitor) / np.pi
        x_val_window = preprocessor.transform(x_val_raw_window) / np.pi
        x_test = preprocessor.transform(x_test_raw_window) / np.pi
        baseline = {
            "ids_train": expected_train_ids,
            "ids_val": ids_val,
            "ids_test": expected_test_ids,
            "y_val": y_val,
            "y_test": y_test,
        }
        # Test labels are held in baseline only for final metrics; fitting/scoring functions never receive them.
        baseline_scores = {
            "Original RBF SVM": sw["classical_validation_scores_200"][-len(y_val):].copy(),
            "Original QSVC": sw["qsvc_validation_scores_200"][-len(y_val):].copy(),
        }
        baseline_test_scores = {
            "Original RBF SVM": sw["classical_test_scores_200"][:len(y_test)].copy(),
            "Original QSVC": sw["qsvc_test_scores_200"][:len(y_test)].copy(),
        }
        assert_identical_ids(ids_val, sw["ids_validation"][-len(y_val):])
        assert_identical_ids(expected_test_ids, sw["ids_test"][:len(y_test)])

    results = {
        "configuration": cfg,
        "metadata": {
            "run_id": run_id, "seed": exp["seed"], "feature_names": ["log_amount", "amount_deviation", "avg_amount_24h", "txn_count_1h"],
            "representation_training_rows": len(rep_ix), "representation_training_id_sha256": sha(rep_ids),
            "classifier_training_rows": len(cls_ix), "classifier_training_fraud": int(y_cls.sum()), "classifier_training_legitimate": int(len(y_cls)-y_cls.sum()),
            "classifier_training_id_sha256": sha(cls_ids), "validation_rows": len(ids_val), "validation_fraud": int(y_val.sum()),
            "validation_start": str(times_val[0]), "validation_end": str(times_val[-1]), "validation_id_sha256": sha(ids_val),
            "test_rows": len(expected_test_ids), "test_start": str(times_test_full[0]),
            "test_end": str(times_test_full[len(y_test)-1]), "test_id_sha256": sha(expected_test_ids),
            "preprocessing": "unchanged Phase 2.5 training-only imputation, clipping and [0,pi] mapping; divided by pi for bounded MSE",
            "validation_threshold_window": "latest 10,000 rows of chronological validation; matches Phase 2.5 initial saved run",
            "test_labels_used_before_final_metrics": False,
            "latent_dim": cfg["autoencoder"]["latent_dim"], "candidate_latent_dims_8_16_run": False,
            "quantum_circuit": "existing 4-qubit ZZFeatureMap, reps=1, full entanglement, unchanged",
            "quantum_simulator": "AerSimulator(method=statevector), exact statevector fidelity; no hardware",
        },
        "models": {},
        "representation_learners": {},
    }
    arrays = {"ids_train": expected_train_ids, "ids_val": ids_val, "ids_test": expected_test_ids,
              "y_val": y_val, "y_test": y_test}
    val_scores_by_model, test_scores_by_model = {}, {}
    for model_name in ("Original RBF SVM", "Original QSVC"):
        selection = select_threshold(y_val, baseline_scores[model_name], exp["minimum_validation_precision"])
        arrays[model_name.replace(" ", "_") + "_val_scores"] = baseline_scores[model_name]
        arrays[model_name.replace(" ", "_") + "_test_scores"] = baseline_test_scores[model_name]
        results["models"][model_name] = {"source": "read-only Phase 2.5 training_size_predictions.npz; same 200 classifier IDs",
            "threshold_selection": selection, "threshold_source": "validation only"}
        val_scores_by_model[model_name] = baseline_scores[model_name]
        test_scores_by_model[model_name] = baseline_test_scores[model_name]

    # Train/test representation learners only on chronological fit data; checkpoints are phase3-local.
    ae_cfg = cfg["autoencoder"]
    hidden = ae_cfg["hidden_dim"]
    pos_count = max(int(y_rep.sum()), 1); neg_count = len(y_rep) - int(y_rep.sum())
    pos_weight = min(neg_count / pos_count, ae_cfg["positive_class_weight_cap"])
    learners = {}
    for name, supervised in (("autoencoder", False), ("fraud_aware_autoencoder", True)):
        model = DenseAutoencoder(input_dim=4, hidden_dim=hidden, latent_dim=ae_cfg["latent_dim"], seed=exp["seed"],
            learning_rate=ae_cfg["learning_rate"], supervised=supervised, positive_weight=pos_weight,
            supervised_loss_weight=ae_cfg["supervised_loss_weight"])
        checkpoint = HERE / "models" / run_id / f"{name}_best.npz"
        fit = model.fit(x_rep, x_val_monitor, y_train=y_rep if supervised else None,
            y_validation=y_val_monitor if supervised else None, max_epochs=ae_cfg["max_epochs"],
            batch_size=ae_cfg["batch_size"], patience=ae_cfg["early_stopping_patience"],
            min_delta=ae_cfg["min_delta"], checkpoint_path=checkpoint, seed=exp["seed"])
        results["representation_learners"][name] = {"architecture": f"4-{hidden}-{ae_cfg['latent_dim']}-{hidden}-4",
            "activation": "ReLU / tanh latent / ReLU / sigmoid reconstruction", "loss": "normalized continuous-feature MSE" + (" + weighted fraud BCE head" if supervised else ""),
            "train_rows": len(x_rep), "train_id_sha256": sha(rep_ids), "supervised_loss_weight": ae_cfg["supervised_loss_weight"] if supervised else 0.0,
            "positive_class_weight": float(pos_weight) if supervised else None, "best_epoch": fit.best_epoch,
            "epochs_run": fit.epochs_run, "best_validation_loss": fit.best_validation_loss,
            "training_seconds": fit.training_seconds, "checkpoint": str(checkpoint.relative_to(HERE))}
        atomic_json(run_dir / f"{name}_history.json", {"history": fit.history})
        learners[name] = model
        print(f"[{name}] completed best epoch {fit.best_epoch}/{fit.epochs_run} in {fit.training_seconds:.1f}s", flush=True)

    # Encode each split with each learner and fit all latent scalers on representation-training rows only.
    rep = {}
    for name, model in learners.items():
        z_rep = model.encode(x_rep); z_cls = model.encode(x_cls)
        z_val = model.encode(x_val_window); z_test = model.encode(x_test)
        latent_scale = LatentScaler(ae_cfg["latent_dim"]).fit(z_rep)
        z_angles_rep = latent_scale.transform(z_rep)
        z_angles_cls = latent_scale.transform(z_cls)
        z_angles_val = latent_scale.transform(z_val)
        z_angles_test = latent_scale.transform(z_test)
        class_scale = fit_classical_scaler(z_rep)
        z_class_rep = class_scale.transform(z_rep)
        z_class_cls = class_scale.transform(z_cls)
        z_class_val = class_scale.transform(z_val)
        z_class_test = class_scale.transform(z_test)
        err_rep = model.anomaly_score(x_rep)
        err_cls = model.anomaly_score(x_cls)
        err_val = model.anomaly_score(x_val_window)
        err_test = model.anomaly_score(x_test)
        anomaly_scale = fit_anomaly_scaler(err_rep)
        a_rep = anomaly_scale.transform(err_rep.reshape(-1, 1)).ravel()
        a_cls = anomaly_scale.transform(err_cls.reshape(-1, 1)).ravel()
        a_val = anomaly_scale.transform(err_val.reshape(-1, 1)).ravel()
        a_test = anomaly_scale.transform(err_test.reshape(-1, 1)).ravel()
        a_class_rep = np.column_stack((z_class_rep, a_rep))
        a_class_cls = np.column_stack((z_class_cls, a_cls))
        a_class_val = np.column_stack((z_class_val, a_val))
        a_class_test = np.column_stack((z_class_test, a_test))
        name_key = "fraud_aware" if name.startswith("fraud_aware") else "plain"
        rep[name_key] = {"model": model, "z_angle": (z_angles_cls, z_angles_val, z_angles_test),
            "z_class": (z_class_cls, z_class_val, z_class_test),
            "za_class": (a_class_cls, a_class_val, a_class_test),
            "anomaly": (a_cls, a_val, a_test), "z_angles_all": (z_angles_cls, z_angles_val, z_angles_test)}
        if name_key == "plain":
            fit_rbf("Autoencoder + RBF SVM", z_class_cls, y_cls, z_class_val, z_class_test,
                    cfg, arrays, results["models"])
            fit_rbf("Latent + reconstruction error + RBF SVM", a_class_cls, y_cls, a_class_val, a_class_test,
                    cfg, arrays, results["models"])
        else:
            fit_rbf("Fraud-aware Autoencoder + RBF SVM", z_class_cls, y_cls, z_class_val, z_class_test,
                    cfg, arrays, results["models"])
        atomic_npz(run_dir / f"{name_key}_representation_diagnostics.npz",
            z_train=z_cls, z_val=z_val, z_test=z_test, anomaly_train=err_cls,
            anomaly_val=err_val, anomaly_test=err_test)

    # Benchmark Aer first and extrapolate from observed Phase 2.5 100k throughput.
    feature_map = build_feature_map(4, reps=exp["feature_map_reps"])
    encoder = AerFeatureStateEncoder(feature_map, batch_size=exp["aer_batch_size"], seed=exp["seed"])
    quantum_models = [
        ("Autoencoder + QSVC", "plain", "latent"),
        ("Latent + reconstruction error + QSVC", "plain", "anomaly"),
        ("Fraud-aware Autoencoder + QSVC", "fraud_aware", "latent"),
    ]
    benchmark_angles = rep["plain"]["z_angle"][1][:exp["benchmark_rows"]]
    bench_t0 = time.perf_counter(); _ = encoder.encode(benchmark_angles); bench_seconds = time.perf_counter() - bench_t0
    phase2_seconds_per_row = 957.803587 / 100000.0
    seconds_per_row = max(bench_seconds / max(1, len(benchmark_angles)), phase2_seconds_per_row)
    quantum_rows = len(cls_ix) + len(ids_val) + len(expected_test_ids)
    projected_each = quantum_rows * seconds_per_row
    projected_total = projected_each * len(quantum_models)
    benchmark = {"benchmark_rows": len(benchmark_angles), "benchmark_seconds": bench_seconds,
        "benchmark_seconds_per_row": bench_seconds / max(1, len(benchmark_angles)),
        "phase2_5_100k_seconds_per_row_reference": phase2_seconds_per_row,
        "budget_rate_used_seconds_per_row": seconds_per_row, "rows_per_quantum_representation": quantum_rows,
        "estimated_seconds_each": projected_each, "estimated_total_for_configured_quantum_models_seconds": projected_total,
        "per_representation_budget_seconds": exp["max_quantum_encoding_seconds_per_representation"],
        "total_encoding_budget_seconds": exp["max_total_quantum_encoding_seconds"],
        "full_test_run_started": False}
    atomic_json(run_dir / "quantum_benchmark.json", benchmark)
    print("[quantum benchmark] " + json.dumps(benchmark), flush=True)
    if projected_each > exp["max_quantum_encoding_seconds_per_representation"] or projected_total > exp["max_total_quantum_encoding_seconds"]:
        atomic_json(run_dir / "status.json", {"status": "stopped_before_full_quantum_evaluation", "reason": "Conservative projected Aer encoding cost exceeds configured budget", "benchmark": benchmark})
        raise SystemExit("Budget guard stopped before full quantum predictions; classical autoencoder ablations are complete and saved.")

    timer = {"quantum_encoding_seconds": 0.0}
    for model_label, rep_name, component in quantum_models:
        zcls, zval, ztest = rep[rep_name]["z_angle"]
        if component == "latent":
            angles_train, angles_val, angles_test = zcls, zval, ztest
        else:
            # Five inputs (four latents plus error) are explicitly averaged into
            # the four existing qubit angles; this is a lossy ablation projection.
            ac, av, at = rep["plain"]["anomaly"]
            angles_train = anomaly_angles(zcls, ac); angles_val = anomaly_angles(zval, av); angles_test = anomaly_angles(ztest, at)
        fit_qsvc(model_label, angles_train, angles_val, angles_test, y_cls, cfg, feature_map,
                 encoder, run_dir / "cache", arrays, results["models"], timer)
        atomic_npz(run_dir / "predictions_checkpoint.npz", **arrays)
        atomic_json(run_dir / "progress.json", {"completed_models": list(results["models"].keys()), "current_quantum_model_completed": model_label})

    # Test labels first enter the workflow here, after all model scores/thresholds are frozen.
    metrics = {}
    for model_name, model_info in results["models"].items():
        if model_name not in val_scores_by_model:
            key = model_name.replace(" ", "_")
            val_score = arrays[key + "_val_scores"]
            test_score = arrays[key + "_test_scores"]
            val_scores_by_model[model_name] = val_score
            test_scores_by_model[model_name] = test_score
        threshold = model_info["threshold_selection"]["threshold"]
        metrics[model_name] = {
            "validation": evaluate(y_val, val_scores_by_model[model_name], threshold),
            "test": evaluate(y_test, test_scores_by_model[model_name], threshold),
            "test_average_precision_bootstrap": bootstrap_ap(y_test, test_scores_by_model[model_name], exp["seed"]),
        }
    results["metrics"] = metrics
    results["metadata"]["test_fraud"] = int(y_test.sum())
    results["paired_ap_bootstrap_vs_original_rbf"] = {}
    from sklearn.metrics import average_precision_score
    y = y_test
    pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
    rng = np.random.default_rng(exp["seed"] + 1)
    paired = {name: [] for name in test_scores_by_model}
    for _ in range(200):
        ix = np.concatenate((rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)))
        for name, score in test_scores_by_model.items():
            paired[name].append(average_precision_score(y[ix], score[ix]))
    reference = np.asarray(paired["Original RBF SVM"])
    for name, values in paired.items():
        delta = np.asarray(values) - reference
        results["paired_ap_bootstrap_vs_original_rbf"][name] = {"delta_mean": float(delta.mean()),
            "delta_ci95": [float(a) for a in np.quantile(delta, [0.025, 0.975])], "replicates": len(delta), "seed": exp["seed"] + 1}
    results["runtime"] = {"quantum_encoding_seconds_total_uncached": timer["quantum_encoding_seconds"],
        "peak_working_set_bytes": int(getattr(psutil.Process().memory_info(), "peak_wset", psutil.Process().memory_info().rss)),
        "autoencoder_fit_seconds_total": sum(v["training_seconds"] for v in results["representation_learners"].values()),
        "quantum_budget_seconds": exp["max_total_quantum_encoding_seconds"],
        "quantum_encoding_budget_used_fraction": timer["quantum_encoding_seconds"] / exp["max_total_quantum_encoding_seconds"]}
    results["baseline_threshold_protocol"] = "Phase 2.5 original latest-10k validation scores; recomputed deterministically here, no test labels"
    results["status"] = "complete"
    atomic_npz(run_dir / "predictions.npz", **arrays)
    atomic_json(run_dir / "results.json", results)
    atomic_json(run_dir / "status.json", {"status": "complete", "run_id": run_id})
    print(json.dumps({name: {"AP": item["test"]["average_precision"], "precision": item["test"]["precision"], "recall": item["test"]["recall"]} for name, item in metrics.items()}, indent=2), flush=True)
    print(f"Phase 3 completed: {run_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted: Phase 3 checkpoints/cache files remain; resume with --resume. The run is not marked complete.", file=sys.stderr)
        if ACTIVE_RUN_DIR is not None and ACTIVE_RUN_DIR.exists():
            atomic_json(ACTIVE_RUN_DIR / "status.json", {"status": "interrupted", "run_id": ACTIVE_RUN_DIR.name,
                "resume_command": f"python scripts/run_experiment.py --run-id {ACTIVE_RUN_DIR.name} --resume"})
        raise SystemExit(130)
