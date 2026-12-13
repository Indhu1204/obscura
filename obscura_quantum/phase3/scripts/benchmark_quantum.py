"""Cheap circuit benchmark before any Phase 3 full-holdout quantum run."""
import json, sys, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"src"))
from obscura_quantum.feature_map import build_feature_map
from obscura_quantum.aer_statevectors import AerFeatureStateEncoder
import yaml
cfg=yaml.safe_load((HERE/"config"/"experiment.yaml").read_text(encoding="utf-8"))
exp=cfg["experiment"]
rng=np.random.default_rng(exp["seed"])
x=rng.uniform(0,np.pi,(exp["benchmark_rows"],4))
enc=AerFeatureStateEncoder(build_feature_map(4,exp["feature_map_reps"]),batch_size=exp["aer_batch_size"],seed=exp["seed"])
t=time.perf_counter(); states=enc.encode(x); elapsed=time.perf_counter()-t
assert states.shape==(len(x),16) and np.isfinite(states).all()
ref=957.803587/100000
n=200+10000+100000
models=3
per_row=max(elapsed/len(x),ref)
out={"benchmark_rows":len(x),"elapsed_seconds":elapsed,"state_shape":list(states.shape),"state_bytes":int(states.nbytes),"phase2_5_seconds_per_row_reference":ref,"conservative_seconds_per_row":per_row,"rows_per_representation":n,"estimated_seconds_per_representation":per_row*n,"estimated_seconds_all_3_quantum_representations":per_row*n*models,"configured_representation_budget":exp["max_quantum_encoding_seconds_per_representation"],"configured_total_budget":exp["max_total_quantum_encoding_seconds"],"phase2_5_preserved":True}
path=HERE/"artifacts"/"preflight_benchmark.json"
path.write_text(json.dumps(out,indent=2),encoding="utf-8")
print(json.dumps(out,indent=2))
