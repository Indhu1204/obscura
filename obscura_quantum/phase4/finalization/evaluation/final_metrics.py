"""Read and validate one completed frozen final-evaluation artifact."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score

def verify_saved_test_metrics(result_path, prediction_path):
    result=json.loads(Path(result_path).read_text(encoding='utf-8'))
    with np.load(prediction_path,allow_pickle=False) as p:
        y=p['y_test']; out={}
        for name,metrics in result['models'].items():
            key=name.replace(' ','_');score=p[key]
            ap=float(average_precision_score(y,score))
            if abs(ap-metrics['average_precision'])>1e-12:raise ValueError(f'Saved AP mismatch for {name}')
            out[name]=ap
    return out
