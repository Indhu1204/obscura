"""Exact symmetric-kernel diagnostics; this module never repairs matrices."""
import numpy as np

def diagnose(matrix,tolerance=1e-8):
    k=np.asarray(matrix,dtype=np.float64)
    if k.ndim!=2 or k.shape[0]!=k.shape[1]: raise ValueError("Training kernel must be square")
    if not np.isfinite(k).all(): raise ValueError("Kernel has non-finite elements")
    sym=float(np.max(np.abs(k-k.T))) if k.size else 0.0
    diag=float(np.max(np.abs(np.diag(k)-1.0))) if k.size else 0.0
    eig=np.linalg.eigvalsh((k+k.T)*0.5)
    minimum=float(eig.min()) if len(eig) else None
    return {"shape":list(k.shape),"finite":True,"symmetric":sym<=tolerance,"symmetry_max_abs":sym,
        "diagonal_max_abs_from_one":diag,"min_eigenvalue":minimum,"negative_eigenvalues_below_tolerance":int(np.sum(eig < -tolerance)),
        "positive_semidefinite_within_tolerance":minimum is None or minimum>=-tolerance,"tolerance":tolerance,
        "matrix_bytes":int(k.nbytes),"repair_applied":False}
