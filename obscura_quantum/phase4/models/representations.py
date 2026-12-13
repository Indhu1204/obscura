"""Four-qubit-compatible transformations for classical and quantum matches."""
import numpy as np


def pool_to_four(values):
    """Keep all 4/8 inputs; 8 coordinates become adjacent-pair means."""
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=2 or x.shape[1] not in (4,8) or not np.isfinite(x).all():
        raise ValueError('Representation must be a finite N x 4 or N x 8 matrix')
    if x.shape[1]==4:return x.copy()
    return x.reshape(len(x),4,2).mean(axis=2)
