"""Actual Phase 4 four-qubit feature maps; all maps bind four input parameters."""
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import zz_feature_map


def build_feature_map(kind='zz_full_r1'):
    if kind=='zz_full_r1':
        qc=zz_feature_map(feature_dimension=4,reps=1,entanglement='full',insert_barriers=True)
        return qc
    if kind=='zz_linear_r1':
        return zz_feature_map(feature_dimension=4,reps=1,entanglement='linear',insert_barriers=True)
    if kind=='zz_full_r2':
        return zz_feature_map(feature_dimension=4,reps=2,entanglement='full',insert_barriers=True)
    x=ParameterVector('x',4); qc=QuantumCircuit(4,name=kind)
    if kind=='ry_rz_ring':
        for q in range(4): qc.ry(x[q],q); qc.rz(2*x[q],q)
        for q in range(4): qc.cz(q,(q+1)%4)
        return qc
    if kind=='reupload_2':
        for block in range(2):
            for q in range(4): qc.ry(x[q],q); qc.rz(2*x[q],q)
            for q in range(4): qc.cx(q,(q+1)%4)
        return qc
    raise ValueError(f'Unknown feature map {kind}')


def circuit_description(kind):
    return {
      'zz_full_r1':{'family':'ZZFeatureMap','qubits':4,'reps':1,'entanglement':'full pairwise ZZ','features':'one angle per qubit; ZZ pair interactions'},
      'zz_linear_r1':{'family':'ZZFeatureMap','qubits':4,'reps':1,'entanglement':'linear chain ZZ','features':'one angle per qubit; adjacent ZZ interactions'},
      'zz_full_r2':{'family':'ZZFeatureMap','qubits':4,'reps':2,'entanglement':'full pairwise ZZ','features':'one angle per qubit in each repetition'},
      'ry_rz_ring':{'family':'rotation encoding','qubits':4,'reps':1,'gates':'RY(x_i), RZ(2*x_i), then CZ ring (0-1-2-3-0)'},
      'reupload_2':{'family':'data re-uploading','qubits':4,'reps':2,'gates':'two RY(x_i), RZ(2*x_i) blocks with CX ring after each block'},
    }[kind]
