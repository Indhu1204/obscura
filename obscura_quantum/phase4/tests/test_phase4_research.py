import json
import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler
from evaluation.leakage_checks import assert_chronological,assert_disjoint_ids,require_frozen_selection
from evaluation.metrics import evaluate,metrics_match,select_threshold,thresholds_for_precision
from evaluation.kernel_diagnostics import diagnose
from evaluation.quantum_cache import QuantumCache,fingerprint
from models.encoders import FraudEncoder
from models.quantum_feature_maps import build_feature_map
from models.representations import pool_to_four
from tracking.experiment_registry import blank_record,validate_record
from obscura_quantum.aer_statevectors import AerFeatureStateEncoder,fidelity_matrix
from obscura_quantum.sampling import nested_evenly_spaced_class_sample


def test_chronology_and_partition_id_separation():
    assert_chronological(['2020-01-01','2020-01-02'],'train')
    with pytest.raises(ValueError,match='not chronological'):assert_chronological(['2020-01-02','2020-01-01'],'val')
    assert_disjoint_ids(['a','b'],['c'])
    with pytest.raises(ValueError,match='overlap'):assert_disjoint_ids(['a'],['a'])


def test_original_200_subset_and_nested_sizes():
    y=np.array([0]*2000+[1]*500)
    a=nested_evenly_spaced_class_sample(y,100)
    b=nested_evenly_spaced_class_sample(y,250)
    assert len(a)==200 and len(b)==500
    assert set(a).issubset(set(b))


def test_test_data_access_is_locked_until_freeze(tmp_path):
    marker=tmp_path/'freeze.json'
    with pytest.raises(RuntimeError,match='locked'):require_frozen_selection(marker)
    marker.write_text(json.dumps({'status':'frozen','selection_split':'validation','candidates':['x']}))
    assert require_frozen_selection(marker)['candidates']==['x']
    marker.write_text(json.dumps({'status':'frozen','selection_split':'test','candidates':['x']}))
    with pytest.raises(RuntimeError,match='validation-only'):require_frozen_selection(marker)


def test_validation_threshold_and_test_metric_reproduction():
    yv=np.array([0,0,0,1,1]);sv=np.array([-1.,-.4,.1,.6,1.])
    choice=select_threshold(yv,sv,.8)
    assert choice['threshold']==pytest.approx(.6)
    assert thresholds_for_precision(yv,sv,[.8])['0.8']['estimable_on_validation']
    yt=np.array([0,1,0]);st=np.array([10.,.7,-1.])
    m=evaluate(yt,st,choice['threshold'])
    assert metrics_match(m,evaluate(yt,st.copy(),choice['threshold']))
    m2=dict(m);m2['false_alerts']+=1;assert not metrics_match(m,m2)


def test_encoder_shapes_and_fixed_seed_reproducibility():
    rng=np.random.default_rng(4);x=rng.uniform(0,1,(60,4));y=np.array([0,1]*30)
    for hybrid in (False,True):
        a=FraudEncoder(hidden_dim=10,latent_dim=8,hybrid=hybrid,seed=7)
        b=FraudEncoder(hidden_dim=10,latent_dim=8,hybrid=hybrid,seed=7)
        sa=a.fit(x[:48],y[:48],x[48:],y[48:],epochs=4,batch_size=12,patience=4,seed=8)
        b.fit(x[:48],y[:48],x[48:],y[48:],epochs=4,batch_size=12,patience=4,seed=8)
        assert a.encode(x).shape==(60,8)
        np.testing.assert_array_equal(a.encode(x),b.encode(x))
        assert np.isfinite(sa['best_holdout_loss'])


def test_8d_pooling_uses_all_dimensions_without_truncation():
    z=np.arange(16,dtype=float).reshape(2,8)
    p=pool_to_four(z)
    assert p.shape==(2,4)
    np.testing.assert_allclose(p[0],[.5,2.5,4.5,6.5])
    with pytest.raises(ValueError,match='N x 4 or N x 8'):pool_to_four(np.ones((2,6)))


def test_pca8_fails_for_four_actual_inputs():
    from models.classical_baselines import fit_pca_features
    x=np.random.default_rng(1).normal(size=(20,4))
    with pytest.raises(ValueError,match='available source features'):fit_pca_features(x,x,8)


def test_all_maps_bind_four_parameters_and_are_four_qubit_circuits():
    for kind in ('zz_full_r1','zz_linear_r1','zz_full_r2','ry_rz_ring','reupload_2'):
        qc=build_feature_map(kind)
        assert qc.num_qubits==4
        assert len(qc.parameters)==4
        assert all(any(str(p)==f'x[{i}]' for p in qc.parameters) for i in range(4))


def test_actual_aer_statevectors_kernel_symmetry_and_diagnostics():
    qc=build_feature_map('reupload_2')
    x=np.array([[.1,.2,.3,.4],[.4,.3,.2,.1],[1.2,1.4,1.6,1.8]])
    states=AerFeatureStateEncoder(qc,batch_size=4,seed=9).encode(x)
    k=fidelity_matrix(states)
    d=diagnose(k)
    assert states.shape==(3,16) and d['finite'] and d['symmetric']
    assert d['positive_semidefinite_within_tolerance'] and d['repair_applied'] is False
    assert np.max(np.abs(np.diag(k)-1))<1e-12


def test_quantum_cache_fingerprint_changes_for_circuit_id_or_configuration():
    qc=build_feature_map('zz_full_r1');x=np.array([[.1,.2,.3,.4]])
    base=fingerprint({'map':'a'},np.array(['id1']),x)
    assert base!=fingerprint({'map':'b'},np.array(['id1']),x)
    assert base!=fingerprint({'map':'a'},np.array(['id2']),x)
    assert base!=fingerprint({'map':'a'},np.array(['id1']),x+0.01)


def test_quantum_cache_write_and_reuse_are_fingerprint_safe(tmp_path):
    cache=QuantumCache(tmp_path);qc=build_feature_map('zz_full_r1')
    x=np.array([[.1,.2,.3,.4],[.4,.3,.2,.1]]);ids=np.array(['t1','t2'])
    s1,t1,hit1,k1=cache.encode(x,ids,qc,{'map':'zz_full_r1'},batch_size=4,label='test')
    s2,t2,hit2,k2=cache.encode(x,ids,qc,{'map':'zz_full_r1'},batch_size=4,label='test')
    assert not hit1 and hit2 and k1==k2
    np.testing.assert_array_equal(s1,s2)
    changed=cache.encode(x,ids,qc,{'map':'different'},batch_size=4,label='test')
    assert changed[3]!=k1


def test_registry_schema_status_and_null_metrics():
    r=blank_record('test-id',stage='A',status='incomplete')
    assert r['metrics']=={'validation':None,'test':None}
    assert validate_record(r)['status']=='incomplete'
    r['status']='mystery'
    with pytest.raises(ValueError,match='Invalid experiment status'):validate_record(r)
