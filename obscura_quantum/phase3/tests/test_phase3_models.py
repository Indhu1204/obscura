import numpy as np
import pytest

from obscura_phase3.autoencoder import DenseAutoencoder
from obscura_phase3.encoding import LatentScaler, anomaly_angles, four_angles
from obscura_quantum.aer_statevectors import AerFeatureStateEncoder, fidelity_matrix
from obscura_quantum.feature_map import build_feature_map
from obscura_quantum.sampling import assert_identical_ids
from obscura_quantum.evaluation import evaluate, metrics_match, select_threshold


def bounded(rng, n, d=4):
    return rng.uniform(0.0, 1.0, (n, d))


def test_autoencoder_shapes_loss_and_finite_reconstruction():
    rng=np.random.default_rng(3); x=bounded(rng,48)
    model=DenseAutoencoder(hidden_dim=10,latent_dim=4,seed=4)
    summary=model.fit(x,x[:12],max_epochs=3,batch_size=12,patience=3,seed=5)
    z=model.encode(x); reconstructed=model.reconstruct(x)
    assert z.shape==(48,4)
    assert reconstructed.shape==x.shape
    assert np.isfinite(summary.best_validation_loss)
    assert np.isfinite(model.anomaly_score(x)).all()
    assert np.all((reconstructed>=0)&(reconstructed<=1))


def test_autoencoder_fixed_seed_is_deterministic():
    rng=np.random.default_rng(8); x=bounded(rng,32)
    a=DenseAutoencoder(hidden_dim=8,seed=9); b=DenseAutoencoder(hidden_dim=8,seed=9)
    a.fit(x,x[:8],max_epochs=2,batch_size=8,patience=2,seed=10)
    b.fit(x,x[:8],max_epochs=2,batch_size=8,patience=2,seed=10)
    np.testing.assert_array_equal(a.encode(x),b.encode(x))


def test_fraud_aware_autoencoder_uses_binary_labels_only():
    rng=np.random.default_rng(11); x=bounded(rng,60); y=np.array([0]*50+[1]*10)
    model=DenseAutoencoder(hidden_dim=8,latent_dim=4,seed=12,supervised=True,positive_weight=5)
    summary=model.fit(x,x[:20],y_train=y,y_validation=y[:20],max_epochs=3,batch_size=10,patience=3,seed=13)
    assert np.isfinite(summary.best_validation_loss)
    assert model.fraud_score(x).shape==(60,)
    with pytest.raises(ValueError,match="0/1"):
        model.fit(x,x[:20],y_train=np.full(60,2),y_validation=y[:20],max_epochs=1)


def test_bad_autoencoder_input_and_bad_training_config_are_rejected():
    model=DenseAutoencoder()
    with pytest.raises(ValueError,match="scaled into"):
        model.encode(np.full((2,4),2.0))
    with pytest.raises(ValueError,match="positive"):
        DenseAutoencoder(learning_rate=0)


def test_latent_scaler_and_four_qubit_encodings():
    train=np.array([[-1.,-0.5,0.,0.5],[0.5,0.4,0.3,0.2],[1.,0.9,0.8,0.7]])
    scaler=LatentScaler(4).fit(train)
    mapped=scaler.transform(np.vstack([train, [5.,5.,5.,5.]]))
    assert mapped.shape==(4,4)
    assert mapped.min()>=0 and mapped.max()<=np.pi
    np.testing.assert_array_equal(four_angles(mapped),mapped)
    for dim in (8,16):
        high=np.tile(np.arange(dim,dtype=float),(2,1))
        pooled=four_angles(high)
        assert pooled.shape==(2,4)
        assert np.isfinite(pooled).all()
    with pytest.raises(ValueError,match="4-, 8-, or 16"):
        four_angles(np.ones((3,5)))


def test_anomaly_projection_uses_all_five_inputs_and_bounds_angles():
    z=np.array([[0.1,0.4,0.8,1.2],[1.3,1.8,2.1,2.8]])
    a=np.array([0.0,1.0])
    base=anomaly_angles(z,a)
    assert base.shape==(2,4)
    assert np.all((base>=0)&(base<=np.pi))
    assert not np.array_equal(base[0],anomaly_angles(z,np.array([0.5,1.0]))[0])


def test_four_feature_quantum_map_and_kernel_matrices():
    fmap=build_feature_map(4,reps=1)
    assert fmap.num_qubits==4
    encoder=AerFeatureStateEncoder(fmap,batch_size=8,seed=14)
    x=np.array([[0.1,0.2,0.3,0.4],[1.0,1.1,1.2,1.3],[2.0,2.1,2.2,2.3]])
    states=encoder.encode(x)
    train_kernel=fidelity_matrix(states)
    cross=fidelity_matrix(states[:2],states)
    assert train_kernel.shape==(3,3)
    assert cross.shape==(2,3)
    assert np.isfinite(train_kernel).all()
    np.testing.assert_allclose(train_kernel,train_kernel.T,atol=1e-12)
    np.testing.assert_allclose(np.diag(train_kernel),1.,atol=1e-12)


def test_id_chronology_and_validation_only_threshold():
    ids=np.array(['a','b','c'])
    assert_identical_ids(ids,ids.copy())
    with pytest.raises(ValueError):
        assert_identical_ids(ids,ids[::-1])
    yv=np.array([0,0,0,1,1]); sv=np.array([-1.,-.4,.1,.6,1.])
    threshold=select_threshold(yv,sv,.8)['threshold']
    assert threshold==pytest.approx(.6)
    yt=np.array([0,1,0]); st=np.array([100.,-50.,10.])
    assert select_threshold(yv,sv,.8)['threshold']==threshold
    result=evaluate(yt,st,threshold)
    assert metrics_match(result,evaluate(yt,st.copy(),threshold))
    bad=dict(result); bad['false_alerts']+=1
    assert not metrics_match(result,bad)
