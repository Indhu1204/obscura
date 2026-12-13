import numpy as np
import pandas as pd
import pytest

from obscura_quantum.chronological_features import (
    FEATURES,
    HistoricalFeatureBuilder,
    replay_periods,
)
from obscura_quantum.data_loader import chronological_train_validation
from obscura_quantum.preprocessing import AnglePreprocessor
from obscura_quantum.feature_map import build_feature_map
from obscura_quantum.quantum_kernel import build_kernel, diagnose_kernel
from obscura_quantum.aer_statevectors import AerFeatureStateEncoder, AerStatevectorKernel
from obscura_quantum.qsvc_model import build_qsvc
from obscura_quantum.evaluation import evaluate, metrics_match, select_threshold
from obscura_quantum.sampling import (
    assert_identical_ids,
    contiguous_window_indices,
    evenly_spaced_class_sample,
    nested_evenly_spaced_class_sample,
)


def transactions(times, amounts, cards=None, labels=None):
    n = len(times)
    return pd.DataFrame(
        {
            "trans_date_trans_time": pd.to_datetime(times),
            "cc_num": cards or [11] * n,
            "amt": amounts,
            "is_fraud": labels or [0] * n,
            "trans_num": [f"tx-{i}" for i in range(n)],
        }
    )


def test_first_transaction_has_explicit_empty_history_defaults():
    frame = transactions(["2020-01-01 00:00:00"], [10.0])
    values = HistoricalFeatureBuilder().replay(frame)[0]
    assert values[0] == pytest.approx(np.log1p(10.0))
    assert values[1:] == pytest.approx([0.0, 0.0, 0.0])


def test_current_transaction_is_not_included_in_its_history():
    frame = transactions(
        ["2020-01-01 00:00:00", "2020-01-01 00:10:00"], [10.0, 20.0]
    )
    values = HistoricalFeatureBuilder().replay(frame)
    assert values[1, 1] == 0.0  # only one earlier row, RF V2 default
    assert values[1, 2] == 10.0
    assert values[1, 3] == 1.0


def test_same_timestamp_transactions_do_not_see_each_other():
    frame = transactions(
        ["2020-01-01 00:00:00", "2020-01-01 00:00:00"], [10.0, 20.0]
    )
    values = HistoricalFeatureBuilder().replay(frame)
    assert values[0, 1:] == pytest.approx([0.0, 0.0, 0.0])
    assert values[1, 1:] == pytest.approx([0.0, 0.0, 0.0])


def test_future_transaction_cannot_change_earlier_features():
    prefix = transactions(["2020-01-01 00:00:00"], [10.0])
    extended = transactions(
        ["2020-01-01 00:00:00", "2020-01-01 00:10:00"], [10.0, 9000.0]
    )
    a = HistoricalFeatureBuilder().replay(prefix)
    b = HistoricalFeatureBuilder().replay(extended)
    np.testing.assert_array_equal(a[0], b[0])


def test_labels_are_not_used_in_feature_calculation():
    a = transactions(["2020-01-01", "2020-01-02"], [10.0, 20.0], labels=[0, 0])
    b = a.copy()
    b["is_fraud"] = [1, 1]
    np.testing.assert_array_equal(
        HistoricalFeatureBuilder().replay(a), HistoricalFeatureBuilder().replay(b)
    )
    assert len(FEATURES) == 4


def test_state_advances_across_chronological_periods():
    first = transactions(["2020-01-01 00:00:00"], [10.0])
    later = transactions(["2020-01-01 00:10:00"], [20.0])
    builder = HistoricalFeatureBuilder()
    earlier_values, later_values = replay_periods(builder, [first, later])
    assert earlier_values[0, 3] == 0.0
    assert later_values[0, 2:] == pytest.approx([10.0, 1.0])


def test_out_of_order_transaction_is_rejected():
    builder = HistoricalFeatureBuilder()
    first = transactions(["2020-01-02"], [10.0]).iloc[0]
    earlier = transactions(["2020-01-01"], [20.0]).iloc[0]
    builder.commit(first)
    with pytest.raises(ValueError, match="Out-of-order"):
        builder.features(earlier)
    with pytest.raises(ValueError, match="Out-of-order"):
        builder.commit(earlier)


def test_train_validation_boundary_uses_a_timestamp_and_keeps_it_disjoint():
    frame = transactions(
        [f"2020-01-{day:02d}" for day in range(1, 11)], list(range(1, 11))
    )
    fit, validation, cutoff = chronological_train_validation(frame, 0.8)
    assert fit.trans_date_trans_time.max() < cutoff
    assert validation.trans_date_trans_time.min() == cutoff
    assert fit.trans_date_trans_time.max() < validation.trans_date_trans_time.min()


def test_angle_preprocessor_fits_training_and_maps_to_zero_pi():
    training = np.array([[1.0, 0.0], [2.0, 1.0], [3.0, 2.0], [4.0, 3.0]])
    prep = AnglePreprocessor(0.0, 1.0).fit(training)
    mapped = prep.transform(np.array([[1.0, 0.0], [4.0, 3.0], [100.0, 100.0]]))
    assert mapped.min() >= 0.0
    assert mapped.max() <= np.pi
    assert mapped[0] == pytest.approx([0.0, 0.0])
    assert mapped[1] == pytest.approx([np.pi, np.pi])
    assert mapped[2] == pytest.approx([np.pi, np.pi])


def test_four_qubit_zz_map_and_aer_fidelity_kernel_smoke():
    feature_map = build_feature_map(4, reps=1)
    assert feature_map.num_qubits == 4
    matrix = build_kernel(feature_map, shots=1024, seed=17).evaluate(
        np.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]])
    )
    report = diagnose_kernel(matrix)
    assert report["finite"]
    assert report["symmetric_within_tolerance"]
    assert report["diagonal_max_abs_error_from_one"] == 0.0


def test_aer_cached_fidelity_kernel_can_train_qsvc():
    x = np.array(
        [[0.1, 0.2, 0.3, 0.4], [0.2, 0.1, 0.4, 0.3],
         [2.8, 2.9, 3.0, 3.1], [3.0, 2.7, 3.1, 2.8]]
    )
    y = np.array([0, 0, 1, 1])
    feature_map = build_feature_map()
    states = AerFeatureStateEncoder(feature_map).encode(x)
    kernel = AerStatevectorKernel(feature_map)
    kernel.register(x, states)
    model = build_qsvc(kernel)
    model.fit(x, y)
    assert len(model.predict(x)) == len(y)
    assert np.isfinite(model.decision_function(x)).all()


def test_threshold_is_reproducibly_selected_from_validation_arrays():
    y_validation = np.array([0, 0, 0, 1, 1])
    validation_scores = np.array([-1.0, -0.5, 0.2, 0.6, 1.0])
    chosen = select_threshold(y_validation, validation_scores, minimum_precision=0.8)
    assert chosen["rule"] == "highest recall with validation precision >= 0.8"
    assert chosen["threshold"] == pytest.approx(0.6)
    # Test labels are not an argument to this selector; changing them cannot
    # influence the already chosen operating point.
    y_test_a = np.array([0, 1, 0])
    y_test_b = 1 - y_test_a
    assert not np.array_equal(y_test_a, y_test_b)
    assert select_threshold(y_validation, validation_scores, 0.8) == chosen


def test_model_comparison_requires_identical_ordered_transaction_ids():
    ids = np.array(["a", "b", "c"])
    assert_identical_ids(ids, ids.copy())
    with pytest.raises(ValueError, match="transaction IDs differ"):
        assert_identical_ids(ids, np.array(["a", "c", "b"]))


def test_test_window_is_contiguous_and_source_is_chronological():
    times = np.array(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"])
    assert contiguous_window_indices(times, 2, side="first").tolist() == [0, 1]
    assert contiguous_window_indices(times, 2, side="last").tolist() == [2, 3]
    with pytest.raises(ValueError, match="chronological"):
        contiguous_window_indices(times[[1, 0, 2, 3]], 2, side="first")


def test_class_stratified_training_sample_is_deterministic_and_temporal():
    labels = np.array([0] * 1000 + [1] * 100)
    first = evenly_spaced_class_sample(labels, examples_per_class=20)
    second = evenly_spaced_class_sample(labels, examples_per_class=20)
    np.testing.assert_array_equal(first, second)
    assert first.tolist() == sorted(first.tolist())
    assert labels[first].sum() == 20
    assert len(first) == 40


def test_nested_training_size_samples_retain_smaller_base():
    labels = np.array([0] * 5000 + [1] * 500)
    base = nested_evenly_spaced_class_sample(labels, 100)
    larger = nested_evenly_spaced_class_sample(labels, 300)
    np.testing.assert_array_equal(base, nested_evenly_spaced_class_sample(labels, 100))
    assert set(base).issubset(set(larger))
    assert len(larger) == 600
    assert labels[larger].sum() == 300


def test_saved_metrics_reproduce_from_prediction_scores():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([-0.8, -0.2, 0.1, 0.2, 0.9, 1.1])
    threshold = 0.2
    saved = evaluate(y, scores, threshold)
    assert metrics_match(saved, evaluate(y, scores.copy(), threshold))
    changed = dict(saved)
    changed["false_alerts"] += 1
    assert not metrics_match(saved, changed)
