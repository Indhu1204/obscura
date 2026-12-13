import io
import json
import unittest
from uuid import uuid4

import numpy as np

from backend.app import create_app
from backend.quantum_kernel import _select_threshold, fit_quantum_kernel, statevector


class QuantumKernelTests(unittest.TestCase):
    def test_exact_feature_map_states_are_normalized(self):
        for name in ("zz", "ang", "angcz"):
            state = statevector([0.27, 1.42, 2.31], name)
            self.assertAlmostEqual(float(np.linalg.norm(state)), 1.0, places=12)
            self.assertAlmostEqual(float(abs(np.vdot(state, state)) ** 2), 1.0, places=12)

    def test_precomputed_fidelity_svc_fit_returns_real_holdout_metrics(self):
        train_labels = [i % 2 for i in range(20)]
        train_angles = [[0.15 + i * 0.003, 0.3] if label == 0 else [2.55 + i * 0.003, 2.8]
                        for i, label in enumerate(train_labels)]
        result = fit_quantum_kernel({
            "train_angles": train_angles, "train_labels": train_labels,
            "test_angles": [[0.18, 0.35], [2.62, 2.7], [0.21, 0.28], [2.75, 2.9]],
            "test_labels": [0, 1, 0, 1], "feature_map": "zz", "class_weight": "balanced",
        })
        self.assertEqual(result["kernel_matrix_shape"], [4, 20])
        self.assertEqual(result["support_vectors"] > 0, True)
        self.assertTrue(all(np.isfinite(v) for key, v in result["metrics"].items()
                            if key != "confusion" and v is not None))
        self.assertIn("no QPU", result["provenance"])
        self.assertEqual(len(result["predictions"]), 4)
        self.assertEqual(result["positive_label"], 1)
        self.assertEqual(result["metrics"]["confusion"], {
            "tp": sum(p["actual"] == 1 and p["predicted"] == 1 for p in result["predictions"]),
            "tn": sum(p["actual"] == 0 and p["predicted"] == 0 for p in result["predictions"]),
            "fp": sum(p["actual"] == 0 and p["predicted"] == 1 for p in result["predictions"]),
            "fn": sum(p["actual"] == 1 and p["predicted"] == 0 for p in result["predictions"]),
        })
        self.assertEqual(result["validation_rows"], 4)
        self.assertIn("validation", result["threshold_source"])

    def test_threshold_search_uses_fraud_label_one_not_margin_sign(self):
        # Both fraud examples rank above the legitimate examples, but all margins
        # are negative. A fixed zero threshold therefore yields zero recall/F1.
        scores = np.array([-4.0, -3.0, -2.0, -1.0])
        labels = np.array([0, 1, 0, 1], dtype=np.int8)
        threshold, validation = _select_threshold(scores, labels)
        self.assertLess(threshold, 0)
        self.assertIsNotNone(validation)
        self.assertGreater(validation["f1"], 0)

    def test_holdout_labels_cannot_change_validation_threshold(self):
        train_labels = [0, 1] * 10
        train_angles = [[0.2, 0.3] if label == 0 else [2.6, 2.8] for label in train_labels]
        base = {
            "train_angles": train_angles, "train_labels": train_labels,
            "test_angles": [[0.25, 0.35], [2.7, 2.75]], "test_labels": [0, 1],
            "feature_map": "zz", "class_weight": "balanced",
        }
        first = fit_quantum_kernel(base)
        changed = dict(base, test_labels=[1, 0])
        second = fit_quantum_kernel(changed)
        self.assertEqual(first["decision_threshold"], second["decision_threshold"])
        self.assertEqual([p["predicted"] for p in first["predictions"]],
                         [p["predicted"] for p in second["predictions"]])

    def test_api_requires_post_and_fits_angle_vectors(self):
        app = create_app(allowed_origins=set())
        body = {
            "train_angles": [[0.2], [0.35], [2.7], [2.9]], "train_labels": [0, 0, 1, 1],
            "test_angles": [[0.25], [2.8]], "test_labels": [0, 1],
            "feature_map": "ang", "class_weight": "none",
        }
        status, result = self.request(app, body, {"HTTP_X_OBSCURA_SESSION": uuid4().hex})
        self.assertEqual(status, 200)
        self.assertEqual(result["fit_rows"], 4)
        self.assertEqual(self.request(app, method="GET")[0], 405)

    @staticmethod
    def request(app, body=None, headers=None, method="POST"):
        raw = b"" if body is None else json.dumps(body).encode()
        env = {"REQUEST_METHOD": method, "PATH_INFO": "/api/quantum-kernel/fit", "QUERY_STRING": "",
               "CONTENT_TYPE": "application/json", "CONTENT_LENGTH": str(len(raw)),
               "wsgi.input": io.BytesIO(raw), **(headers or {})}
        out = {}
        def start(status, _headers): out["status"] = status
        payload = b"".join(app(env, start))
        return int(out["status"].split()[0]), json.loads(payload) if payload else None


if __name__ == "__main__":
    unittest.main()
