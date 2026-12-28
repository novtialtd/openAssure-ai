"""Offline parity test. Put an isolated LIME 0.2.0.1 package on PYTHONPATH."""

import numpy as np
from lime.lime_tabular import LimeTabularExplainer as Reference
from openassureai._lime.lime_tabular import LimeTabularExplainer as Candidate

for width in (2, 4, 9):
    for category in (False, True):
        x = np.random.default_rng(width).normal(size=(100, width))
        if category:
            x[:, 0] = np.arange(100) % 3
        for label in (0, 1):

            def predict(rows):
                p = 1 / (1 + np.exp(-rows.sum(axis=1)))
                return np.column_stack([1 - p, p])

            results = []
            for engine in (Reference, Candidate):
                obj = engine(
                    x, random_state=42, categorical_features=[0] if category else []
                )
                exp = obj.explain_instance(
                    x[0], predict, labels=(label,), num_features=width, num_samples=500
                )
                results.append(
                    [
                        exp.intercept[label],
                        exp.score,
                        *[v for _, v in sorted(exp.local_exp[label])],
                    ]
                )
            np.testing.assert_allclose(*results, rtol=1e-10, atol=1e-10)
            print("PASS", width, category, label)
