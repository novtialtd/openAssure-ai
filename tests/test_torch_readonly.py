"""Regression tests for read-only input buffers in both PyTorch adapters."""
import warnings
import numpy as np
import pandas as pd
import pytest
from openassureai import TorchAdapter, TorchRegressionAdapter

torch = pytest.importorskip("torch")

@pytest.mark.parametrize("readonly", [False, True])
def test_classification_adapter_readonly_input(readonly):
    values = np.array([[1., 2.], [3., 4.]], dtype=np.float32)
    if readonly:
        values.flags.writeable = False
    original = values.copy()
    model = torch.nn.Linear(2, 2)
    adapter = TorchAdapter(model, classes=["negative", "positive"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        probabilities = adapter.predict_proba(values)
    assert probabilities.shape == (2, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_array_equal(values, original)
    assert values.flags.writeable is not readonly

@pytest.mark.parametrize("readonly", [False, True])
def test_regression_adapter_readonly_input(readonly):
    values = np.array([[1., 2.], [3., 4.]], dtype=np.float32)
    if readonly:
        values.flags.writeable = False
    original = values.copy()
    model = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2., -1.]]))
    adapter = TorchRegressionAdapter(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        predictions = adapter.predict_values(pd.DataFrame(values, columns=["a", "b"]))
    np.testing.assert_allclose(predictions.ravel(), [0., 2.], atol=1e-6)
    np.testing.assert_array_equal(values, original)
    assert values.flags.writeable is not readonly
