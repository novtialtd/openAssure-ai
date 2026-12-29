import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from openassureai import (RegressionAdapter, ForecastAdapter, explain_regression,
                         make_lagged_supervised, predict_value, RegressionAttribution)


def test_linear_exact_shapley_and_native_units():
    x = pd.DataFrame({'x': [0., 1., 2., 3.], 'z': [1., 0., 1., 0.]})
    y = 20 + 3 * x.x - 5 * x.z
    adapter = RegressionAdapter(LinearRegression().fit(x, y))
    a = explain_regression(adapter, x, x.iloc[[2]])[0]
    assert a.prediction == pytest.approx(y.iloc[2])
    assert a.baseline == pytest.approx(y.mean())
    assert a.residual == pytest.approx(0, abs=1e-9)
    assert a.values['x'] == pytest.approx(3 * (2 - x.x.mean()))
    assert a.values['z'] == pytest.approx(-5 * (1 - x.z.mean()))
    assert a.to_dict()['output_scale'] == 'native'


def test_multitarget_forecast_horizons():
    x = pd.DataFrame({'lag_0': [1., 2., 3., 4.], 'lag_1': [0., 1., 2., 3.]})
    y = np.column_stack([x.lag_0 + 2, 2 * x.lag_1 + 7])
    adapter = ForecastAdapter(LinearRegression().fit(x, y), (1, 3))
    a = adapter.explain_horizon(x, x.iloc[[2]], 3)[0]
    assert a.prediction == pytest.approx(y[2, 1])
    assert a.residual == pytest.approx(0, abs=1e-9)
    with pytest.raises(ValueError):
        adapter.explain_horizon(x, x.iloc[[2]], 2)


def test_lags_no_future_leakage_and_train_boundary():
    x, y, origins = make_lagged_supervised(np.arange(20), lags=3, horizons=(1, 4), train_end=12)
    assert origins[-1] + 4 < 12
    assert x.iloc[0].to_list() == [2., 1., 0.]
    assert y.iloc[0].to_list() == [3., 6.]
    assert all(origins + 4 < 12)
    with pytest.raises(ValueError):
        make_lagged_supervised(np.arange(4), lags=3, horizons=(4,))


def test_validation_and_budget():
    x = pd.DataFrame({'x': [1., 2., 3.]})
    adapter = RegressionAdapter(LinearRegression().fit(x, [1., 2., 3.]))
    with pytest.raises(ValueError):
        explain_regression(adapter, x, pd.DataFrame({'other': [2.]}))
    with pytest.raises(ValueError):
        explain_regression(adapter, x, x.iloc[[0]], max_background=201)
    with pytest.raises(ValueError):
        ForecastAdapter(adapter.model, (0, 1))
    with pytest.raises(ValueError):
        predict_value(adapter, x, output=1)
    with pytest.raises(ValueError):
        explain_regression(adapter, x, pd.DataFrame({'x': [float('nan')]}))


def test_pytorch_regression_optional():
    torch = pytest.importorskip('torch')
    from openassureai import TorchRegressionAdapter
    model = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2., -1.]]))
    x = pd.DataFrame({'a': [2., 3.], 'b': [1., 1.]})
    assert predict_value(TorchRegressionAdapter(model), x).tolist() == pytest.approx([3., 5.])
