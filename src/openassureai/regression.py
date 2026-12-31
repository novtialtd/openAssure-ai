"""Regression and multi-horizon forecasting explanations in native output units.

Model output contracts are deliberately separate from classification probabilities.
Explanations are observational model decompositions, not causal claims.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import math
import numpy as np
import pandas as pd
from .core import frame
from .tables import MAX_BACKGROUND, align, category_columns, check_numbers, pick_background, set_column


def _numeric(data: Any, names=None) -> pd.DataFrame:
    x = frame(data, names)
    if x.empty or x.shape[1] == 0 or not x.columns.is_unique:
        raise ValueError('Nonempty data and unique feature names required')
    if not all(isinstance(c, str) for c in x.columns):
        raise ValueError('Feature names must be strings')
    try:
        values = x.to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError('Numerical features required') from exc
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite feature values')
    return pd.DataFrame(values, columns=x.columns, index=x.index)


def _table(data: Any) -> pd.DataFrame:
    """Like ``_numeric``, but keeps word columns and missing values for models that accept them."""
    x = frame(data)
    if x.empty or not all(isinstance(c, str) for c in x.columns):
        return _numeric(x)
    words = category_columns(x)
    check_numbers(x, words)
    numbers = [c for c in x.columns if c not in words]
    return x.astype(dict.fromkeys(numbers, float))


class RegressionAdapter:
    """Wraps a fitted model whose ``predict`` returns numbers, such as a scikit-learn regressor."""
    def __init__(self, model, output_names=None):
        if not callable(getattr(model, 'predict', None)):
            raise TypeError('Model must implement predict')
        self.model = model
        self.output_names = tuple(output_names) if output_names is not None else None
        if self.output_names is not None and (not self.output_names or len(set(self.output_names)) != len(self.output_names)):
            raise ValueError('Output names must be unique and nonempty')

    def predict_values(self, x):
        """The predicted numbers, one row per case."""
        data = _table(x)
        out = np.asarray(self.model.predict(data), dtype=float)
        if out.ndim == 1:
            out = out[:, None]
        if out.ndim != 2 or out.shape[0] != len(data) or not np.isfinite(out).all() or out.shape[1] < 1:
            raise ValueError('Invalid regression output shape or values')
        if self.output_names is not None and len(self.output_names) != out.shape[1]:
            raise ValueError('Output name count mismatch')
        return out


class TorchRegressionAdapter:
    """Wraps a PyTorch model that predicts numbers."""
    def __init__(self, model, output_names=None, device='cpu'):
        self.model = model
        self.output_names = tuple(output_names) if output_names is not None else None
        if self.output_names is not None and (not self.output_names or any(not isinstance(k,str) or not k.strip() for k in self.output_names) or len(set(self.output_names))!=len(self.output_names)):
            raise ValueError("Output names must be unique nonempty strings")
        self.device = device

    def predict_values(self, x):
        """The predicted numbers, one row per case."""
        import torch
        data = _numeric(x)
        modes = [(module,module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            with torch.no_grad():
                tensor = torch.as_tensor(np.array(data.to_numpy(dtype=np.float32), dtype=np.float32, copy=True, order="C"), device=self.device)
                result = self.model(tensor)
                if not isinstance(result, torch.Tensor):
                    raise TypeError('PyTorch model must return a tensor')
                output = result.detach().cpu().numpy().astype(float)
        finally:
            for module,mode in modes:
                module.training = mode
        if output.ndim == 1:
            output = output[:, None]
        if output.ndim != 2 or output.shape[0] != len(data) or output.shape[1]==0 or not np.isfinite(output).all():
            raise ValueError('Invalid regression output')
        if self.output_names is not None and len(self.output_names) != output.shape[1]:
            raise ValueError('Output name count mismatch')
        return output


def _output_index(adapter, output):
    names = getattr(adapter, 'output_names', None)
    if isinstance(output, str):
        if names is None or output not in names:
            raise ValueError('Unknown named output')
        return names.index(output)
    if isinstance(output, bool) or not isinstance(output, (int, np.integer)) or output < 0:
        raise ValueError('Output must be a nonnegative index or configured name')
    return int(output)


def predict_value(adapter, x, output=0):
    """The predicted number for each row, for one output of the model."""
    values = np.asarray(adapter.predict_values(x), dtype=float)
    index = _output_index(adapter, output)
    if values.ndim != 2 or index >= values.shape[1] or values.shape[0] != len(x) or not np.isfinite(values).all():
        raise ValueError('Invalid output selection or prediction matrix')
    return values[:, index]


@dataclass(frozen=True)
class RegressionAttribution:
    """What each column did to one predicted number, in the model's own units."""

    method: str
    output: str | int
    values: dict[str, float]
    prediction: float
    baseline: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def residual(self):
        """How far the contributions are from adding up to the prediction."""
        return self.prediction - self.baseline - math.fsum(self.values.values())

    def summary(self):
        """The contributions as a list, the strongest first."""
        from .core import Attribution
        return Attribution(self.method, self.output, self.values, self.prediction, self.baseline).summary()

    def to_dict(self):
        """The attribution as a dictionary."""
        return {'method': self.method, 'output': self.output, 'prediction': self.prediction,
                'baseline': self.baseline, 'values': self.values, 'additivity_residual': self.residual,
                'output_scale': 'native', 'metadata': self.metadata, 'summary': self.summary()}


def shap_regression(adapter, background, observations, output=0, *, max_background=MAX_BACKGROUND, max_evals=None):
    """Explain predicted numbers with SHAP, for up to 100 columns and 100 rows.

    Use this when a model has too many columns for ``explain_regression``. The same
    inputs always give the same result. Raise ``max_evals`` for steadier values.
    A larger background is reduced to a random sample of ``max_background`` rows.
    """
    from .core import SHAP_SEED, _shap_rows
    bg, obs = _table(background), _table(observations)
    if list(bg.columns) != list(obs.columns):
        raise ValueError('Background and observation schema mismatch')
    if bg.shape[1] > 100 or len(obs) > 100 or not 1 <= max_background <= MAX_BACKGROUND:
        raise ValueError('SHAP input exceeds the budget (100 rows, 100 features)')
    given = len(bg)
    bg = pick_background(bg, max_background)
    rows, evaluations = _shap_rows(lambda x: predict_value(adapter, x, output), bg, obs, max_evals)
    predictions = predict_value(adapter, align(bg, obs)[0], output)
    return [RegressionAttribution('shap', output, dict(zip(bg.columns, map(float, values))), float(p), baseline,
                                  {'background_rows': len(bg), 'background_given': given, 'feature_count': bg.shape[1],
                                   'evaluations': evaluations, 'seed': SHAP_SEED})
            for (values, baseline), p in zip(rows, predictions)]


def explain_regression(adapter, background, observations, output=0, *, max_features=10, max_background=MAX_BACKGROUND):
    """Explain predicted numbers exactly, for up to 10 columns, or 12 with ``max_features``.

    Cost: O(background_rows * observations * 2**features * features).
    Uses every background row up to max_background (at most 200). A larger background
    is reduced to a random sample of it, the same one each time.
    """
    bg, obs = _table(background), _table(observations)
    if list(bg.columns) != list(obs.columns):
        raise ValueError('Background and observation schema mismatch')
    obs, = align(bg, obs)
    n = bg.shape[1]
    if not 1 <= n <= min(max_features, 12) or max_background < 1 or max_background > MAX_BACKGROUND or len(obs) > 32:
        raise ValueError('Exact Shapley budget exceeded')
    given = len(bg)
    bg = pick_background(bg, max_background)
    baseline = float(np.mean(predict_value(adapter, bg, output)))
    features = list(bg.columns)
    factorial = [math.factorial(i) for i in range(n + 1)]
    results = []
    for i in range(len(obs)):
        row = obs.iloc[[i]].reset_index(drop=True)
        coalitions = {}
        for mask in range(1 << n):
            replaced = bg.copy()
            for j, name in enumerate(features):
                if mask & (1 << j):
                    set_column(replaced, name, row[name].iloc[0])
            coalitions[mask] = float(np.mean(predict_value(adapter, replaced, output)))
        contrib = {}
        for j, name in enumerate(features):
            terms = []
            for mask in range(1 << n):
                if mask & (1 << j):
                    continue
                k = mask.bit_count()
                weight = factorial[k] * factorial[n - k - 1] / factorial[n]
                terms.append(weight * (coalitions[mask | (1 << j)] - coalitions[mask]))
            contrib[name] = math.fsum(terms)
        prediction = float(predict_value(adapter, row, output)[0])
        explanation = RegressionAttribution('exact_interventional_shapley', output, contrib, prediction,
                                             coalitions[0], {'background_rows': len(bg), 'background_given': given, 'feature_count': n})
        if not math.isclose(explanation.residual, 0.0, abs_tol=1e-7, rel_tol=1e-8):
            raise ValueError('Shapley additivity validation failed')
        results.append(explanation)
    return results


class ForecastAdapter(RegressionAdapter):
    """Wraps a model that predicts one or more steps ahead from past values.

    The caller owns temporal feature generation and split integrity. This adapter
    validates horizon naming, not the provenance of historical observations.
    """
    def __init__(self, model, horizons):
        horizons = tuple(horizons)
        if not horizons or any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in horizons) or len(set(horizons)) != len(horizons):
            raise ValueError('Horizons must be distinct positive integers')
        self.horizons = horizons
        super().__init__(model, tuple(f't+{h}' for h in horizons))

    def explain_horizon(self, background, observations, horizon, **kwargs):
        """Explain the forecast ``horizon`` steps ahead. Other options go to :func:`explain_regression`."""
        if horizon not in self.horizons:
            raise ValueError('Horizon not configured')
        return explain_regression(self, background, observations, f't+{horizon}', **kwargs)


def make_lagged_supervised(series, *, lags: int, horizons=(1,), train_end=None):
    """Turn a series into a table of past values and the later values to predict.

    At origin t, features use y[t], y[t-1]... and targets use y[t+h].
    If train_end is set, every target index must be < train_end.
    """
    y = np.asarray(series, dtype=float)
    horizons = tuple(horizons)
    if y.ndim != 1 or not np.isfinite(y).all() or isinstance(lags, bool) or not isinstance(lags, int) or lags < 1:
        raise ValueError('Series must be finite 1D and lags positive')
    if not horizons or any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in horizons) or len(set(horizons)) != len(horizons):
        raise ValueError('Horizons must be distinct positive integers')
    if train_end is not None and (isinstance(train_end, bool) or not isinstance(train_end, int) or not 1 <= train_end <= len(y)):
        raise ValueError('Invalid train_end')
    end = len(y) if train_end is None else train_end
    rows, targets, origins = [], [], []
    for t in range(lags - 1, end - max(horizons)):
        rows.append([y[t - lag] for lag in range(lags)])
        targets.append([y[t + h] for h in horizons])
        origins.append(t)
    if not rows:
        raise ValueError('Insufficient history for lags and horizons')
    return (pd.DataFrame(rows, columns=[f'lag_{lag}' for lag in range(lags)]),
            pd.DataFrame(targets, columns=[f't+{h}' for h in horizons]), np.asarray(origins, dtype=int))
