# Regression and fixed-horizon forecasting (Milestone 5)

`RegressionAdapter` wraps fitted estimators with `predict`, returning native-valued outputs, not probabilities. `TorchRegressionAdapter` supports PyTorch modules returning numerical tensors. `ForecastAdapter` maps fixed output columns to explicit horizons such as `t+1` and `t+3`.

`explain_regression(adapter, background, observations, output=0)` computes **exact interventional Shapley values** with an empirical reference background. It returns one `RegressionAttribution` per observation. For each explanation, `baseline + sum(contributions) == prediction` within floating-point tolerance. The baseline is the mean model prediction over the reference rows. The method is descriptive of the model, not causal, and correlations in the data are not preserved when features are replaced independently.

For computational safety, the default limit is 10 features, 200 background rows and 32 observations (configurable feature limit cannot exceed 12). Cost grows exponentially with feature count. This is not a general SHAP backend for high-dimensional sequences or unstructured inputs.

For models with more columns, `shap_regression(adapter, background, observations, output=0)` samples Shapley values for up to 100 columns and 100 rows. The same inputs always give the same result. Raise `max_evals` for steadier values. Both functions reduce a larger background to a random sample, the same one each time, and record `background_rows` and `background_given`.

`make_lagged_supervised(series, lags, horizons, train_end)` creates lag features from historical values only. With a training cutoff, *all targets* must be strictly before that cutoff. The caller is responsible for chronological validation, feature availability at inference, handling seasonality and concept drift, and preventing leakage from exogenous features.

Existing classification `Attribution` and `ExplanationReport` objects intentionally remain probability-specific. Regression attributions use their own native-unit schema; a future report schema revision can unify them without silently presenting numeric forecasts as probabilities.

Example: `python examples/regression_forecasting.py`. The example uses synthetic demand data, not a real forecasting benchmark.
