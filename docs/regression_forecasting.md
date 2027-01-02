# Regression and forecasts

These functions explain a model that predicts a number. The reasons are in the same unit as the prediction, and add up to it from the average.

## Regression

Wrap the model with `RegressionAdapter`, or `TorchRegressionAdapter` for PyTorch.

| Function | For | Values |
|---|---|---|
| `explain_regression` | Up to 10 columns, or 12 if you raise `max_features` | Exact |
| `shap_regression` | Up to 100 columns. Needs the `shap` extra | Estimated. Raise `max_evals` for steadier ones |

Both compare with up to 200 past cases. [Supported Models](supported_models.md#regression) has an example.

## Forecasts

`make_lagged_supervised` turns a series into a table of past values. `ForecastAdapter` then explains one step ahead at a time. This one predicts 1 and 3 steps ahead:

```{run}
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from openassureai import ForecastAdapter, make_lagged_supervised

days = np.arange(100)
demand = 100 + 0.4 * days + 5 * np.sin(days / 5)
table, future, _ = make_lagged_supervised(demand, lags=4, horizons=(1, 3), train_end=80)
forecast = ForecastAdapter(LinearRegression().fit(table, future), horizons=(1, 3))

reasons = forecast.explain_horizon(table.iloc[:16], table.iloc[[-1]], 3)[0]
pd.DataFrame(reasons.values.items(), columns=["past value", "moved the forecast by"]).round(2)
```

With `train_end`, nothing after that point is used for training. Test a forecast on later data than it was trained on, and check that every column will be known when you make the forecast.

The past values in a series move together, and this method changes them one by one. Read the reasons as a description of the model, not as causes.
