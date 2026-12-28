"""Run with: python examples/regression_forecasting.py"""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression
from openassureai import RegressionAdapter, ForecastAdapter, explain_regression, make_lagged_supervised


def main():
    series = 100 + 0.4 * np.arange(100) + 5 * np.sin(np.arange(100) / 5)
    x, y, _ = make_lagged_supervised(series, lags=4, horizons=(1, 3), train_end=80)
    model = LinearRegression().fit(x, y)
    adapter = ForecastAdapter(model, (1, 3))
    sample = x.iloc[[-1]]
    output = {'scenario': 'synthetic demand forecasting', 'horizons': {}}
    for h in (1, 3):
        a = adapter.explain_horizon(x.iloc[:16], sample, h)[0]
        output['horizons'][f't+{h}'] = a.to_dict()
    path = Path('demo_reports/forecast_regression.json')
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(output, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(output, indent=2, allow_nan=False))
    print('Saved:', path)


if __name__ == '__main__':
    main()
