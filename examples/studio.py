"""Start the free, single-user Studio with synthetic models on this computer."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from openassureai import DomainConstraints, RegressionAdapter, SklearnAdapter
from openassureai.binding import TabularBinding
from openassureai.studio import serve_studio


def models():
    rng = np.random.default_rng(42)
    train = pd.DataFrame(rng.normal(size=(240, 3)), columns=["amount_z", "velocity_z", "device_risk_z"])
    background = train.head(200)
    weights = {"v1": (3, .15, .1), "v2": (.1, .15, 3)}
    for version, w in weights.items():
        labels = (train.to_numpy() @ np.array(w) > 0).astype(int)
        yield TabularBinding("synthetic-fraud", version,
                             SklearnAdapter(LogisticRegression(max_iter=1000).fit(train, labels)),
                             background, targets=[1],
                             constraints=DomainConstraints(bounds={name: (-4, 4) for name in train.columns}))
    x = pd.DataFrame(rng.uniform(0, 1, size=(220, 3)), columns=["mileage", "vehicle_age", "claim_history"])
    price = 200 + 440 * x.mileage + 100 * x.vehicle_age + 300 * x.claim_history
    yield TabularBinding("synthetic-insurance", "v1", RegressionAdapter(LinearRegression().fit(x, price)),
                         x.head(200), targets=[0], task="regression")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--studio-db", type=Path, help="Private SQLite file that keeps saved work between runs")
    parser.add_argument("--no-browser", action="store_true", help="only print the link")
    args = parser.parse_args()
    serve_studio(models(), port=args.port, studio_path=args.studio_db, open_browser=not args.no_browser)
