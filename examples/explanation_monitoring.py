"""Reproducible monitoring on fitted synthetic fraud and insurance models.

No private customer records. Policies are illustrative, not real underwriting rules.
"""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression

from openassureai import (
    Attribution, SklearnAdapter, score, shap_interactions, tabular_ranking_case,
    RegressionAdapter, explain_regression, AuditConfig, MonitoringContract,
    MonitoringWindow, MonitoringPolicy, MetricRule, capture_observation,
    MonitorStore, monitoring_report_json, render_monitoring_html,
)


def run(store):
    rng = np.random.default_rng(42)
    cfg = AuditConfig(random_trials=3)
    base = MonitoringWindow("v1","retail","2026-01-01T00:00:00Z","2026-02-01T00:00:00Z")
    stable = MonitoringWindow("v1","retail","2026-02-01T00:00:00Z","2026-03-01T00:00:00Z")
    release = MonitoringWindow("v2","retail",stable.start,stable.end)
    sparse = MonitoringWindow("v2","pilot",stable.start,stable.end)
    train = pd.DataFrame(rng.normal(size=(300,3)), columns=["amount_z","velocity_z","device_risk_z"])
    test = pd.DataFrame(rng.normal(size=(12,3)), columns=train.columns)
    ref = pd.DataFrame([[0.,0.,0.]], columns=train.columns)
    # Two fitted models using deliberately different synthetic label processes.
    y1 = (2.8*train.amount_z + .15*train.velocity_z + .1*train.device_risk_z > 0).astype(int)
    y2 = (.1*train.amount_z + .2*train.velocity_z + 2.8*train.device_risk_z > 0).astype(int)
    adapters = [SklearnAdapter(LogisticRegression(max_iter=1000).fit(train,y)) for y in (y1,y2)]
    def fraud_case(adapter,row):
        matrix, b = shap_interactions(adapter, ref, row, target=1)
        a = Attribution("exact_probability_shapley",1,dict(zip(train.columns,map(float,matrix.sum(axis=1)))),
                        float(score(adapter,row,1)[0]),float(b))
        return tabular_ranking_case(a,adapter,row,ref)
    fc = MonitoringContract.from_case(fraud_case(adapters[0],test.iloc[[0]]),model_id="synthetic-fraud",
                                     explanation_version="exact-shapley-v1",config=cfg)
    def record_cases(contract, window, prefix, cases):
        for i, c in enumerate(cases):
            store.record(capture_observation(c,contract,observation_id=f"{prefix}-{i}",
                model_version=window.model_version,cohort=window.cohort,observed_at=window.start,config=cfg))
    old = [fraud_case(adapters[0],test.iloc[[i]]) for i in range(len(test))]
    new = [fraud_case(adapters[1],test.iloc[[i]]) for i in range(len(test))]
    record_cases(fc,base,"fraud-baseline",old)
    record_cases(fc,stable,"fraud-stable",old)  # deliberately identical replay control, not independent sample
    record_cases(fc,release,"fraud-release",new)
    record_cases(fc,sparse,"fraud-pilot",new[:2])
    p = MonitoringPolicy("illustrative-fraud-release-v1",
        (MetricRule("distribution_jsd","<=",.1),MetricRule("assurance_current.mean.prediction_replay_error","<=",1e-6)),
        min_samples=10,min_assurance_coverage=1)
    result = [store.review("fraud-stable-replay",fc,base,stable,p,top_k=1),
              store.review("fraud-model-version-change",fc,base,release,p,top_k=1),
              store.review("fraud-insufficient-pilot",fc,base,sparse,p,top_k=1)]
    # Fitted native regression; fixed model and reference, changed population.
    x = pd.DataFrame(rng.uniform(.2,1,size=(300,3)),columns=["mileage_scaled","vehicle_age_scaled","claim_history_scaled"])
    model = RegressionAdapter(LinearRegression().fit(x, 200+400*x.mileage_scaled+100*x.vehicle_age_scaled+300*x.claim_history_scaled))
    reference = pd.DataFrame([[0.,0.,0.]],columns=x.columns)
    a = pd.DataFrame(rng.uniform(.05,.15,size=(12,3)),columns=x.columns); a["mileage_scaled"] += .8
    b = pd.DataFrame(rng.uniform(.05,.15,size=(12,3)),columns=x.columns); b["claim_history_scaled"] += .8
    def ins_case(row):
        attr = explain_regression(model, reference, row)[0]
        return tabular_ranking_case(attr,model,row,reference)
    ins = MonitoringContract.from_case(ins_case(a.iloc[[0]]),model_id="synthetic-insurance-cost",
                                       explanation_version="exact-shapley-v1",config=cfg)
    record_cases(ins,base,"insurance-baseline",[ins_case(a.iloc[[i]]) for i in range(len(a))])
    record_cases(ins,stable,"insurance-current",[ins_case(b.iloc[[i]]) for i in range(len(b))])
    ip = MonitoringPolicy("illustrative-insurance-population-v1",
        (MetricRule("distribution_jsd","<=",.1),MetricRule("prediction_ks","<=",.5)),min_samples=10)
    result.append(store.review("insurance-population-shift",ins,base,stable,ip,top_k=1))
    assert store.verify_integrity() == result[-1].event_head
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("demo_reports"))
    parser.add_argument("--ledger",type=Path,help="Optional new SQLite ledger to retain")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.ledger:
        if args.ledger.exists():
            parser.error("Use a new ledger path to avoid mixing demonstration runs")
        result = run(MonitorStore(args.ledger))
    else:
        with TemporaryDirectory() as tmp:
            result = run(MonitorStore(Path(tmp)/"monitor.db"))
    (args.output_dir/"explanation_monitoring.json").write_text(monitoring_report_json(result)+"\n",encoding="utf-8")
    (args.output_dir/"explanation_monitoring.html").write_text(render_monitoring_html(result,title="OpenAssure AI | Milestone 8 monitoring"),encoding="utf-8")
    for item in result:
        print(json.dumps({"review":item.event_id,"status":item.decision["status"],
            "baseline":item.report["metrics"]["baseline_count"]["value"],
            "current":item.report["metrics"]["current_count"]["value"],
            "jsd":item.report["metrics"]["distribution_jsd"]["value"],
            "prediction_ks":item.report["metrics"]["prediction_ks"]["value"]}))
    print("Ledger verified:",result[-1].event_head)


if __name__ == "__main__":
    main()
