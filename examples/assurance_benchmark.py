"""Run deterministic, local model-backed explanation evidence benchmarks.

Two bundled scikit-learn datasets (Iris/Digits) use held-out evaluation rows.
Synthetic fitted regression, forecast and text models plus controlled oracles
exercise other contracts. No external data/model downloads or clinical claims.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_digits
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split

from openassureai import (
    Attribution, SklearnAdapter, RegressionAdapter, ForecastAdapter, OutputSpec,
    shap_interactions, lime_explain, explain_regression, make_lagged_supervised, score,
    explain_text, explain_image, explain_graph, TorchVisionAdapter, TorchGraphAdapter, grad_cam,
    AuditConfig, audit_ranking, compare_rankings, compare_methods, evaluate_support, MetricRule, evaluate_rules,
    text_ranking_case, image_ranking_case, graph_ranking_case, tabular_ranking_case, gradcam_ranking_case,
    BenchmarkEntry, summarize_benchmark, benchmark_report_json, render_benchmark_html,
)


def run(output_dir="demo_reports",include_torch=False):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _run(output_dir,include_torch)


def _run(output_dir,include_torch):
    rng=np.random.default_rng(42)
    config=AuditConfig(fractions=(.25,.5,.75,1.),random_trials=16,seed=42,max_evaluations=1024)
    entries=[]; metadata={"seed":42,"random_trials":16,"datasets":{},"cohorts":{}}
    def audit(name,case,description="",rules=None):
        report=audit_ranking(case,config=config)
        entries.append(BenchmarkEntry(name,report,description,evaluate_rules(report,rules) if rules else None))
        return report

    # Real bundled dataset, separate training and test partitions.
    iris=load_iris(as_frame=True)
    train,test,y_train,y_test=train_test_split(iris.data,iris.target,test_size=.25,random_state=42,stratify=iris.target)
    classifier=LogisticRegression(max_iter=1000).fit(train,y_train)
    adapter=SklearnAdapter(classifier)
    ref=train.mean().to_frame().T
    iris_reports=[]; iris_cases=[]
    for i in range(3):
        row=test.iloc[[i]]
        # Exact first-order Shapley values are row sums of the RC6 interaction matrix.
        matrix,base=shap_interactions(adapter,ref,row,target=1)
        attribution=Attribution("exact_probability_shapley",1,dict(zip(train.columns,map(float,matrix.sum(axis=1)))),
                                float(score(adapter,row,1)[0]),float(base))
        c=tabular_ranking_case(attribution,adapter,row,ref)
        iris_cases.append(c)
        iris_reports.append(audit(f"Iris / exact Shapley / held-out row {i+1}",c,
            "Target class 1 probability. Reference: training-column mean; exact 4-feature coalition game."))
    metadata["datasets"]["iris"]={"source":"scikit-learn bundled Iris","train_rows":len(train),
                                  "test_rows":len(test),"classification_test_accuracy":float(classifier.score(test,y_test)),
                                  "assurance_rows":3,"selection":"first three held-out rows, fixed target 1"}
    metadata["cohorts"]["iris_deletion"]=summarize_benchmark(iris_reports,metric_name="deletion_advantage")
    lime=lime_explain(adapter,train,test.iloc[[0]],target=1,num_samples=600)
    lime_case=tabular_ranking_case(lime,adapter,test.iloc[[0]],ref)
    audit("Iris / LIME / held-out row 1",lime_case,
          "Same model, target, row and deletion reference as exact Shapley. LIME is a local surrogate; no singleton replay claim.")
    entries.append(BenchmarkEntry("Iris / Shapley versus LIME agreement",compare_methods(iris_cases[0],lime_case,top_k=2),
                                  "Rank-only agreement; weights have different meanings and are not compared numerically."))

    # Real bundled images, no downloaded image files or processing of untrusted images.
    digits=load_digits()
    x=digits.data.astype(np.float64)/16.
    train,test,y_train,y_test=train_test_split(x,digits.target,test_size=.25,random_state=42,stratify=digits.target)
    digit_model=LogisticRegression(max_iter=1500).fit(train,y_train)
    def digit_predict(batch): return digit_model.predict_proba(batch.reshape(len(batch),-1))
    outputs=OutputSpec("probability",tuple(map(int,digit_model.classes_)))
    reports=[]
    # Choose by held-out label before explanation, never by benchmark success.
    for i,row in enumerate(test[y_test==3][:3]):
        image=row.reshape(8,8,1)
        explanation=explain_image(digit_predict,image,target=3,patch_size=(2,2),outputs=outputs)
        case=image_ranking_case(explanation,digit_predict,image,outputs=outputs)
        reports.append(audit(f"Digits / patch occlusion / class 3 row {i+1}",case,
            "Held-out handwritten digit. Zero-pixel reference; probability of class 3."))
    metadata["datasets"]["digits"]={"source":"scikit-learn bundled Digits","train_rows":len(train),"test_rows":len(test),
                                    "classification_test_accuracy":float(digit_model.score(test,y_test)),
                                    "assurance_rows":3,"selection":"first three held-out true class 3 rows"}
    metadata["cohorts"]["digits_deletion"]=summarize_benchmark(reports,metric_name="deletion_advantage")

    # Fitted native regression. No test sample in the background.
    data=pd.DataFrame(rng.normal(size=(240,4)),columns=["volume","price","season","noise"])
    y=30+8*data.volume-4*data.price+2*data.season+rng.normal(0,.1,len(data))
    train=data.iloc[:200]; test=data.iloc[200:]; model=LinearRegression().fit(train,y.iloc[:200])
    a=RegressionAdapter(model); ref=train.mean().to_frame().T
    explanation=explain_regression(a,train,test.iloc[[0]])[0]
    audit("Synthetic demand / regression Shapley",tabular_ranking_case(explanation,a,test.iloc[[0]],ref),
          "Fitted linear regression on synthetic data, held-out row, native demand units.")
    metadata["datasets"]["regression"]={"source":"synthetic deterministic seed 42","train_rows":200,
                                        "test_rows":40,"test_r2":float(model.score(test,y.iloc[200:]))}

    # Chronological fixed-horizon training; all training outcomes precede cutoff.
    t=np.arange(180); series=30+.08*t+3*np.sin(t/6)+rng.normal(0,.15,len(t))
    train,targets,_=make_lagged_supervised(series,lags=4,horizons=(1,3),train_end=130)
    all_x,all_y,origins=make_lagged_supervised(series,lags=4,horizons=(1,3))
    eval_x=all_x.loc[origins>=130]; eval_y=all_y.loc[origins>=130]
    model=LinearRegression().fit(train,targets); forecast=ForecastAdapter(model,(1,3))
    row=eval_x.iloc[[0]]; ref=train.mean().to_frame().T
    explanation=forecast.explain_horizon(train,row,3)[0]
    audit("Synthetic demand / forecast t+3",tabular_ranking_case(explanation,forecast,row,ref),
          "Chronologically held-out forecast origin; horizon t+3 in native demand units.")
    metadata["datasets"]["forecast"]={"source":"synthetic deterministic time series","training_cutoff":130,
                                       "training_rows":len(train),"test_rows":len(eval_x),
                                       "test_r2_multioutput":float(model.score(eval_x,eval_y))}

    # Fitted sequence classification pipeline using token count representation.
    tokens=rng.integers(1,8,size=(250,6))
    token_weights=np.array([0.,0.,2.,-2.,1.,0.,0.,-.5])
    label=(token_weights[tokens].sum(1)>0).astype(int)
    def counts(ids,mask):
        return np.array([np.bincount(row[keep.astype(bool)],minlength=8)[1:] for row,keep in zip(ids,mask)],dtype=float)
    train=counts(tokens[:200],np.ones_like(tokens[:200]));test=counts(tokens[200:],np.ones_like(tokens[200:]))
    text_model=LogisticRegression(max_iter=1000).fit(train,label[:200])
    def text_predict(ids,mask): return text_model.predict_proba(counts(ids,mask))
    ts=OutputSpec("probability",("routine","review"))
    row=tokens[200]
    text_e=explain_text(text_predict,row,target="review",reference_token_id=0,outputs=ts)
    audit("Synthetic claims / fitted text classifier",text_ranking_case(text_e,text_predict,row,outputs=ts),
          "Held-out synthetic token sequence; fitted logistic model, reference token ignored by count encoder.")
    metadata["datasets"]["text"]={"source":"synthetic fixed-length claims tokens","train_rows":200,"test_rows":50,
                                  "classification_test_accuracy":float(text_model.score(test,label[200:]))}

    # Known-support oracle and deliberately incorrect ranking on exactly the same model/input.
    def oracle(ids,mask): return (ids*mask).sum(1)[:,None]
    original=[9,3,0,0]
    e=explain_text(oracle,original,target=0,reference_token_id=0)
    c=text_ranking_case(e,oracle,original)
    checks=[MetricRule("prediction_replay_error","<=",1e-6),MetricRule("singleton_replay_error","<=",1e-6),
            MetricRule("deletion_advantage",">=",0.)]
    audit("Text oracle / correct ranking",c,"Controlled linear toy model; known nonzero support. Example thresholds only.",checks)
    bad=replace(c,method="deliberately_wrong_ranking",weights={"tokens:0:1":0.,"tokens:1:2":0.,"tokens:2:3":9.,"tokens:3:4":3.},
                expected_singletons=None)
    audit("Text oracle / wrong-ranking negative control",bad,
          "Identical model and input, irrelevant tokens ranked first. Negative advantage indicates worse than random.",
          [MetricRule("deletion_advantage",">=",0.)])
    for label,case in [("Correct",c),("Wrong",bad)]:
        support=evaluate_support(case,["tokens:0:1","tokens:1:2"],top_k=2)
        entries.append(BenchmarkEntry(f"Text oracle / {label.lower()} support recovery",support,
            "Known-support benchmark; fractional treatment of rank ties.",evaluate_rules(support,[MetricRule("precision_at_k",">=",1.)])))
    repeat=text_ranking_case(explain_text(oracle,original,target=0,reference_token_id=0),oracle,original)
    r=compare_rankings(c,[repeat],top_k=2,mode="repeat")
    entries.append(BenchmarkEntry("Text oracle / rerun reproducibility",r,"Actual second explanation of identical input."))
    variants=[]
    for row in ([8,4,0,0],[9,4,0,0],[3,0,0,9]):
        variants.append(text_ranking_case(explain_text(oracle,row,target=0,reference_token_id=0),oracle,row))
    r=compare_rankings(c,variants,top_k=2,max_prediction_shift=0.,mode="perturbation")
    entries.append(BenchmarkEntry("Text oracle / conditional stability",r,
        "Two score-preserving variants, including changed ranking; one changed-score variant is explicitly excluded. Positions are aligned."))

    # Graph oracle: incoming one-hop weighted messages. Actual combined edge and node edits.
    graph=nx.DiGraph()
    for name,value in (("merchant",4.),("account",1.),("neighbor",2.),("unrelated",0.)):
        graph.add_node(name,features=[value])
    graph.add_edges_from([("merchant","account"),("neighbor","account")])
    def graph_predict(g,node):
        return [[g.nodes[node]["features"][0]+sum(g.nodes[n]["features"][0] for n in g.predecessors(node))]]
    ge=explain_graph(graph_predict,graph,target=0,target_node="account",node_attribute="features")
    gc=graph_ranking_case(ge,graph_predict,graph)
    audit("Graph / one-hop node and edge oracle",gc,"Directed graph; simultaneous node-feature masking and edge removal. No nodes deleted.")
    if include_torch:
        import torch
        from torch import nn
        class ImageModel(nn.Module):
            def __init__(self):
                super().__init__();self.conv=nn.Conv2d(1,1,1,bias=False)
                with torch.no_grad(): self.conv.weight.fill_(1.)
            def forward(self,x): return self.conv(x).sum((2,3))
        cnn=TorchVisionAdapter(ImageModel())
        image=np.zeros((8,8,1),np.float32); image[2:4,2:4]=2; image[4:6,4:6]=1
        cam=grad_cam(cnn,image,target=0,layer="conv")
        case=gradcam_ranking_case(cam,cnn,image,patch_size=(2,2))
        audit("PyTorch CNN / Grad-CAM",case,"Controlled CNN; positive spatial ranking verified with input-patch interventions, raw logits.")
        support=evaluate_support(case,["patch:2:2","patch:4:4"],top_k=2)
        entries.append(BenchmarkEntry("PyTorch CNN / localization support",support,
                                      "Known nonzero image patches in controlled fixture, not object labels."))
        class GNN(nn.Module):
            def forward(self,x,edge_index):
                src,dst=edge_index;out=x.clone();out.index_add_(0,dst,x[src]);return out
        gnn=TorchGraphAdapter(GNN(),scope="node")
        e=explain_graph(gnn,graph,target=0,target_node="account",node_attribute="features")
        audit("PyTorch GNN / node and edge interventions",graph_ranking_case(e,gnn,graph),
              "Actual torch message-passing forward pass; controlled synthetic graph.")

    destination=Path(output_dir);destination.mkdir(parents=True,exist_ok=True)
    title="OpenAssure AI · multimodal explanation assurance benchmark"
    data=benchmark_report_json(entries,title=title,metadata=metadata)
    (destination/"assurance_benchmark.json").write_text(data,encoding="utf-8")
    (destination/"assurance_benchmark.html").write_text(render_benchmark_html(entries,title=title),encoding="utf-8")
    (destination/"assurance_benchmark_cohorts.json").write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding="utf-8")
    print(f"Saved {len(entries)} evidence sections to {destination}")
    for entry in entries:
        value=entry.report.metrics.get("deletion_advantage")
        if value and value.status=="measured":
            print(f"{entry.name}: deletion advantage {value.value:+.6f} ({entry.report.metadata['output_scale']})")
        if entry.policy: print(f"  example policy: {entry.policy['status']}")
    return entries


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch",action="store_true",help="Include controlled PyTorch Grad-CAM and GNN benchmarks")
    parser.add_argument("--output-dir",default="demo_reports")
    args=parser.parse_args()
    run(args.output_dir,args.torch)
