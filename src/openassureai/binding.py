"""Trusted, deployment-registered model bindings. No uploaded model execution."""
from dataclasses import asdict
import threading
import math
import re
import numpy as np
import pandas as pd

from . import (Attribution, score, shap_interactions, shap_explain, lime_explain,
                global_importance, unique_pairs, interaction_graph, narrative,
                explain_regression, tabular_ranking_case, AuditConfig,
                MonitoringContract, capture_observation, audit_ranking,
                optimize_counterfactuals, DomainConstraints, build_report)
from .monitoring import digest, _label, _integer
from .reports import _plain

class TabularBinding:
    """Bounded numeric tabular classifier or regressor (including Torch adapters).

    Models, background, reference, targets, constraints and method choices are
    trusted server configuration. A version must identify an immutable deployed model.
    """
    def __init__(self, model_id, version, adapter, background, *, targets,
                 task="classification", methods=("exact",), reference=None,
                 constraints=None, domain=None, explanation_version="v1",
                 audit_config=AuditConfig(random_trials=3)):
        self.model_id = _label(model_id, "model_id", 128)
        self.version = _label(version, "version", 128)
        if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}",v) for v in (self.model_id,self.version)):
            raise ValueError("Model ID and version must be URL-safe identities")
        self.explanation_version = _label(explanation_version, "explanation_version", 128)
        if task not in ("classification", "regression"):
            raise ValueError("Unsupported task")
        self.task, self.adapter = task, adapter
        if not isinstance(background, pd.DataFrame) or not 1 <= len(background) <= 200:
            raise ValueError("Background must contain 1–200 trusted numeric rows")
        self.features = tuple(background.columns)
        if not 1 <= len(self.features) <= 32 or len(set(self.features)) != len(self.features):
            raise ValueError("Expected 1–32 unique feature names")
        for name in self.features:
            _label(name, "feature", 128)
        self.background = background.astype(float).copy(deep=True)
        if not np.isfinite(self.background.to_numpy()).all():
            raise ValueError("Nonfinite background")
        if reference is not None and not isinstance(reference,dict):
            if not isinstance(reference,pd.DataFrame) or len(reference)!=1 or not reference.columns.is_unique:
                raise ValueError("Intervention reference must contain one row")
            reference=reference.to_dict("records")[0]
        self.reference = self.background.iloc[[0]].copy() if reference is None else self._frame(reference)
        self.targets = tuple(targets)
        if not self.targets or len(self.targets) > 32 or any(type(t) not in (str,int) for t in self.targets):
            raise ValueError("Explicit targets required")
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("Duplicate target")
        self.methods = tuple(methods)
        allowed = {"exact","shap","lime"} if task == "classification" else {"exact"}
        if not self.methods or len(set(self.methods)) != len(self.methods) or not set(self.methods) <= allowed:
            raise ValueError("Unsupported method for model")
        if "exact" in self.methods and len(self.features) > 8:
            raise ValueError("Exact service explanations capped at 8 features")
        if constraints is not None and not isinstance(constraints, DomainConstraints):
            raise TypeError("Constraints must be registered DomainConstraints")
        self.constraints, self.domain = constraints, domain
        if not isinstance(audit_config, AuditConfig):
            raise TypeError("Expected AuditConfig")
        self.audit_config = audit_config
        self.lock = threading.RLock()
        # Include the actual exact/SHAP/LIME background in the alignment identity.
        self.alignment_version = digest({"version": self.explanation_version,
            "background": self.background.to_numpy().tolist(), "features": self.features})

    def _frame(self, values):
        if not isinstance(values, dict) or set(values) != set(self.features):
            raise ValueError("Feature schema mismatch")
        if any(type(v) not in (float,int) or not math.isfinite(v) for v in values.values()):
            raise ValueError("Features must be finite numbers")
        return pd.DataFrame([[float(values[k]) for k in self.features]],columns=self.features)

    def _target(self, target):
        if type(target) not in (str,int) or not any(type(t) == type(target) and t == target for t in self.targets):
            raise ValueError("Target not registered")

    def describe(self):
        return {"model_id": self.model_id,"version": self.version,"task": self.task,
                "features": list(self.features),"targets": list(self.targets),"methods": list(self.methods),
                "counterfactuals": self.constraints is not None and self.task == "classification",
                "global_importance": self.task == "classification"}

    def _explain(self, row, target, method):
        self._target(target)
        if method not in self.methods:
            raise ValueError("Method not registered")
        matrix = None
        if self.task == "regression":
            a = explain_regression(self.adapter,self.background,row,output=target,
                                   max_features=8,max_background=32)[0]
        elif method == "exact":
            matrix, baseline = shap_interactions(self.adapter,self.background,row,target,
                                                  max_features=8,max_background=32)
            a = Attribution("exact_probability_shapley",target,
                            dict(zip(self.features,map(float,matrix.sum(axis=1)))),
                            float(score(self.adapter,row,target)[0]),float(baseline))
        elif method == "shap":
            a = shap_explain(self.adapter,self.background,row,target,max_background=32)[0]
        else:
            a = lime_explain(self.adapter,self.background,row,target,num_samples=500)
        case = tabular_ranking_case(a,self.adapter,row,self.reference)
        contract = MonitoringContract.from_case(case,model_id=self.model_id,
                    explanation_version=self.alignment_version,config=self.audit_config)
        return a, case, contract, matrix

    def explain(self, values, target, method, *, audit=False, report_id):
        row = self._frame(values)
        with self.lock:
            a, case, contract, matrix = self._explain(row,target,method)
            assurance = audit_ranking(case,config=self.audit_config) if audit else None
            if self.task == "classification":
                pairs, communities = None,None
                if matrix is not None:
                    pairs = unique_pairs(matrix,list(self.features))
                    _, communities = interaction_graph(pairs,list(self.features))
                    communities = [sorted(c) for c in communities]
                interpretation = None
                if self.domain is not None:
                    from . import interpret
                    interpretation = interpret(a,self.domain)
                report = build_report(report_id=report_id,model_name=self.model_id,target=target,
                    prediction=a.prediction,attribution=a,assurance=assurance,
                    interactions=pairs,communities=communities,narrative=narrative(a),
                    interpretation=interpretation,context={"model_version":self.version})
                result = report.to_dict()
            else:
                result = {"schema_version":"1.0","report_id":report_id,"model":{
                    "name":self.model_id,"target":target,"output_scale":"native",
                    "version":self.version,"prediction":a.prediction},
                    "attribution":_plain(a.to_dict()),"assurance":assurance.to_dict() if assurance else None,
                    "limitations":["Model-conditional explanation; not a causal estimate."]}
            result["monitoring_contract"] = asdict(contract)
            result["monitoring_contract_id"] = contract.id
            return _plain(result)

    def observe(self, values, target, method, *, observation_id, cohort, observed_at, audit=True):
        row = self._frame(values)
        with self.lock:
            _, case, contract, _ = self._explain(row,target,method)
            return capture_observation(case,contract,observation_id=observation_id,
                model_version=self.version,cohort=cohort,observed_at=observed_at,
                audit=audit,config=self.audit_config)

    def global_(self, rows, target, repeats=3):
        self._target(target)
        if self.task != "classification" or not 2 <= len(rows) <= 200:
            raise ValueError("Global classifier importance requires 2–200 rows")
        _integer(repeats,"repeats",1,10)
        data = pd.concat([self._frame(r) for r in rows],ignore_index=True)
        with self.lock:
            return {"method":"permutation_probability_sensitivity","model_id":self.model_id,
                "model_version":self.version,"target":target,"samples":len(data),
                "importance":global_importance(self.adapter,data,target=target,n_repeats=repeats),
                "limitations":["Prediction sensitivity; not a causal or accuracy measure."]}

    def counterfactual(self, values, target, threshold, direction, max_attempts=300, n_alternatives=3):
        self._target(target)
        if self.task != "classification" or self.constraints is None:
            raise ValueError("Counterfactuals unavailable for this model")
        _integer(max_attempts,"max_attempts",1,1000)
        _integer(n_alternatives,"n_alternatives",1,10)
        row = self._frame(values)
        with self.lock:
            return _plain(optimize_counterfactuals(self.adapter,row,target,self.constraints,
                    threshold=threshold,direction=direction,max_attempts=max_attempts,
                    n_alternatives=n_alternatives).to_dict())
