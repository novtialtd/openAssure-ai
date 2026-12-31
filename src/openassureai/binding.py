"""Trusted, deployment-registered model bindings. No uploaded model execution."""
from dataclasses import asdict
import threading
import math
import re
import numpy as np
import pandas as pd

from . import (Attribution, score, shap_interactions, shap_explain, lime_explain,
                global_importance, unique_pairs, interaction_graph, narrative,
                explain_regression, shap_regression, tabular_ranking_case, AuditConfig,
                MonitoringContract, capture_observation, audit_ranking,
                optimize_counterfactuals, DomainConstraints, build_report)
from .monitoring import digest, _label, _integer
from .tables import MAX_BACKGROUND, category_columns, check_numbers, is_missing, plain
from .reports import _plain

class TabularBinding:
    """A table model registered for Studio, with its past cases and targets.

    Columns are numbers or words. A word column accepts the words found in the
    background, plus any listed in ``categories={"job": [...]}``. A column accepts
    missing values when the background has one, or when named in ``allow_missing``.

    Without ``methods``, models with up to 8 columns use the exact method and larger
    ones, up to 100 columns, use SHAP. Every background row is used, up to the limit of 200.

    Models, background, reference, targets, constraints and method choices are
    trusted server configuration. A version must identify an immutable deployed model.
    """
    def __init__(self, model_id, version, adapter, background, *, targets,
                 task="classification", methods=None, reference=None,
                 constraints=None, domain=None, explanation_version="v1",
                 audit_config=AuditConfig(random_trials=3), categories=None, allow_missing=()):
        self.model_id = _label(model_id, "model_id", 128)
        self.version = _label(version, "version", 128)
        if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}",v) for v in (self.model_id,self.version)):
            raise ValueError("Model ID and version must be URL-safe identities")
        self.explanation_version = _label(explanation_version, "explanation_version", 128)
        if task not in ("classification", "regression"):
            raise ValueError("Unsupported task")
        self.task, self.adapter = task, adapter
        if not isinstance(background, pd.DataFrame) or not 1 <= len(background) <= MAX_BACKGROUND:
            raise ValueError("Background must contain 1–200 trusted rows. "
                             "From a larger table, pick them at random: table.sample(200, random_state=0)")
        self.features = tuple(background.columns)
        if not 1 <= len(self.features) <= 100 or len(set(self.features)) != len(self.features):
            raise ValueError("Expected 1–100 unique feature names")
        for name in self.features:
            _label(name, "feature", 128)
        self._read_columns(background, categories or {}, tuple(allow_missing))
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
        self.methods = tuple(methods) if methods is not None else ("exact",) if len(self.features) <= 8 else ("shap",)
        allowed = {"exact","shap","lime"} if task == "classification" else {"exact","shap"}
        if not self.methods or len(set(self.methods)) != len(self.methods) or not set(self.methods) <= allowed:
            raise ValueError("Unsupported method for model")
        if "exact" in self.methods and len(self.features) > 8:
            raise ValueError("Exact service explanations capped at 8 features; use shap or leave methods unset")
        if "shap" in self.methods:
            try:
                import shap  # noqa: F401 - slow to load, so load it before the first request
            except ImportError as exc:
                raise ValueError('This model needs SHAP: pip install "openassureai[shap]"') from exc
        if "lime" in self.methods and any(name not in self.choices for name in self.missing):
            raise ValueError("LIME cannot explain missing numbers; register exact or shap")
        if constraints is not None and not isinstance(constraints, DomainConstraints):
            raise TypeError("Constraints must be registered DomainConstraints")
        if constraints is not None:
            for name, choices in self.choices.items():
                if name in constraints.bounds or name in constraints.integer:
                    raise ValueError("Use categorical choices for word columns")
                if any(not self._known(name, v) for v in constraints.categorical.get(name, ())):
                    raise ValueError("Constraint uses a category that is not registered")
        self.constraints, self.domain = constraints, domain
        self._examples = {name: self._example(name) for name in self.features}
        if not isinstance(audit_config, AuditConfig):
            raise TypeError("Expected AuditConfig")
        self.audit_config = audit_config
        self.lock = threading.RLock()
        # Include the actual exact/SHAP/LIME background in the alignment identity.
        identity = {"version": self.explanation_version, "features": self.features,
            "background": [[plain(v) for v in row] for row in self.background.to_numpy().tolist()]}
        if self.choices or self.missing:
            identity["columns"] = self._columns()
        if len(self.background) > 32:
            # Versions up to 2.0.0rc17 used only the first 32 rows, so results are not comparable.
            identity["background_rows"] = len(self.background)
        self.alignment_version = digest(identity)

    def _read_columns(self, background, categories, allow_missing):
        words = category_columns(background)
        if not isinstance(categories, dict) or not set(categories) <= set(words):
            raise ValueError("Categories must name word columns in the background")
        if not set(allow_missing) <= set(self.features):
            raise ValueError("allow_missing must name background columns")
        check_numbers(background, words)
        self.background = background.astype(dict.fromkeys((f for f in self.features if f not in words), float)).copy(deep=True)
        self.missing = {f for f in self.features if f in allow_missing or any(map(is_missing, self.background[f]))}
        self.choices = {}
        for name in words:
            dtype = self.background[name].dtype
            values = list(dtype.categories) if isinstance(dtype, pd.CategoricalDtype) else list(self.background[name])
            values = [plain(v) for v in [*values, *categories.get(name, ())] if not is_missing(v)]
            unique = {(type(v).__name__, v): v for v in values}
            if any(type(v) not in (str,int,float) or (type(v) is str and len(v) > 128) for v in values):
                raise ValueError("Categories must be words of at most 128 characters, or numbers")
            if not 1 <= len(unique) <= 200:
                raise ValueError("Expected 1–200 categories in a word column")
            if isinstance(dtype, pd.CategoricalDtype) and any(v not in dtype.categories for v in values):
                raise ValueError("The background column type does not include every category")
            self.choices[name] = tuple(unique[k] for k in sorted(unique))

    def _known(self, name, value):
        return any(type(c) is type(value) and c == value for c in self.choices[name])

    def _columns(self):
        return [{"name": f, "kind": "category" if f in self.choices else "number",
                 "choices": list(self.choices[f]) if f in self.choices else None,
                 "missing": f in self.missing} for f in self.features]

    def _example(self, name):
        """Summaries that let a form suggest realistic inputs, or None when they could reveal a background row."""
        if len(self.background) < 10:
            return None
        present = self.background[name].dropna()
        if present.empty:
            return {"typical": None}
        if name in self.choices:
            return {"typical": plain(present.mode().iloc[0])}
        values = [float(v) for v in sorted(present.unique())]
        middle = float(present.median())
        if len(values) <= 10:
            return {"typical": min(values, key=lambda v: abs(v - middle)), "values": values}
        whole = all(v.is_integer() for v in values)
        low, middle, high = (float(round(v)) if whole else float(f"{v:.6g}")
                             for v in (present.quantile(.1), middle, present.quantile(.9)))
        return {"typical": middle, "low": low, "high": high, "whole": whole}

    def _frame(self, values):
        if not isinstance(values, dict) or set(values) != set(self.features):
            raise ValueError("Feature schema mismatch")
        row = {}
        for name in self.features:
            value, dtype = values[name], self.background[name].dtype
            if is_missing(value):
                if name not in self.missing:
                    raise ValueError("Missing value in a column that does not accept one")
                # Reuse the background's own marker; encoders treat None and NaN as different.
                value = next((v for v in self.background[name] if is_missing(v)), np.nan)
            elif name in self.choices:
                if not self._known(name, value):
                    raise ValueError("Unknown category")
            elif type(value) not in (float,int) or not math.isfinite(value):
                raise ValueError("Features must be finite numbers")
            else:
                value = float(value)
            row[name] = pd.Series([value], dtype=dtype)
        return pd.DataFrame(row, columns=self.features)

    def _target(self, target):
        if type(target) not in (str,int) or not any(type(t) == type(target) and t == target for t in self.targets):
            raise ValueError("Target not registered")

    def describe(self):
        """What this model accepts, as a dictionary."""
        return {"model_id": self.model_id,"version": self.version,"task": self.task,
                "features": list(self.features),"targets": list(self.targets),"methods": list(self.methods),
                "counterfactuals": self.constraints is not None and self.task == "classification",
                "global_importance": self.task == "classification",
                "columns": [{**c, "example": self._examples[c["name"]]} for c in self._columns()]}

    def _explain(self, row, target, method):
        self._target(target)
        if method not in self.methods:
            raise ValueError("Method not registered")
        matrix = None
        if self.task == "regression" and method == "shap":
            a = shap_regression(self.adapter,self.background,row,output=target,max_background=MAX_BACKGROUND)[0]
        elif self.task == "regression":
            a = explain_regression(self.adapter,self.background,row,output=target,
                                   max_features=8,max_background=MAX_BACKGROUND)[0]
        elif method == "exact":
            matrix, baseline = shap_interactions(self.adapter,self.background,row,target,
                                                  max_features=8,max_background=MAX_BACKGROUND)
            a = Attribution("exact_probability_shapley",target,
                            dict(zip(self.features,map(float,matrix.sum(axis=1)))),
                            float(score(self.adapter,row,target)[0]),float(baseline),
                            metadata={"background_rows":len(self.background),
                                      "background_given":len(self.background)})
        elif method == "shap":
            a = shap_explain(self.adapter,self.background,row,target,max_background=MAX_BACKGROUND)[0]
        else:
            a = lime_explain(self.adapter,self.background,row,target,num_samples=500)
        case = tabular_ranking_case(a,self.adapter,row,self.reference)
        contract = MonitoringContract.from_case(case,model_id=self.model_id,
                    explanation_version=self.alignment_version,config=self.audit_config)
        return a, case, contract, matrix

    def explain(self, values, target, method, *, audit=False, report_id):
        """Explain one case, as a dictionary."""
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
        """Explain one case as an :class:`Observation` to record."""
        row = self._frame(values)
        with self.lock:
            _, case, contract, _ = self._explain(row,target,method)
            return capture_observation(case,contract,observation_id=observation_id,
                model_version=self.version,cohort=cohort,observed_at=observed_at,
                audit=audit,config=self.audit_config)

    def global_(self, rows, target, repeats=3):
        """Rank the columns over many cases."""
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
        """Search for alternatives within the model's ``constraints``."""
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
