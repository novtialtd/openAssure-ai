"""Framework-independent, probability-targeted explanation primitives."""
import threading
from copy import copy
from dataclasses import dataclass, field
from typing import Any, Callable
import numpy as np
import pandas as pd

from .tables import MAX_BACKGROUND, Codes, align, category_columns, check_numbers, pick_background


def frame(data, names=None):
    if isinstance(data, pd.DataFrame):
        if not data.columns.is_unique: raise ValueError("Duplicate feature names")
        return data.copy()
    arr = np.asarray(data)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError("Expected a two-dimensional feature matrix")
    if names is not None and len(names) != arr.shape[1]:
        raise ValueError("Feature name count does not match feature matrix")
    return frame(pd.DataFrame(arr, columns=names))



def _probabilities(values,x,classes):
    p=np.asarray(values,dtype=float)
    rows=x.shape[0] if hasattr(x,"shape") and len(x.shape)==2 else len(x)
    if (p.ndim!=2 or p.shape[0]!=rows or p.shape[1]==0 or
        (classes is not None and len(classes) not in (0,p.shape[1])) or not np.isfinite(p).all()):
        raise ValueError("Invalid prediction row count or class dimensions")
    if (p < -1e-8).any() or (p > 1+1e-8).any() or not np.allclose(p.sum(axis=1),1,rtol=0,atol=1e-5):
        raise ValueError("Prediction matrix must contain normalized probabilities")
    return p


def _classwise_estimator(model):
    """Request class scores without changing the caller's fitted classifier."""
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
    from sklearn.pipeline import Pipeline
    from sklearn.svm import NuSVC, SVC

    if isinstance(model, (GridSearchCV, RandomizedSearchCV)):
        return _classwise_estimator(model.best_estimator_)
    if isinstance(model, Pipeline):
        name, final = model.steps[-1]
        scorer = _classwise_estimator(final)
        if scorer is final:
            return model
        pipeline = copy(model)
        pipeline.steps = [*model.steps[:-1], (name, scorer)]
        return pipeline
    if getattr(model, "decision_function_shape", None) != "ovo":
        return model
    if not isinstance(model, (SVC, NuSVC)):
        raise ValueError("Pairwise decision scores require a classifier with predict_proba or one score per class")
    # With three classes there are also three pairs, so shape checks alone
    # cannot tell a pairwise margin from a class score.
    scorer = copy(model)
    scorer.decision_function_shape = "ovr"
    return scorer


class SklearnAdapter:
    """Wrap a fitted classifier, using its probabilities when available.

    Otherwise, normalize binary or per-class decision scores with a sigmoid
    or softmax. These scores are uncalibrated. Multiclass SVC and NuSVC
    use their one-vs-rest scores even when configured for pairwise output.
    """

    def __init__(self, model):
        self.model = model
        self.classes = list(getattr(model, "classes_", []))

    def predict_proba(self, x):
        """Return probabilities or normalized decision scores, one row per case."""
        if hasattr(self.model, "predict_proba"):
            return _probabilities(self.model.predict_proba(x),x,self.classes)
        if hasattr(self.model, "decision_function"):
            scorer = _classwise_estimator(self.model) if len(self.classes) > 2 else self.model
            z = np.asarray(scorer.decision_function(x), dtype=float)
            if z.ndim not in (1,2) or not np.isfinite(z).all() or (z.ndim==2 and not z.shape[1]):
                raise ValueError("Invalid decision scores")
            if z.ndim == 1:
                p = 1 / (1 + np.exp(-np.clip(z, -700, 700)))
                return _probabilities(np.column_stack((1-p,p)),x,self.classes)
            e = np.exp(z - z.max(axis=1, keepdims=True))
            return _probabilities(e/e.sum(axis=1,keepdims=True),x,self.classes)
        raise TypeError("Estimator needs predict_proba or decision_function")


class TorchAdapter:
    """Wraps a PyTorch classifier for tables of numbers. ``output`` is ``"logits"`` or ``"probabilities"``."""

    def __init__(self, model, classes=None, device="cpu", output="logits"):
        if output not in ("logits", "probabilities"):
            raise ValueError("output must be logits or probabilities")
        self.model, self.classes, self.device, self.output = model, list(classes) if classes is not None else [], device, output

    def predict_proba(self, x):
        """The chance of each answer, one row per case."""
        import torch
        a = frame(x).to_numpy(dtype=np.float32)
        modes = [(module,module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            with torch.no_grad():
                z = self.model(torch.as_tensor(np.array(a, dtype=np.float32, copy=True, order="C"), device=self.device)).detach().cpu().numpy()
        finally:
            for module,mode in modes:
                module.training = mode
        z = z.astype(float)
        if z.ndim not in (1,2) or len(z)!=len(a) or not np.isfinite(z).all():
            raise ValueError("Invalid Torch predictions")
        if z.ndim == 1 or (z.ndim == 2 and z.shape[1] == 1):
            z = z.reshape(-1)
            p = 1 / (1 + np.exp(-np.clip(z, -700, 700))) if self.output == "logits" else z
            out = np.column_stack((1-p, p))
        elif self.output == "logits":
            e = np.exp(z - z.max(axis=1, keepdims=True))
            out = e / e.sum(axis=1, keepdims=True)
        else:
            out = z
        if not np.isfinite(out).all() or (out < 0).any() or not np.allclose(out.sum(axis=1), 1, atol=1e-5):
            raise ValueError("Model produced invalid probabilities")
        return _probabilities(out,a,self.classes)


def target_index(adapter, target):
    if target is None:
        raise ValueError("An explicit target class is required")
    if adapter.classes is not None and len(adapter.classes):
        if not pd.Index(adapter.classes).is_unique: raise ValueError("Duplicate class labels")
        if target not in adapter.classes:
            raise ValueError(f"Unknown target {target!r}; classes={adapter.classes!r}")
        return list(adapter.classes).index(target)
    if isinstance(target,(bool,np.bool_)) or not isinstance(target, (int, np.integer)) or target < 0:
        raise ValueError("Without classes, target must be a nonnegative class index")
    return int(target)


def score(adapter, x, target):
    """The chance of ``target`` for each row."""
    idx = target_index(adapter, target)
    p = _probabilities(adapter.predict_proba(x),x,adapter.classes)
    if idx>=p.shape[1]: raise ValueError("Invalid prediction matrix or class index")
    return p[:, idx]


@dataclass
class Attribution:
    """What each column did to one prediction. ``values`` holds the contributions, on the probability scale."""

    method: str
    target: Any
    values: dict
    prediction: float
    baseline: float | None = None
    fidelity: float | None = None
    metadata: dict = field(default_factory=dict)

    def summary(self):
        # Normalise before multiplying by 100: multiplying first can exceed
        # the exact upper bound through floating-point rounding.
        """The contributions as a list, the strongest first."""
        import math

        contributions = {key: float(value) for key, value in self.values.items()}
        if not all(math.isfinite(value) for value in contributions.values()):
            raise ValueError("Attribution contributions must be finite")
        magnitudes = [abs(value) for value in contributions.values()]
        scale = max(magnitudes, default=0.0)
        # Scaling avoids overflow for large but individually finite values.
        total = math.fsum(m / scale for m in magnitudes) if scale else 0.0
        rows = []
        for key, value in sorted(contributions.items(), key=lambda item: -abs(item[1])):
            share = ((abs(value) / scale) / total) * 100.0 if total else 0.0
            share = min(100.0, max(0.0, share))
            rows.append({"feature": key, "contribution": value,
                         "magnitude_share_pct": share,
                         "direction": "increase" if value > 0 else "decrease" if value < 0 else "neutral"})
        return rows


_SHAP_LOCK = threading.Lock()
SHAP_SEED = 42


def shap_evaluations(features):
    """Default sampling effort: at least 20 feature orderings, each used forwards and backwards."""
    return max(500, 20 * (2 * features + 1))


def _shap_rows(predict, bg, obs, max_evals):
    """Sampled Shapley values per row as (values, baseline), and the evaluations used.

    ``predict`` receives tables with the background's own column types. Every row
    starts from the same seed, so a row gets the same answer each time, alone or in
    a batch. SHAP seeds NumPy's global generator; its state is restored afterwards.
    """
    import shap
    bg, obs = align(bg, bg, obs)
    words = category_columns(bg, obs)
    codes = Codes(bg, obs) if words else None
    if codes is not None:
        check_numbers(bg, words)
        check_numbers(obs, words)
        bg, obs = codes.encode(bg), codes.encode(obs)
    least = 2 * bg.shape[1] + 1
    if max_evals is None:
        max_evals = shap_evaluations(bg.shape[1])
    if type(max_evals) is not int or not least <= max_evals <= 50000:
        raise ValueError(f"max_evals must be an integer between {least} and 50000")
    def call(x):
        return predict(frame(x, bg.columns) if codes is None else codes.decode(x))
    out = []
    # Given a plain table, SHAP would silently drop rows beyond 100.
    masker = shap.maskers.Independent(bg, max_samples=len(bg))
    with _SHAP_LOCK:
        state = np.random.get_state()
        try:
            for i in range(len(obs)):
                explainer = shap.Explainer(call, masker, algorithm="permutation", seed=SHAP_SEED)
                result = explainer(obs.iloc[[i]], max_evals=max_evals, silent=True)
                out.append((np.asarray(result.values[0], dtype=float), float(np.asarray(result.base_values)[0])))
        finally:
            np.random.set_state(state)
    return out, max_evals


def shap_explain(adapter, background, observations, target, max_background=MAX_BACKGROUND, max_evals=None):
    """Explain rows with SHAP, for up to 100 columns. The same inputs always give the same result.

    ``max_evals`` sets the sampling effort. Raise it for steadier values; the
    default grows with the number of columns (see ``shap_evaluations``).

    A background with more than ``max_background`` rows (at most 200) is reduced to a
    random sample of it, the same one each time. The metadata records ``background_rows``
    used and ``background_given``. Fewer rows are faster but give less steady reasons.
    """
    bg, obs = frame(background), frame(observations)
    if list(bg.columns) != list(obs.columns):
        raise ValueError("Feature schema mismatch")
    if len(obs) > 100 or bg.shape[1] > 100:
        raise ValueError("SHAP input exceeds safe default budget (100 rows, 100 features)")
    if not 1 <= max_background <= MAX_BACKGROUND:
        raise ValueError(f"max_background must be between 1 and {MAX_BACKGROUND}")
    given = len(bg)
    bg = pick_background(bg, max_background)
    if bg.empty:
        raise ValueError("Background cannot be empty")
    rows, evaluations = _shap_rows(lambda x: score(adapter, x, target), bg, obs, max_evals)
    predictions = score(adapter, *align(bg, obs), target)
    return [Attribution("shap", target, dict(zip(obs.columns, map(float, values))), float(p), baseline,
                        metadata={"scale": "probability", "additivity_residual": float(p - baseline - values.sum()),
                                  "evaluations": evaluations, "seed": SHAP_SEED,
                                  "background_rows": len(bg), "background_given": given})
            for (values, baseline), p in zip(rows, predictions)]


def lime_explain(adapter, background, observation, target, num_samples=1000, categorical_features=()):
    """Explain one row with LIME, which fits a simpler copy of the model around it. Needs numbers with none missing."""
    from ._lime.lime_tabular import LimeTabularExplainer
    bg, obs = frame(background), frame(observation)
    if list(bg.columns) != list(obs.columns) or len(obs) != 1 or bg.empty:
        raise ValueError("LIME requires one observation and nonempty matching background")
    if type(num_samples) is not int or not 100 <= num_samples <= 20000:
        raise ValueError("LIME num_samples must be between 100 and 20000")
    idx = target_index(adapter, target)
    categorical_features = list(categorical_features)
    if max(num_samples, len(bg)) * bg.shape[1] > 2000000:
        raise ValueError("LIME cell budget exceeded")
    bg, obs = align(bg, bg, obs)
    words = category_columns(bg, obs)
    for df in (bg,obs):
        try: check_numbers(df, words, allow_missing=False)
        except ValueError as exc: raise ValueError("LIME requires finite numeric features; use SHAP or exact values when numbers are missing") from exc
    if any(isinstance(i,bool) or not isinstance(i,(int,np.integer)) or not 0<=i<bg.shape[1] for i in categorical_features) or len(set(categorical_features))!=len(categorical_features):
        raise ValueError("Invalid categorical indices")
    for i in categorical_features:
        for df in (bg,obs):
            values=df.iloc[:,i].to_numpy(dtype=float)
            if (values!=np.floor(values)).any(): raise ValueError("Expected integral categories")
    codes = Codes(bg, obs) if words else None
    if codes is not None:
        categorical_features = sorted({*map(int, categorical_features), *codes.levels})
        original, bg, obs = obs, codes.encode(bg), codes.encode(obs)
    def restore(a):
        return frame(a, bg.columns) if codes is None else codes.decode(a)
    names = list(adapter.classes) if adapter.classes is not None and len(adapter.classes) else [str(i) for i in range(adapter.predict_proba(restore(bg.iloc[:1])).shape[1])]
    explainer = LimeTabularExplainer(bg.to_numpy(dtype=float), feature_names=list(bg.columns), class_names=list(map(str, names)), categorical_features=list(categorical_features), categorical_names=codes.names if codes else None, mode="classification", random_state=42)
    explanation = explainer.explain_instance(obs.iloc[0].to_numpy(dtype=float), lambda a: _probabilities(adapter.predict_proba(restore(a)),a,adapter.classes), labels=(idx,), num_features=len(bg.columns), num_samples=num_samples)
    values = {str(bg.columns[j]): float(v) for j, v in explanation.local_exp[idx]}
    return Attribution("lime", target, values, float(score(adapter, obs if codes is None else original, target)[0]), float(explanation.intercept[idx]), float(explanation.score), {"scale": "local surrogate", "conditions": explanation.as_list(label=idx)})


def global_importance(adapter, x, y=None, target=None, n_repeats=5, seed=42):
    """Rank the columns by how much the chance moves when each one is shuffled."""
    if type(n_repeats) is not int or not 1 <= n_repeats <= 100:
        raise ValueError("n_repeats must be positive")
    data = frame(x)
    if data.empty:
        raise ValueError("Data cannot be empty")
    baseline = score(adapter, data, target)
    rng = np.random.default_rng(seed)
    out = {}
    for name in data.columns:
        shifts = []
        for _ in range(n_repeats):
            perturbed = data.copy()
            if pd.api.types.is_numeric_dtype(data[name].dtype):
                perturbed[name] = rng.permutation(data[name].to_numpy())
            else:
                perturbed[name] = data[name].take(rng.permutation(len(data))).set_axis(data.index)
            shifts.append(float(np.mean(np.abs(score(adapter, perturbed, target) - baseline))))
        out[name] = float(np.mean(shifts))
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def narrative(attribution: Attribution, top_k=3):
    """One sentence naming the strongest contributions."""
    drivers = attribution.summary()[:top_k]
    detail = "; ".join(f"{r['feature']} ({r['direction']}, signed contribution {r['contribution']:+.4f})" for r in drivers)
    return f"For target {attribution.target!r}, model output is {attribution.prediction:.3f}. {attribution.method.upper()} highlights: {detail or 'no features'}. Contributions describe the model, not causal effects or guaranteed interventions."
