"""Cross-modality, model-backed ranking diagnostics and explicit evidence gates.

No cross-output score normalization, universal reliability score, or causal claim.
The evaluator receives trusted intervention callbacks, not serialized models.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping, Callable, Iterable
from types import MappingProxyType
import math
import json
import hashlib
import numpy as np

from .assurance import Metric, AssuranceReport
from .structured import _integer, _score_delta


def _finite(value, name):
    if isinstance(value, (bool, np.bool_, str, bytes, complex, np.complexfloating)) or np.ndim(value)!=0:
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _mean(values):
    return math.fsum(x / len(values) for x in values)


def _strict_json(x):
    return json.dumps(x, allow_nan=False, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _all_valid(_):
    return True


@dataclass(frozen=True)
class RankingCase:
    """An order of parts, with a way to score the model when parts are removed. Used by :func:`audit_ranking`.

    Callback must apply all requested interventions to a fresh original input.
    It is invoked with a frozenset, including the empty set. This contract also
    supports third-party explainers. Keys and reference must express exactly
    the same component identities/policy when comparing cases.
    """
    modality: str
    method: str
    target: str | int
    output_scale: str
    prediction: float
    weights: Mapping[str, float]
    score_removed: Callable[[frozenset[str]], float]
    reference: dict
    expected_singletons: Mapping[str, float] | None = None
    admissible: Callable[[frozenset[str]], bool] = _all_valid
    semantics: str = "signed"
    context: dict = field(default_factory=dict)
    _reference_signature: str = field(init=False, repr=False)
    _context_signature: str = field(init=False, repr=False)

    def __post_init__(self):
        if any(not isinstance(v, str) or not v for v in (self.modality, self.method)):
            raise ValueError("Modality and method are required")
        if self.output_scale not in ("native", "logit", "probability"):
            raise ValueError("Unknown output scale")
        if type(self.target) not in (str,int):
            raise ValueError("Target must be a string or integer")
        if self.semantics not in ("signed", "positive"):
            raise ValueError("Unknown ranking semantics")
        if not callable(self.score_removed) or not callable(self.admissible):
            raise TypeError("Intervention callbacks must be callable")
        if not isinstance(self.weights, Mapping) or not 1 <= len(self.weights) <= 4096:
            raise ValueError("Expected 1 to 4096 ranking components")
        if any(not isinstance(k,str) or not k for k in self.weights):
            raise ValueError("Component keys must be nonempty strings")
        weights = {k:_finite(v,"ranking weight") for k,v in self.weights.items()}
        if self.semantics == "positive" and any(v<0 for v in weights.values()):
            raise ValueError("Positive-evidence weights cannot be negative")
        prediction = _finite(self.prediction,"prediction")
        if self.output_scale == "probability" and not 0 <= prediction <= 1:
            raise ValueError("Probability prediction out of range")
        if not isinstance(self.reference,dict) or not isinstance(self.context,dict):
            raise ValueError("Reference and context must be JSON objects")
        reference = _strict_json(self.reference)
        context = _strict_json(self.context)
        object.__setattr__(self,"weights",MappingProxyType(weights))
        object.__setattr__(self,"prediction",prediction)
        object.__setattr__(self,"reference",json.loads(reference))
        object.__setattr__(self,"context",json.loads(context))
        object.__setattr__(self,"_reference_signature",reference)
        object.__setattr__(self,"_context_signature",context)
        if self.expected_singletons is not None:
            if self.semantics != "signed" or set(self.expected_singletons) != set(weights):
                raise ValueError("Singleton replay requires signed weights and matching keys")
            expected = {k:_finite(v,"claimed perturbed score") for k,v in self.expected_singletons.items()}
            if self.output_scale=="probability" and any(not 0<=v<=1 for v in expected.values()):
                raise ValueError("Claimed singleton probabilities out of range")
            object.__setattr__(self,"expected_singletons",MappingProxyType(expected))


@dataclass(frozen=True)
class AuditConfig:
    """Settings for :func:`audit_ranking`: how much to remove, how many random orders to compare, and the limits."""

    fractions: tuple[float,...] = (.1,.25,.5,.75,1.)
    random_trials: int = 8
    seed: int = 42
    max_components: int = 256
    max_evaluations: int = 512
    atol: float = 1e-6
    rtol: float = 1e-6
    insertion: bool = True

    def __post_init__(self):
        fractions = tuple(_finite(v,"fraction") for v in self.fractions)
        if not 1 <= len(fractions) <= 20 or any(not 0<v<=1 for v in fractions) or tuple(sorted(set(fractions))) != fractions:
            raise ValueError("Fractions must be strictly increasing in (0, 1], at most 20")
        object.__setattr__(self,"fractions",fractions)
        for name,lo,hi in (("random_trials",1,64),("seed",0,2**32-1),("max_components",1,4096),("max_evaluations",1,10000)):
            object.__setattr__(self,name,_integer(getattr(self,name),name,lo,hi))
        for name in ("atol","rtol"):
            value=_finite(getattr(self,name),name)
            if value<0: raise ValueError("Tolerances must be nonnegative")
            object.__setattr__(self,name,value)
        if type(self.insertion) is not bool: raise ValueError("insertion must be boolean")


def _metric(name, value, **details):
    return Metric(name,_finite(value,name),"measured",details)


def _missing(name,reason,*,status="unavailable",**details):
    return Metric(name,None,status,{"reason":reason,**details})


def _rank_values(case):
    return {k:abs(v) if case.semantics=="signed" else v for k,v in case.weights.items()}


def _rank_order(case):
    values=_rank_values(case)
    return sorted(values,key=lambda k:(-values[k],k))


def _metadata(case):
    return {"schema_version":"1.0","modality":case.modality,"output_scale":case.output_scale,
            "semantics":case.semantics,"reference":json.loads(case._reference_signature),
            "context":json.loads(case._context_signature),"component_count":len(case.weights)}


_WARNINGS=(
    "Intervention diagnostics depend on model, reference, component granularity and input validity; they are not causal evidence.",
    "Output units are not interchangeable. Random controls are finite seeded samples, not statistical significance tests.",
    "A replay match verifies consistency, not independent correctness. No universal trust score is calculated.",
)


def _eligible(case,keys):
    result=case.admissible(keys)
    if not isinstance(result,(bool,np.bool_)):
        raise ValueError("admissible must return a boolean")
    return bool(result)


def _close(a,b,config):
    return math.isclose(a,b,abs_tol=config.atol,rel_tol=config.rtol)


def audit_ranking(case: RankingCase, *, config=AuditConfig()) -> AssuranceReport:
    """Test whether the parts ranked first matter more to the model than random ones.

    Each intervention is a fresh joint perturbation (not summed singleton
    effects). Use identical component-count checkpoints for all orders.
    Missing admissible checkpoints and invalid full reference are explicit.
    """
    if not isinstance(case,RankingCase) or not isinstance(config,AuditConfig):
        raise TypeError("Expected RankingCase and AuditConfig")
    n=len(case.weights)
    if n>config.max_components: raise ValueError("Audit component budget exceeded")
    keys=frozenset(case.weights)
    if not _eligible(case,frozenset()): raise ValueError("Original input not admissible")
    order=_rank_order(case)
    steps=sorted({math.ceil(n*f) for f in config.fractions})
    rng=np.random.default_rng(config.seed)
    canonical=sorted(keys)
    random_orders=[[canonical[int(i)] for i in rng.permutation(n)] for _ in range(config.random_trials)]
    orders=[order]+random_orders
    def intervention(o,k,restore):
        subset=frozenset(o[:k])
        return keys-subset if restore else subset
    def matched(restore):
        return [k for k in steps if all(_eligible(case,intervention(o,k,restore)) for o in orders)]
    valid_d=matched(False)
    full_ok=config.insertion and _eligible(case,keys)
    valid_i=matched(True) if full_ok else []
    singleton_keys=[k for k in sorted(keys) if _eligible(case,frozenset([k]))] if case.expected_singletons is not None else []
    estimate=1+(n if case.expected_singletons is not None and len(singleton_keys)==n else 0)+len(orders)*(len(valid_d)+len(valid_i))+int(bool(valid_i))
    if estimate>config.max_evaluations:
        raise ValueError(f"Audit evaluation budget exceeded ({estimate} > {config.max_evaluations})")
    calls=0
    def evaluate(removed):
        nonlocal calls
        calls+=1
        value=_finite(case.score_removed(removed),"intervened model score")
        if case.output_scale=="probability" and not 0<=value<=1:
            raise ValueError("Intervened probability out of range")
        return value
    original=evaluate(frozenset())
    err=abs(_score_delta(original,case.prediction))
    metrics={"prediction_replay_error":_metric("prediction_replay_error",err,within_tolerance=_close(original,case.prediction,config),
             observed=original,claimed=case.prediction,atol=config.atol,rtol=config.rtol,units=case.output_scale)}
    if case.expected_singletons is None:
        metrics["singleton_replay_error"]=_missing("singleton_replay_error","Method does not claim singleton score deltas",status="not_applicable")
    elif len(singleton_keys)!=n:
        metrics["singleton_replay_error"]=_missing("singleton_replay_error","Some claimed singleton interventions are inadmissible",
                                                    admissible_count=len(singleton_keys))
        # Do not execute a partial replay or imply complete coverage.
    else:
        errors=[]; consistent=[]
        for k in singleton_keys:
            actual=evaluate(frozenset([k]))
            delta=_score_delta(original,actual)
            claimed=case.expected_singletons[k]
            internal=_score_delta(case.prediction,claimed)
            errors.extend([abs(_score_delta(actual,claimed)),abs(_score_delta(delta,case.weights[k])),abs(_score_delta(internal,case.weights[k]))])
            consistent.extend([_close(actual,claimed,config),_close(delta,case.weights[k],config),_close(internal,case.weights[k],config)])
        metrics["singleton_replay_error"]=_metric("singleton_replay_error",max(errors),within_tolerance=all(consistent),
                                                     checked=n,atol=config.atol,rtol=config.rtol,units=case.output_scale)
    rank_values=_rank_values(case)
    metrics["distinct_rank_levels"]=_metric("distinct_rank_levels",len(set(rank_values.values())),
                                              total=n,nonzero=sum(v!=0 for v in rank_values.values()),
                                              ties="lexicographic component key for intervention ranking")
    def curve(checkpoints,*,restore=False):
        if not checkpoints: return None
        anchor=evaluate(keys) if restore else original
        ranked=[]; random=[]; signed=[]
        for k in checkpoints:
            scores=[evaluate(intervention(o,k,restore)) for o in orders]
            signed.append(_score_delta(scores[0],anchor) if restore else _score_delta(original,scores[0]))
            if restore:
                initial=abs(_score_delta(original,anchor))
                effects=[_score_delta(initial,abs(_score_delta(original,s))) for s in scores]
            elif case.semantics=="positive":
                effects=[_score_delta(original,s) for s in scores]
            else:
                effects=[abs(_score_delta(original,s)) for s in scores]
            ranked.append(effects[0]); random.append(effects[1:])
        random_means=[_mean(row) for row in random]
        # Every repetition contributes one trajectory; no independence claim.
        per_trial=[_mean([row[j] for row in random]) for j in range(config.random_trials)]
        ranked_mean=_mean(ranked); random_mean=_mean(per_trial)
        gap=_score_delta(ranked_mean,random_mean)
        return {"ranked_mean":ranked_mean,"random_mean":random_mean,"advantage":gap,
                "checkpoints":list(checkpoints),"fraction_components":[k/n for k in checkpoints],
                "ranked":ranked,"random_mean_curve":random_means,
                "random_trial_means":per_trial,"random_min":min(per_trial),"random_max":max(per_trial),
                "ranked_signed_change":signed,"anchor_score":anchor,"units":case.output_scale}
    for prefix,sets,restore in (("deletion",valid_d,False),("insertion",valid_i,True)):
        result=curve(sets,restore=restore)
        metric_name=f"{prefix}_advantage"
        if result is None:
            reason=("Insertion disabled by configuration" if restore and not config.insertion else
                    "Full reference is inadmissible" if restore and not full_ok else "No shared admissible checkpoints")
            metrics[metric_name]=_missing(metric_name,reason,status="not_applicable" if restore and not config.insertion else "unavailable")
        else:
            metric_details={**result,"requested_checkpoints":steps,"excluded_checkpoints":sorted(set(steps)-set(sets)),
                            "measure":"reduction in absolute original-score error from full reference" if restore else
                                      "signed target drop" if case.semantics=="positive" else "absolute target change"}
            metrics[metric_name]=_metric(metric_name,result["advantage"],**metric_details)
    warnings=list(_WARNINGS)
    if len(set(rank_values.values()))==1:
        warnings.append("All rank levels are tied: ordering is arbitrary; a favorable curve does not establish discriminative explanation quality.")
    if not metrics["prediction_replay_error"].details["within_tolerance"]:
        warnings.append("Claimed prediction differs from current model output; do not treat this ranking as verified.")
    if metrics["singleton_replay_error"].status=="measured" and not metrics["singleton_replay_error"].details["within_tolerance"]:
        warnings.append("Claimed singleton effects/perturbed scores failed replay consistency.")
    if len(valid_d)<len(steps) or (config.insertion and len(valid_i)<len(steps)):
        warnings.append("Some joint interventions were inadmissible; metrics use only matched admissible checkpoints.")
    metadata={**_metadata(case),"kind":"ranking_audit","original_score":original,"rank_order":order,
              "seed":config.seed,"random_trials":config.random_trials,"evaluations":calls,
              "evaluation_budget":config.max_evaluations,"evaluation_preflight_upper_bound":estimate}
    return AssuranceReport(case.target,case.method,metrics,tuple(warnings),metadata)


def _fractional_top(values,k):
    threshold=sorted(values.values(),reverse=True)[k-1]
    above=sum(v>threshold for v in values.values())
    ties=sum(v==threshold for v in values.values())
    return {key:1. if v>threshold else (k-above)/ties if v==threshold else 0. for key,v in values.items()}


def _average_ranks(values):
    order=sorted(range(len(values)),key=lambda i:values[i])
    ranks=[0.]*len(values); i=0
    while i<len(order):
        j=i+1
        while j<len(order) and values[order[j]]==values[order[i]]: j+=1
        for index in order[i:j]: ranks[index]=(i+j-1)/2
        i=j
    return ranks


def _cosine(a,b):
    sa=max(map(abs,a)); sb=max(map(abs,b))
    if not sa or not sb: return None
    aa=[x/sa for x in a]; bb=[x/sb for x in b]
    return float(np.clip(math.fsum(x*y for x,y in zip(aa,bb))/
                         math.sqrt(math.fsum(x*x for x in aa)*math.fsum(y*y for y in bb)),-1.,1.))


def compare_rankings(original: RankingCase, variants: Iterable[RankingCase], *, top_k=3,
                     max_prediction_shift=0.05, mode="perturbation", atol=1e-6, rtol=1e-6) -> AssuranceReport:
    """Compare repeated or slightly changed runs of one method.

    Stability is conditional on chosen prediction-shift tolerance; all shifts
    and excluded samples are reported. Repeat mode evaluates all runs.
    """
    if not isinstance(original,RankingCase): raise TypeError("Expected RankingCase")
    if mode not in ("perturbation","repeat"): raise ValueError("Unknown comparison mode")
    k=_integer(top_k,"top_k",1,len(original.weights))
    limit=_finite(max_prediction_shift,"max_prediction_shift")
    atol=_finite(atol,"atol"); rtol=_finite(rtol,"rtol")
    if min(limit,atol,rtol)<0: raise ValueError("Tolerances must be nonnegative")
    keys=sorted(original.weights); a=[original.weights[x] for x in keys]
    ar=_rank_values(original); top=_fractional_top(ar,k)
    records=[]
    for variant in variants:
        if len(records)>=100: raise ValueError("Comparison case budget exceeded")
        if not isinstance(variant,RankingCase): raise TypeError("Expected RankingCase variant")
        if ((variant.modality,variant.method,variant.target,variant.output_scale,variant.semantics,variant._reference_signature,variant._context_signature)
            !=(original.modality,original.method,original.target,original.output_scale,original.semantics,original._reference_signature,original._context_signature)
            or set(variant.weights)!=set(keys)):
            raise ValueError("Comparison requires aligned component keys and matching method, target, scale, semantics, reference and context")
        b=[variant.weights[x] for x in keys]; br=_rank_values(variant); other=_fractional_top(br,k)
        shift=abs(_score_delta(variant.prediction,original.prediction))
        ranks_a=_average_ranks([ar[x] for x in keys]); ranks_b=_average_ranks([br[x] for x in keys])
        ma,mb=_mean(ranks_a),_mean(ranks_b)
        ra=[v-ma for v in ranks_a]; rb=[v-mb for v in ranks_b]
        records.append({"prediction_shift":shift,"eligible":mode=="repeat" or shift<=limit,
                        "cosine":_cosine(a,b),"spearman":_cosine(ra,rb),
                        "top_k_overlap":math.fsum(min(top[x],other[x]) for x in keys)/k,
                        "max_weight_change":max(abs(_score_delta(x,y)) for x,y in zip(a,b)),
                        "weights_within_tolerance":all(math.isclose(x,y,abs_tol=atol,rel_tol=rtol) for x,y in zip(a,b)),
                        "prediction_within_tolerance":math.isclose(variant.prediction,original.prediction,abs_tol=atol,rel_tol=rtol)})
    if not records: raise ValueError("At least one comparison is required")
    selected=[r for r in records if r["eligible"]]
    metrics={"max_prediction_shift":_metric("max_prediction_shift",max(r["prediction_shift"] for r in records)),
             "eligible_fraction":_metric("eligible_fraction",len(selected)/len(records),eligible=len(selected),total=len(records))}
    for field in ("cosine","spearman","top_k_overlap"):
        valid=[r[field] for r in selected if r[field] is not None]
        name=field+"_stability"
        metrics[name]=(_metric(name,_mean(valid),observed=len(valid),eligible=len(selected),total=len(records))
                       if valid else _missing(name,"No eligible nondegenerate comparisons",eligible=len(selected),total=len(records)))
    metrics["max_weight_change"] = (_metric("max_weight_change",max(r["max_weight_change"] for r in selected),
            all_weights_within_tolerance=all(r["weights_within_tolerance"] for r in selected),
            all_predictions_within_tolerance=all(r["prediction_within_tolerance"] for r in selected))
            if selected else _missing("max_weight_change","No eligible comparisons"))
    warnings=(*_WARNINGS,"Caller must establish semantic alignment and perturbation validity; matching keys alone do not prove it.",
              "Flat or zero vectors may have undefined cosine/Spearman; top-k ties use fractional membership.")
    return AssuranceReport(original.target,original.method,metrics,warnings,
        {**_metadata(original),"kind":"ranking_comparison","mode":mode,"top_k":k,"prediction_shift_limit":limit,
         "atol":atol,"rtol":rtol,"comparisons":records})


def evaluate_support(case: RankingCase, relevant: Iterable[str], *, top_k: int) -> AssuranceReport:
    """Compare the top parts with parts you already know matter."""
    if not isinstance(case,RankingCase): raise TypeError("Expected RankingCase")
    k=_integer(top_k,"top_k",1,len(case.weights))
    truth=set(relevant)
    if not truth or not truth<=set(case.weights): raise ValueError("Known support must be a nonempty subset of component keys")
    top=_fractional_top(_rank_values(case),k)
    hits=math.fsum(top[x] for x in truth)
    p=hits/k; r=hits/len(truth)
    metrics={"precision_at_k":_metric("precision_at_k",p),"recall_at_k":_metric("recall_at_k",r),
             "f1_at_k":_metric("f1_at_k",2*p*r/(p+r) if p+r else 0.),
             "random_precision_expectation":_metric("random_precision_expectation",len(truth)/len(case.weights))}
    return AssuranceReport(case.target,case.method,metrics,(*_WARNINGS,"Support labels are supplied by the caller; they are not discovered causal truth."),
                           {**_metadata(case),"kind":"known_support","top_k":k,"support_size":len(truth),"fractional_hits":hits})


@dataclass(frozen=True)
class MetricRule:
    """One rule for a measurement, such as at least 0.8. ``operator`` is ``">="`` or ``"<="``."""

    metric: str
    operator: str
    threshold: float

    def __post_init__(self):
        if not isinstance(self.metric,str) or not self.metric or self.operator not in (">=","<="):
            raise ValueError("Rule requires metric and >= or <=")
        object.__setattr__(self,"threshold",_finite(self.threshold,"threshold"))


def evaluate_rules(report: AssuranceReport, rules: Iterable[MetricRule]) -> dict:
    """Check a report against your own limits. A missing measurement blocks approval."""
    if not isinstance(report,AssuranceReport): raise TypeError("Expected AssuranceReport")
    results=[]
    for rule in rules:
        if len(results)>=100: raise ValueError("Rule budget exceeded")
        if not isinstance(rule,MetricRule): raise TypeError("Expected MetricRule")
        metric=report.metrics.get(rule.metric)
        if metric is None or metric.status!="measured" or metric.value is None:
            state="blocked"; value=None
        else:
            value=_finite(metric.value,"measured metric")
            state="pass" if (value>=rule.threshold if rule.operator==">=" else value<=rule.threshold) else "fail"
        results.append({"metric":rule.metric,"operator":rule.operator,"threshold":rule.threshold,"value":value,"status":state})
    if not results: raise ValueError("At least one explicit rule is required")
    status="fail" if any(r["status"]=="fail" for r in results) else "blocked" if any(r["status"]=="blocked" for r in results) else "pass"
    return {"schema_version":"1.0","status":status,"rules":results,
            "report_sha256":hashlib.sha256(_strict_json(report.to_dict()).encode()).hexdigest(),
            "interpretation":"Application-defined evidence decision only; not model or explanation certification."}


def compare_methods(left: RankingCase,right: RankingCase,*,top_k=3) -> AssuranceReport:
    """Compare the order two methods put the same parts in."""
    if not isinstance(left,RankingCase) or not isinstance(right,RankingCase):
        raise TypeError("Expected RankingCase objects")
    if left.method==right.method:
        raise ValueError("Different methods are required; use compare_rankings for reruns")
    if ((left.modality,left.target,left.output_scale,left.semantics,left._reference_signature,left._context_signature)
        !=(right.modality,right.target,right.output_scale,right.semantics,right._reference_signature,right._context_signature)
        or set(left.weights)!=set(right.weights)):
        raise ValueError("Method agreement requires aligned component keys, target, scale, semantics, reference and context")
    keys=sorted(left.weights); k=_integer(top_k,"top_k",1,len(keys))
    a,b=_rank_values(left),_rank_values(right)
    ra,rb=_average_ranks([a[x] for x in keys]),_average_ranks([b[x] for x in keys])
    ma,mb=_mean(ra),_mean(rb)
    rho=_cosine([v-ma for v in ra],[v-mb for v in rb])
    ta,tb=_fractional_top(a,k),_fractional_top(b,k)
    metrics={
        "spearman_agreement":_metric("spearman_agreement",rho) if rho is not None else _missing("spearman_agreement","Flat ranking"),
        "top_k_agreement":_metric("top_k_agreement",math.fsum(min(ta[x],tb[x]) for x in keys)/k),
        "prediction_difference":_metric("prediction_difference",abs(_score_delta(left.prediction,right.prediction)),units=left.output_scale),
    }
    return AssuranceReport(left.target,f"{left.method} vs {right.method}",metrics,
        (*_WARNINGS,"Rank agreement is not proof of correctness; methods may share failure modes and different attribution scales."),
        {**_metadata(left),"kind":"method_agreement","left_method":left.method,"right_method":right.method,"top_k":k})
