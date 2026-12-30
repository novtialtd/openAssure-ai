from .core import SklearnAdapter, TorchAdapter, Attribution, shap_explain, lime_explain, global_importance, narrative, score
from .interactions import unique_pairs, interaction_graph, pairwise_permutation_interactions, shap_interactions
from .counterfactual import DomainConstraints, CounterfactualResult, search_counterfactual
__all__ = ["SklearnAdapter", "TorchAdapter", "Attribution", "shap_explain", "lime_explain", "global_importance", "narrative", "score", "unique_pairs", "interaction_graph", "pairwise_permutation_interactions", "shap_interactions", "DomainConstraints", "CounterfactualResult", "search_counterfactual"]
from .assurance import Metric, AssuranceReport, completeness, surrogate_fidelity, deletion_faithfulness, stability, reproducibility, assess
__all__ += ["Metric", "AssuranceReport", "completeness", "surrogate_fidelity", "deletion_faithfulness", "stability", "reproducibility", "assess"]
from .optimization import Alternative, OptimizationResult, optimize_counterfactuals
__all__ += ["Alternative", "OptimizationResult", "optimize_counterfactuals"]

from .reports import ExplanationReport, build_report
__all__ += ["ExplanationReport", "build_report"]

from .domains import (FeatureSemantics, Interpretation, DomainPlugin, ConfigurableDomain,
                      DomainRegistry, fraud_domain, insurance_domain, interpret)
__all__ += ["FeatureSemantics", "Interpretation", "DomainPlugin", "ConfigurableDomain",
            "DomainRegistry", "fraud_domain", "insurance_domain", "interpret"]
from .regression import (RegressionAdapter, TorchRegressionAdapter, ForecastAdapter,
                         RegressionAttribution, predict_value, explain_regression, shap_regression, make_lagged_supervised)
__all__ += ['RegressionAdapter', 'TorchRegressionAdapter', 'ForecastAdapter',
            'RegressionAttribution', 'predict_value', 'explain_regression', 'shap_regression', 'make_lagged_supervised']

from .structured import OutputSpec, ExplanationBudget, ComponentEffect, StructuredExplanation, aggregate_structured
from .text import explain_text
from .vision import explain_image, image_heatmap
from .graph import explain_graph
from .torch_structured import TorchTextAdapter, TorchVisionAdapter, TorchGraphAdapter, GradCAMResult, grad_cam
from .structured_reports import structured_report_json, render_structured_html

__all__ += ["OutputSpec", "ExplanationBudget", "ComponentEffect", "StructuredExplanation", "aggregate_structured",
            "explain_text", "explain_image", "image_heatmap", "explain_graph",
            "TorchTextAdapter", "TorchVisionAdapter", "TorchGraphAdapter", "GradCAMResult", "grad_cam",
            "structured_report_json", "render_structured_html"]

from .ranking_assurance import (RankingCase, AuditConfig, audit_ranking, compare_rankings,
                                evaluate_support, MetricRule, evaluate_rules)
from .assurance_cases import (text_ranking_case, image_ranking_case, gradcam_ranking_case,
                              graph_ranking_case, tabular_ranking_case)
__all__ += ["RankingCase","AuditConfig","audit_ranking","compare_rankings","evaluate_support",
            "MetricRule","evaluate_rules","text_ranking_case","image_ranking_case",
            "gradcam_ranking_case","graph_ranking_case","tabular_ranking_case"]
from .benchmark_reports import BenchmarkEntry, summarize_benchmark, benchmark_report_json, render_benchmark_html
__all__ += ["BenchmarkEntry","summarize_benchmark","benchmark_report_json","render_benchmark_html"]
from .ranking_assurance import compare_methods
__all__ += ["compare_methods"]

from .monitoring import (MonitoringContract, MonitoringWindow, MonitoringPolicy, Observation,
                         ObservedMetric, capture_observation, compare_windows, evaluate_monitoring_policy)
from .monitor_store import MonitorStore, LedgerHead, ReviewResult, IntegrityError
__all__ += ["MonitoringContract", "MonitoringWindow", "MonitoringPolicy", "Observation",
            "ObservedMetric", "capture_observation", "compare_windows", "evaluate_monitoring_policy",
            "MonitorStore", "LedgerHead", "ReviewResult", "IntegrityError"]
from .monitoring_reports import monitoring_report_json, render_monitoring_html
__all__ += ["monitoring_report_json", "render_monitoring_html"]
from .case import Case, explore
from .overview import Overview, explore_all
from .gradients import TorchTableAdapter, integrated_gradients
from .shapley import exact_shapley
from .text_case import TextCase, explore_text
from .views import View
__all__ += ["Case", "explore", "Overview", "explore_all", "TorchTableAdapter", "integrated_gradients", "exact_shapley", "TextCase", "explore_text", "View"]
