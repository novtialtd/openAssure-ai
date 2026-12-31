Python API
==========

Most people need only the first two tables. Click a name to see its options.

.. currentmodule:: openassureai

Set up
------

.. autosummary::
   :toctree: pythonapi/

   explore
   explore_text
   explore_all

Results
-------

``explore`` gives a ``Case``, ``explore_text`` a ``TextCase`` and ``explore_all`` an ``Overview``.
Each question you ask them gives a ``View``.

.. autosummary::
   :toctree: pythonapi/

   Case
   TextCase
   Overview
   View

Wrap a model
------------

``explore`` does this for you. The functions below need it.

.. autosummary::
   :toctree: pythonapi/

   SklearnAdapter
   TorchTableAdapter
   TorchAdapter
   RegressionAdapter
   TorchRegressionAdapter
   ForecastAdapter
   TorchTextAdapter
   TorchVisionAdapter
   TorchGraphAdapter

Explain one prediction
----------------------

.. autosummary::
   :toctree: pythonapi/

   shap_explain
   exact_shapley
   lime_explain
   integrated_gradients
   explain_regression
   shap_regression
   Attribution
   RegressionAttribution
   narrative
   score
   predict_value
   make_lagged_supervised

Explain a whole model
---------------------

.. autosummary::
   :toctree: pythonapi/

   global_importance
   pairwise_permutation_interactions
   shap_interactions
   unique_pairs
   interaction_graph

Text, images and graphs
-----------------------

.. autosummary::
   :toctree: pythonapi/

   explain_text
   explain_image
   image_heatmap
   grad_cam
   explain_graph
   OutputSpec
   ExplanationBudget
   StructuredExplanation
   ComponentEffect
   GradCAMResult
   aggregate_structured
   structured_report_json
   render_structured_html

Search for alternatives
-----------------------

.. autosummary::
   :toctree: pythonapi/

   optimize_counterfactuals
   DomainConstraints
   OptimizationResult
   Alternative
   search_counterfactual
   CounterfactualResult

Measure an explanation
----------------------

.. autosummary::
   :toctree: pythonapi/

   assess
   completeness
   surrogate_fidelity
   deletion_faithfulness
   stability
   reproducibility
   Metric
   AssuranceReport

Audit and compare methods
-------------------------

.. autosummary::
   :toctree: pythonapi/

   audit_ranking
   AuditConfig
   RankingCase
   tabular_ranking_case
   text_ranking_case
   image_ranking_case
   gradcam_ranking_case
   graph_ranking_case
   compare_rankings
   compare_methods
   evaluate_support
   MetricRule
   evaluate_rules
   BenchmarkEntry
   summarize_benchmark
   benchmark_report_json
   render_benchmark_html

Watch for changes over time
---------------------------

.. autosummary::
   :toctree: pythonapi/

   MonitoringContract
   MonitoringWindow
   MonitoringPolicy
   capture_observation
   compare_windows
   evaluate_monitoring_policy
   MonitorStore
   Observation
   ObservedMetric
   ReviewResult
   LedgerHead
   IntegrityError
   monitoring_report_json
   render_monitoring_html

Reports and wording
-------------------

.. autosummary::
   :toctree: pythonapi/

   build_report
   ExplanationReport
   interpret
   Interpretation
   ConfigurableDomain
   FeatureSemantics
   DomainPlugin
   DomainRegistry
   fraud_domain
   insurance_domain

Studio and signed evidence
--------------------------

.. autosummary::
   :toctree: pythonapi/

   binding.TabularBinding
   studio.serve_studio
   evidence.verify_bundle
