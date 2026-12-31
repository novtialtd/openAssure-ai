"""Sensitivity to node-feature masking and edge removal on simple NetworkX graphs."""
from __future__ import annotations
from copy import deepcopy
import json
import networkx as nx
import numpy as np
from .structured import (OutputSpec, ExplanationBudget, ComponentEffect, StructuredExplanation,
                         _score_delta, _checked_scorer)
from .text import _target


def _validate_graph(graph):
    if not isinstance(graph, nx.Graph) or graph.is_multigraph() or not len(graph):
        raise ValueError("Expected nonempty simple NetworkX Graph or DiGraph")
    if len(graph) > 10000 or graph.number_of_edges() > 50000:
        raise ValueError("Graph exceeds node or edge budget")
    if any(type(node) not in (str, int) for node in graph):
        raise ValueError("Node identifiers must be strings or integers")


def _key(kind, *ids):
    return kind + ":" + json.dumps(ids, separators=(",", ":"), ensure_ascii=True)


def _node_array(value):
    a = np.asarray(value)
    if a.dtype.kind not in "fiu" or a.ndim > 1 or a.size < 1 or a.size > 4096:
        raise ValueError("Node feature must be a finite numeric scalar or vector")
    a = np.array(a, dtype=np.float64, copy=True)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite node feature")
    return a


def explain_graph(predict, graph, *, target, outputs=OutputSpec(), target_node=None,
                  node_attribute=None, node_reference=0., nodes=None, edges=None,
                  explain_edges=True, budget=ExplanationBudget()):
    """Replace one node's values, or remove one link, at a time and measure how the score changes.

    Each call returns shape (1, outputs). Nodes remain present; their selected
    attribute is replaced. Edge perturbation deletes exactly one edge.
    """
    _validate_graph(graph)
    if not callable(predict):
        raise TypeError("predict must be callable")
    if target_node is not None and (type(target_node) not in (str,int) or target_node not in graph):
        raise ValueError("Unknown target node")
    if node_attribute is not None and (not isinstance(node_attribute, str) or not node_attribute):
        raise ValueError("node_attribute must be a nonempty string")
    if nodes is not None and node_attribute is None:
        raise ValueError("node_attribute is required to mask nodes")
    if type(explain_edges) is not bool or (not explain_edges and edges is not None):
        raise ValueError("Invalid edge selection")
    operations, seen = [], set()
    def add(op, key):
        if key in seen:
            raise ValueError("Duplicate graph component")
        seen.add(key)
        operations.append((op,key))
        if len(operations) > budget.max_components:
            raise ValueError("Graph component budget exceeded")
    ref = _node_array(node_reference) if node_attribute is not None else None
    selected_nodes = (graph.nodes if nodes is None else nodes) if node_attribute else ()
    for node in selected_nodes:
        if type(node) not in (str,int) or node not in graph or node_attribute not in graph.nodes[node]:
            raise ValueError("Unknown node or missing node feature")
        original = _node_array(graph.nodes[node][node_attribute])
        if ref.shape not in ((), original.shape):
            raise ValueError("Node reference must be scalar or match feature shape")
        replacement = np.full(original.shape, float(ref)) if ref.ndim == 0 else ref.copy()
        replacement = float(replacement) if replacement.ndim == 0 else replacement
        add(("node", node, replacement), _key("node", node))
    selected_edges = (graph.edges if edges is None else edges) if explain_edges else ()
    for u,v in selected_edges:
        if type(u) not in (str,int) or type(v) not in (str,int) or not graph.has_edge(u,v):
            raise ValueError("Unknown graph edge")
        ids = (u,v) if graph.is_directed() else tuple(sorted((u,v), key=lambda n: (type(n).__name__, n)))
        add(("edge", u,v), _key("edge", *ids))
    budget.check(len(operations))
    select = _checked_scorer(outputs, target)
    def evaluate(g):
        result = predict(g) if target_node is None else predict(g,target_node)
        return float(select(result, 1)[0])
    original = evaluate(deepcopy(graph))
    components = []
    for op,key in operations:
        g = deepcopy(graph)
        if op[0] == "node":
            _, node, replacement = op
            g.nodes[node][node_attribute] = deepcopy(replacement)
            label = f"node {node!r}"
        else:
            _,u,v = op
            g.remove_edge(u,v)
            label = f"edge {u!r} {'→' if graph.is_directed() else '—'} {v!r}"
        perturbed = evaluate(g)
        components.append(ComponentEffect(key,label,op[0],perturbed,_score_delta(original,perturbed)))
    return StructuredExplanation("graph", "graph_occlusion", _target(target), outputs.scale, original,
                                 tuple(components), {"node_attribute": node_attribute,
                                 "node_reference": None if ref is None else ref.tolist(),
                                 "edges": "delete" if explain_edges else "unchanged"},
                                 {"scope": "graph" if target_node is None else "node", "target_node": target_node,
                                  "node_count": len(graph), "edge_count": graph.number_of_edges(),
                                  "directed": graph.is_directed(), "model_rows": len(operations)+1})
