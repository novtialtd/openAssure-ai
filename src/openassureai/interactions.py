"""Unique-pair interaction networks; diagonal effects are not graph edges."""
from itertools import combinations
import numpy as np
import networkx as nx

from .tables import MAX_BACKGROUND, pick_background


def unique_pairs(matrix, features, symmetric=True, threshold=0.0):
    """List each pair in an interaction matrix once, with its strength."""
    if len(set(features))!=len(features):
        raise ValueError("Duplicate interaction labels")
    if isinstance(threshold,(bool,np.bool_)) or not np.isfinite(threshold) or threshold<0:
        raise ValueError("Expected a nonnegative finite threshold")
    a = np.asarray(matrix, dtype=float)
    if a.shape != (len(features), len(features)) or not np.isfinite(a).all():
        raise ValueError("Expected finite square interaction matrix")
    return sorted([{"left": features[i], "right": features[j], "strength": float(a[i,j]+a[j,i] if symmetric else a[i,j]), "absolute_strength": float(abs(a[i,j]+a[j,i] if symmetric else a[i,j]))} for i,j in combinations(range(len(features)),2) if abs(a[i,j]+a[j,i] if symmetric else a[i,j]) > threshold], key=lambda x: -x["absolute_strength"])


def interaction_graph(pairs, features=(), seed=42):
    """Build a graph from interaction pairs. Returns the graph and its groups of related columns."""
    graph = nx.Graph()
    graph.add_nodes_from(features)
    for p in pairs:
        if p["left"] == p["right"]:
            raise ValueError("Self-interactions are not unique pairs")
        graph.add_edge(p["left"], p["right"], weight=abs(p["strength"]), signed_weight=p["strength"])
    if graph.number_of_edges():
        communities = nx.community.louvain_communities(graph, weight="weight", seed=seed)
    else:
        communities = [{n} for n in graph.nodes]
    return graph, [sorted(c) for c in communities]


def pairwise_permutation_interactions(adapter, background, observation, target, reference=None):
    """How much more two columns move the chance together than apart, compared with one reference row.

    Not SHAP interaction values; the decomposition is explicitly a reference-based
    finite difference and depends on the chosen reference row.
    """
    from .core import frame, score
    from .tables import align, set_column
    x = frame(observation)
    bg = frame(background)
    if len(x) != 1 or list(x.columns) != list(bg.columns):
        raise ValueError("One observation and matching reference schema required")
    ref = frame(reference) if reference is not None else bg.iloc[[0]].copy()
    if len(ref) != 1 or list(ref.columns) != list(x.columns):
        raise ValueError("Reference must be one row")
    bg, x, ref = align(bg, bg, x, ref)
    def value(changes):
        z = ref.copy()
        for col in changes:
            set_column(z, col, x[col].iloc[0])
        return float(score(adapter, z, target)[0])
    base = value([])
    single = {k: value([k]) for k in x.columns}
    m = np.zeros((len(x.columns), len(x.columns)))
    for i,j in combinations(range(len(x.columns)),2):
        a,b = x.columns[i], x.columns[j]
        effect = value([a,b]) - single[a] - single[b] + base
        m[i,j] = m[j,i] = effect / 2
    return m


def shap_interactions(adapter, background, observation, target, max_features=10, max_background=MAX_BACKGROUND):
    """How each pair of columns worked together in one prediction, worked out exactly.

    Uses SHAP's exact permutation game and pairwise interaction index.
    The matrix is symmetric: each off-diagonal stores half the pair effect.
    Diagonal stores the remaining main effect, and its sum plus the baseline
    reconstructs the target probability. Exponential complexity: bounded.

    A background with more than ``max_background`` rows is reduced to a random
    sample of it, the same one each time.
    """
    from itertools import combinations
    from math import factorial
    from .core import frame, score
    from .tables import align, set_column
    x, bg = frame(observation), frame(background)
    if len(x) != 1 or bg.empty or list(x.columns) != list(bg.columns):
        raise ValueError("One observation and matching nonempty background required")
    n = len(x.columns)
    if n > max_features or n > 12 or max_background < 1:
        raise ValueError("Exact interactions exceed configured feature/background budget")
    bg = pick_background(bg, max_background)
    bg, x = align(bg, bg, x)
    # Coalition worth: expectation of model output after replacing columns.
    values = {}
    for mask in range(1 << n):
        batch = bg.copy()
        for i, col in enumerate(x.columns):
            if mask & (1 << i):
                set_column(batch, col, x.iloc[0, i])
        values[mask] = float(np.mean(score(adapter, batch, target)))
    mat = np.zeros((n, n), dtype=float)
    for i, j in combinations(range(n), 2):
        effect = 0.0
        for mask in range(1 << n):
            if mask & (1 << i) or mask & (1 << j):
                continue
            k = mask.bit_count()
            w = factorial(k) * factorial(n-k-2) / (2 * factorial(n-1))
            effect += w * (values[mask | (1 << i) | (1 << j)] - values[mask | (1 << i)] - values[mask | (1 << j)] + values[mask])
        mat[i, j] = mat[j, i] = effect
    for i in range(n):
        phi = 0.0
        for mask in range(1 << n):
            if mask & (1 << i):
                continue
            k = mask.bit_count()
            phi += factorial(k) * factorial(n-k-1) / factorial(n) * (values[mask | (1 << i)] - values[mask])
        mat[i, i] = phi - sum(mat[i, j] for j in range(n) if j != i)
    return mat, values[0]
