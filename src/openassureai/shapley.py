"""Exact Shapley values, worked out in batches."""
from __future__ import annotations

from math import factorial
from time import perf_counter

import numpy as np

from .core import Attribution, frame, score
from .tables import MAX_BACKGROUND, Codes, align, category_columns, check_numbers, pick_background

MAX_EXACT_FEATURES = 12
_BATCH_ROWS = 20000


class TooSlow(RuntimeError):
    """The first batch showed that the calculation would pass its time limit."""


def exact_shapley(adapter, background, observation, target, *, max_background=MAX_BACKGROUND, max_seconds=None):
    """Explain one row by trying every combination of columns, for up to 12 columns.

    Every combination of details is scored against up to ``max_background`` past
    cases (at most 200). Larger backgrounds are sampled deterministically.
    The model scores ``background_rows * 2**columns`` rows. With ``max_seconds``, raises ``TooSlow``
    when the first batches show it would take longer.
    """
    bg, x = frame(background), frame(observation)
    if len(x) != 1 or bg.empty or list(x.columns) != list(bg.columns):
        raise ValueError("One observation and matching nonempty background required")
    n = bg.shape[1]
    if not 1 <= n <= MAX_EXACT_FEATURES:
        raise ValueError(f"Exact Shapley values take 1 to {MAX_EXACT_FEATURES} columns; use SHAP for more")
    if not 1 <= max_background <= MAX_BACKGROUND:
        raise ValueError(f"max_background must be between 1 and {MAX_BACKGROUND}")
    given = len(bg)
    bg = pick_background(bg, max_background)
    bg, x = align(bg, bg, x)
    words = category_columns(bg, x)
    check_numbers(bg, words)
    check_numbers(x, words)
    codes = Codes(bg, x)
    rows, one = codes.encode(bg).to_numpy(dtype=float), codes.encode(x).to_numpy(dtype=float)[0]
    total = 1 << n
    taken = ((np.arange(total)[:, None] >> np.arange(n)) & 1).astype(bool)
    worth = np.empty(total)
    step = max(1, _BATCH_ROWS // len(rows))
    started = perf_counter()
    for start in range(0, total, step):
        mask = taken[start:start + step]
        batch = np.where(mask[:, None, :], one, rows[None]).reshape(-1, n)
        worth[start:start + step] = score(adapter, codes.decode(batch), target).reshape(len(mask), -1).mean(axis=1)
        done = start + len(mask)
        if max_seconds is not None and done < total and (perf_counter() - started) / done * total > max_seconds:
            raise TooSlow("Exact Shapley values would take too long for this model")
    size = taken.sum(axis=1)
    weight = np.array([factorial(k) * factorial(n - k - 1) / factorial(n) for k in range(n)])
    values = {}
    for j, name in enumerate(bg.columns):
        without = np.flatnonzero(~taken[:, j])
        values[name] = float((weight[size[without]] * (worth[without | (1 << j)] - worth[without])).sum())
    prediction, baseline = float(worth[-1]), float(worth[0])
    return Attribution("exact_shapley", target, values, prediction, baseline,
                       metadata={"scale": "probability", "background_rows": len(bg), "background_given": given,
                                 "additivity_residual": prediction - baseline - sum(values.values())})
