"""Word (category) columns and missing values, shared by the tabular explainers.

SHAP and LIME need numbers. ``Codes`` turns each word into a private code for
them and turns it back before the model is called, so the model always receives
its own column types. Tables that hold only numbers never go through here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_SCALARS = (str, int, float, bool)
MAX_BACKGROUND = 200
_PICK_SEED = 0


def pick_background(table, limit):
    """At most ``limit`` rows, chosen at random from the whole table, in their original order.

    The same table always gives the same rows. Taking the first rows instead would
    skew every explanation when the table is sorted.
    """
    if len(table) <= limit:
        return table
    chosen = np.random.default_rng(_PICK_SEED).choice(len(table), limit, replace=False)
    return table.iloc[np.sort(chosen)]


def is_missing(value) -> bool:
    return value is None or value is pd.NA or (isinstance(value, (float, np.floating)) and bool(np.isnan(value)))


def same(a, b) -> bool:
    """Equality in which two missing values are equal."""
    if is_missing(a) or is_missing(b):
        return is_missing(a) and is_missing(b)
    return bool(a == b)


def plain(value):
    """A JSON-safe cell: missing values become ``None``."""
    if is_missing(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def is_category(column: pd.Series) -> bool:
    dtype = column.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return True
    if pd.api.types.is_numeric_dtype(dtype):
        return False
    if isinstance(dtype, pd.StringDtype):
        return True
    if dtype == object:
        values = [v for v in column if not is_missing(v)]
        if any(not isinstance(v, (*_SCALARS, np.generic)) for v in values):
            raise ValueError(f"Column {column.name!r} holds values that are not words or numbers")
        return any(isinstance(v, str) for v in values)
    raise ValueError(f"Column {column.name!r} has type {dtype}; convert it to numbers or words first")


def category_columns(*tables) -> list:
    """Names of columns that hold words in any of the tables."""
    return [name for name in tables[0].columns if any(is_category(t[name]) for t in tables)]


def check_numbers(table, categories=(), *, allow_missing=True):
    """Reject infinite numbers, and missing ones when they are not allowed."""
    for name in table.columns:
        if name in categories:
            continue
        try:
            values = table[name].to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column {name!r} must contain numbers") from exc
        if np.isinf(values).any() or (not allow_missing and np.isnan(values).any()):
            raise ValueError(f"Column {name!r} must contain finite numbers")


def _convert(column, template):
    """Give a word column the template's type; reject words that type cannot hold."""
    dtype = template.dtype
    values = [plain(v) for v in column]
    if isinstance(dtype, pd.CategoricalDtype):
        known = {(type(plain(v)), plain(v)) for v in dtype.categories}
        if any(v is not None and (type(v), v) not in known for v in values):
            raise ValueError(f"Unknown category in column {column.name!r}")
    elif isinstance(dtype, pd.StringDtype) and any(v is not None and not isinstance(v, str) for v in values):
        raise ValueError(f"Column {column.name!r} must contain words")
    # Encoders treat None and NaN as different, so reuse the marker the template uses.
    marker = next((v for v in template if is_missing(v)), None)
    if marker is None and not any(v is None for v in template):
        marker = next((v for v in column if is_missing(v)), np.nan)
    if dtype != object:
        marker = np.nan
    data = np.empty(len(values), dtype=object)
    data[:] = [marker if v is None else v for v in values]
    return pd.Series(data, index=column.index, dtype=dtype, name=column.name)


def align(template, *tables):
    """Return copies of ``tables`` whose columns have the template's types."""
    categories = category_columns(template, *tables)
    out = []
    for table in tables:
        table = table.copy()
        for name in table.columns:
            if name in categories:
                if pd.api.types.is_numeric_dtype(template[name].dtype):
                    raise ValueError(f"Column {name!r} must contain numbers")
                table[name] = _convert(table[name], template[name])
            elif table[name].dtype == object:
                try:
                    table[name] = table[name].astype(float)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Column {name!r} must contain numbers") from exc
        out.append(table)
    return out


def set_column(table, name, value):
    """Fill one column with a value and keep the type of a word column."""
    column = table[name]
    if pd.api.types.is_numeric_dtype(column.dtype):
        table[name] = value
    else:
        data = np.empty(len(table), dtype=object)
        data[:] = [value] * len(table)
        table[name] = _convert(pd.Series(data, index=table.index, name=name), column)


class Codes:
    """Reversible number codes for the word columns of tables with matching types."""

    def __init__(self, *tables):
        self.columns = list(tables[0].columns)
        self.dtypes = [tables[0][c].dtype for c in self.columns]
        words = category_columns(*tables)
        self.levels = {}
        for i, name in enumerate(self.columns):
            if name not in words:
                continue
            seen, missing = {}, []
            for table in tables:
                for value in table[name]:
                    if is_missing(value):
                        missing = missing or [value]
                    else:
                        value = plain(value)
                        seen[type(value).__name__, value] = value
            self.levels[i] = [seen[k] for k in sorted(seen)] + missing

    @property
    def names(self):
        """Readable level names, by column position, for LIME conditions."""
        return {i: ["missing" if is_missing(v) else str(v) for v in levels] for i, levels in self.levels.items()}

    def encode(self, table):
        out = {}
        for i, name in enumerate(self.columns):
            if i in self.levels:
                index = {(type(v), v): float(k) for k, v in enumerate(self.levels[i]) if not is_missing(v)}
                missing = float(len(self.levels[i]) - 1)
                out[name] = [missing if is_missing(v) else index[type(plain(v)), plain(v)] for v in table[name]]
            else:
                out[name] = table[name].to_numpy(dtype=float, na_value=np.nan)
        return pd.DataFrame(out, columns=self.columns, index=table.index)

    def decode(self, codes):
        codes = np.asarray(codes, dtype=float)
        out = {}
        for i, name in enumerate(self.columns):
            column, dtype = codes[:, i], self.dtypes[i]
            if i in self.levels:
                levels = np.empty(len(self.levels[i]), dtype=object)
                levels[:] = self.levels[i]
                out[name] = pd.Series(levels[np.rint(column).astype(int)], dtype=dtype)
            else:
                # Whole-number and yes/no columns go back to their own type.
                exact = isinstance(dtype, np.dtype) and dtype.kind in "iub" and (column == np.rint(column)).all()
                out[name] = pd.Series(column).astype(dtype if exact else float)
        return pd.DataFrame(out, columns=self.columns)
