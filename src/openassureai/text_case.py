"""Explain one text from several sides, by hiding its words."""
from __future__ import annotations

from copy import copy
from importlib.util import find_spec
from pathlib import Path
import re

import numpy as np
import pandas as pd

from . import text_views
from .core import Attribution, shap_explain
from .gradients import ADD_CAPTUM, captum_available
from .shapley import exact_shapley

METHODS = ("exact", "shap", "integrated_gradients")
VIEWS = ("why", "shaky_reasons", "second_opinion", "tipping_points")
MAX_EXACT_WORDS = 10
MAX_SHAP_WORDS = 100
_MODEL_CALLS = 1200
# Shaky Reasons is offered only where it was tested: from 5 words, and short texts for networks. The lead was
# fixed before its final test on new data.
MIN_SHAKY_WORDS = 5
_REPEATS = 6
_CLEAR_LEAD = .15


def explore_text(model, text, *, target=None, tokenizer=None, classes=None, limit=None, device="cpu", name=None):
    """Set up one text to explain.

    Args:
        model: A Hugging Face sequence classifier, or a fitted classifier whose ``predict_proba`` takes a list of texts.
        text: The text to explain, with spaces between its words.
        target: The answer to explain. Without it, the model's own answer is used.
        tokenizer: The fast tokenizer of a Hugging Face model.
        classes: New names for the answers, in the model's order.
        limit: The chance from which the target counts as the answer. Without it, the highest chance wins.
        device: Where a Hugging Face model runs, such as ``"cpu"`` or ``"cuda"``.
        name: A name for this text, shown on the report.

    Returns:
        A :class:`TextCase`.
    """
    if tokenizer is not None:
        reader = _Network(model, tokenizer, text, classes, device)
    elif callable(getattr(model, "predict_proba", None)):
        reader = _Plain(model, text, classes)
    elif callable(getattr(model, "parameters", None)):
        raise ValueError("Pass tokenizer= with a PyTorch network")
    else:
        raise TypeError("explore_text needs a Hugging Face classifier with its tokenizer, or a model whose "
                        "predict_proba takes a list of texts")
    return TextCase(reader, target=target, limit=limit, name=name)


def _find_words(text):
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    if len(spans) < 2:
        raise ValueError("The text needs at least two words separated by spaces")
    return spans


def _named(classes, given, count):
    names = list(given) if classes is None else list(classes)
    if len(names) != count or len(set(names)) != count:
        raise ValueError(f"classes must be {count} different names, in the model's order")
    return names


class _Plain:
    """A classifier that takes texts. Hidden words are left out."""
    network = False
    hidden = "Hidden words are left out of the text."

    def __init__(self, model, text, classes):
        self.model, self.text, self.spans = model, text, _find_words(text)
        found = np.asarray(model.predict_proba([text]), dtype=float)
        if found.ndim != 2 or found.shape[0] != 1 or found.shape[1] < 2:
            raise ValueError("predict_proba must return one row of chances for each text")
        given = getattr(model, "classes_", None)
        self.classes = _named(classes, range(found.shape[1]) if given is None else
                              [c.item() if isinstance(c, np.generic) else c for c in given], found.shape[1])

    def again(self, text):
        return _Plain(self.model, text, self.classes)

    def other_ways(self):
        """The same model with other ways to hide words. Leaving them out is the only one here."""
        return []

    def chances(self, kept):
        texts = [" ".join(self.text[a:b] for (a, b), keep in zip(self.spans, row) if keep) if not row.all() else self.text
                 for row in kept]
        return np.asarray(self.model.predict_proba(texts), dtype=float)


class _LeftOut:
    """A network that is sent texts with the hidden words left out."""

    def __init__(self, network):
        self.network = network

    def chances(self, kept):
        import torch
        from .torch_structured import _evaluation
        net = self.network
        texts = [" ".join(net.text[a:b] for (a, b), keep in zip(net.spans, row) if keep) for row in kept]
        found = net.tokenizer(texts, padding=True, return_tensors="pt")
        with _evaluation(net.model), torch.inference_mode():
            logits = net._logits(found["input_ids"].to(net.device), found["attention_mask"].to(net.device))
            return torch.softmax(logits, dim=1).cpu().numpy().astype(float)


class _Network:
    """A Hugging Face classifier. Hidden words are replaced by the model's own blank."""
    network = True
    hidden = "Hidden words are replaced by the model's own blank."

    def __init__(self, model, tokenizer, text, classes, device):
        self.model, self.tokenizer, self.text, self.spans, self.device = model, tokenizer, text, _find_words(text), device
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("explore_text needs a fast tokenizer, which knows where each token sits in the text")
        config = getattr(model, "config", None)
        if getattr(config, "problem_type", None) in ("regression", "multi_label_classification"):
            raise ValueError("explore_text needs a model that picks one answer")
        self.blank = next((i for i in (tokenizer.mask_token_id, tokenizer.pad_token_id, tokenizer.unk_token_id)
                           if i is not None), None)
        if self.blank is None:
            raise ValueError("The tokenizer has no mask, padding or unknown token to hide words with")
        found = tokenizer(text, return_offsets_mapping=True, return_special_tokens_mask=True)
        most = min(tokenizer.model_max_length, getattr(config, "max_position_embeddings", None) or 10 ** 9)
        if len(found["input_ids"]) > most:
            raise ValueError(f"The text is {len(found['input_ids'])} tokens long and the model takes {most}; explain a shorter part")
        self.ids = np.array(found["input_ids"])
        self.owner = np.full(len(self.ids), -1)
        starts = np.array([a for a, _ in self.spans])
        for i, ((a, b), special) in enumerate(zip(found["offset_mapping"], found["special_tokens_mask"])):
            if special or a == b:
                continue
            a += len(text[a:b]) - len(text[a:b].lstrip())  # Some tokens start with the space before the word.
            self.owner[i] = max(0, int(np.searchsorted(starts, a, side="right")) - 1)
        count = self.chances(np.ones((1, len(self.spans)), dtype=bool)).shape[1]
        if count < 2:
            raise ValueError("explore_text needs a model with at least two answers")
        given = getattr(config, "id2label", None) or {}
        self.classes = _named(classes, [given.get(i, i) for i in range(count)], count)

    def again(self, text):
        return _Network(self.model, self.tokenizer, text, self.classes, self.device)

    def other_ways(self):
        """The same model with other ways to hide words: its other special tokens, and leaving them out."""
        tool, ways = self.tokenizer, []
        for blank in dict.fromkeys((tool.unk_token_id, tool.pad_token_id, tool.mask_token_id)):
            if blank is not None and blank != self.blank:
                way = copy(self)
                way.blank = blank
                ways.append(way.chances)
        return [*ways[:2], *([_LeftOut(self).chances] if tool.pad_token_id is not None else [])]

    def _logits(self, ids, mask):
        out = self.model(input_ids=ids, attention_mask=mask)
        return getattr(out, "logits", out)

    def _hide(self, kept):
        return np.where((self.owner < 0) | kept[:, np.clip(self.owner, 0, None)], self.ids, self.blank)

    def chances(self, kept):
        import torch
        from .torch_structured import _evaluation
        ids = torch.as_tensor(self._hide(kept), dtype=torch.long, device=self.device)
        with _evaluation(self.model), torch.inference_mode():
            return torch.softmax(self._logits(ids, torch.ones_like(ids)), dim=1).cpu().numpy().astype(float)

    def gradients(self, index, prediction, blank):
        import torch
        from captum.attr import LayerIntegratedGradients
        from .torch_structured import _evaluation
        ids = torch.as_tensor(self.ids[None], dtype=torch.long, device=self.device)
        base = torch.as_tensor(self._hide(np.zeros((1, len(self.spans)), dtype=bool)), dtype=torch.long, device=self.device)

        def chance(z):
            return torch.softmax(self._logits(z, torch.ones_like(z)), dim=1)[:, index]

        with _evaluation(self.model):
            tool = LayerIntegratedGradients(chance, self.model.get_input_embeddings())
            for steps in (64, 256, 1024):
                parts = tool.attribute(ids, baselines=base, n_steps=steps, internal_batch_size=32)
                each = parts.detach().sum(dim=2)[0].cpu().numpy().astype(float)
                gap = prediction - blank - float(each.sum())
                if abs(gap) <= .005:
                    return [float(each[self.owner == i].sum()) for i in range(len(self.spans))], steps, gap
        raise ValueError("Integrated Gradients did not add up to the score for this text")


class TextCase:
    """One text and its explanations. The model is asked about each wording only once."""

    def __init__(self, reader, *, target=None, limit=None, name=None):
        if limit is not None and (isinstance(limit, bool) or not 0 < limit < 1):
            raise ValueError("limit must be between 0 and 1")
        self._reader, self._seen, self._found, self._skipped, self._repeats = reader, {}, {}, {}, None
        self.text, self.classes = reader.text, reader.classes
        self.spans = reader.spans
        self.words = [_bare(self.text[a:b]) for a, b in self.spans]
        everything = np.ones((1, len(self.words)), dtype=bool)
        chances = self._ask(everything)[0]
        self.answer = self.classes[int(chances.argmax())]
        if target is None:
            target = self.answer
        if target not in self.classes:
            raise ValueError(f"target must be one of {', '.join(map(str, self.classes))}")
        self.target, self.limit, self.name = target, limit, None if name is None else str(name)
        self._index = self.classes.index(target)
        self.chance = float(chances[self._index])
        self.blank_chance = float(self._ask(~everything)[0, self._index])

    # Asking the model

    def _ask(self, kept):
        """Chances of every answer with only the ``kept`` words showing."""
        kept = np.asarray(kept, dtype=bool)
        keys = [row.tobytes() for row in kept]
        new = {k: row for k, row in zip(keys, kept) if k not in self._seen}
        rows = list(new.values())
        for i in range(0, len(rows), 64):
            found = self._reader.chances(np.array(rows[i:i + 64]))
            if found.shape != (len(rows[i:i + 64]), len(self.classes)) or not np.isfinite(found).all():
                raise ValueError("The model must return one row of finite chances for each text")
            self._seen.update((r.tobytes(), p) for r, p in zip(rows[i:i + 64], found))
        return np.array([self._seen[k] for k in keys])

    def _is_target(self, chances):
        """Whether each row of chances counts as the target answer."""
        if self.limit is not None:
            return chances[:, self._index] >= self.limit
        return chances.argmax(axis=1) == self._index

    def _without(self, hidden):
        """Rows that hide each group of word positions."""
        rows = np.ones((len(hidden), len(self.words)), dtype=bool)
        for row, group in zip(rows, hidden):
            row[list(group)] = False
        return rows

    # Methods

    @property
    def method(self):
        """The method used when none is named."""
        for method in METHODS:
            if self._why_not(method) is None:
                return method
        raise ImportError(self._why_not("shap"))

    def _why_not(self, method):
        count = len(self.words)
        if method not in METHODS:
            raise ValueError(f"method must be one of {', '.join(METHODS)}")
        if method in self._skipped:
            return self._skipped[method]
        if method == "exact" and count > MAX_EXACT_WORDS:
            return f"Exact Shapley takes up to {MAX_EXACT_WORDS} words."
        if method == "shap":
            if count > MAX_SHAP_WORDS:
                return f"SHAP takes up to {MAX_SHAP_WORDS} words; explain a shorter part of the text."
            if not find_spec("shap"):
                return 'A text of this length needs SHAP: pip install "openassureai[shap]"'
        if method == "integrated_gradients":
            if not self._reader.network:
                return "Integrated Gradients needs a PyTorch network."
            if not captum_available():
                return 'Integrated Gradients needs Captum: pip install "openassureai[captum]"'
        return None

    def explanation(self, method=None):
        """The :class:`Attribution` from one method. Its values are keyed by word position, from 0."""
        method = method or self.method
        reason = self._why_not(method)
        if reason:
            raise ValueError(reason)
        if method not in self._found:
            self._found[method] = self._explain(method)
        return self._found[method]

    def _tables(self):
        """One row with every word hidden, and one with every word showing."""
        columns = [f"word {i}" for i in range(len(self.words))]
        return tuple(pd.DataFrame([[v] * len(columns)], columns=columns) for v in (0., 1.))

    def _explain(self, method):
        count = len(self.words)
        if method == "integrated_gradients":
            try:
                values, steps, gap = self._reader.gradients(self._index, self.chance, self.blank_chance)
            except ValueError as exc:
                self._skipped[method] = f"{exc}."
                raise
            return Attribution(method, self.target, dict(enumerate(values)), self.chance, self.blank_chance,
                               metadata={"scale": "probability", "steps": steps, "additivity_residual": gap, "library": "captum"})
        hidden, shown = self._tables()
        if method == "exact":
            result = exact_shapley(_Asks(self._ask, self.classes), hidden, shown, self.target)
        else:
            once = 2 * count + 1
            result = shap_explain(_Asks(self._ask, self.classes), hidden, shown, self.target,
                                  max_evals=once * max(2, min(10, _MODEL_CALLS // once)))[0]
        result.values = dict(enumerate(result.values.values()))
        for key in ("background_rows", "background_given"):  # The comparison is with a blank text, not past cases.
            result.metadata.pop(key, None)
        return result

    def _available(self):
        """Every method that suits this text, the usual one first. SHAP is left out when exact values are."""
        found = []
        for method in dict.fromkeys((self.method, "integrated_gradients")):
            if self._why_not(method) is None:
                try:
                    self.explanation(method)
                except ValueError:
                    if method not in self._skipped:
                        raise
                    continue
                found.append(method)
        return found

    # Asking again

    @property
    def _side(self):
        """1 when the target is the answer, and -1 when it is not."""
        return 1 if bool(self._is_target(self._ask(self._without([()])))[0]) else -1

    def _main(self, values):
        """The word that pushed hardest towards the answer that was given."""
        return max(values, key=lambda i: self._side * values[i])

    def _why_not_shaky(self):
        if self._reader.network and len(self.words) > MAX_EXACT_WORDS:
            return f"Shaky Reasons has only been tested on networks with texts of up to {MAX_EXACT_WORDS} words."
        if len(self.words) < MIN_SHAKY_WORDS:
            return f"Shaky Reasons needs a text of at least {MIN_SHAKY_WORDS} words."
        return None

    def _ask_again(self):
        """The explanation and up to six repeats: other ways of hiding words, then the text without one other word."""
        if self._repeats is None:
            first = self.explanation().values
            main = self._main(first)
            others = [i for i in range(len(self.words)) if i != main]
            self._repeats = [first]
            ways = self._reader.other_ways()
            self._other_ways = len(ways)
            for chances in ways:
                found = exact_shapley(_Asks(chances, self.classes), *self._tables(), self.target)
                self._repeats.append(dict(enumerate(found.values.values())))
            for gone in np.random.default_rng(2000).permutation(others)[:_REPEATS - len(ways)]:
                kept = [i for i in range(len(self.words)) if i != gone]
                shorter = " ".join(self.text[a:b] for a, b in (self.spans[i] for i in kept))
                case = TextCase(self._reader.again(shorter), target=self.target, limit=self.limit)
                self._repeats.append(dict(zip(kept, case.explanation().values.values())))
        return self._repeats

    # Views

    def why(self, plot=None, method=None):
        """Which words moved the answer. Plots: words, bars. Name one to see only that plot."""
        methods = [method] if method else [self.method] if plot else self._available()
        for m in methods:
            self.explanation(m)
        notes = [] if method or plot else list(self._skipped.values())
        if not (method or plot) and self._reader.network and not captum_available():
            notes.append(ADD_CAPTUM)
        return text_views.why(self, methods, plot, notes)

    def shaky_reasons(self, plot=None):
        """Whether one word can be named as the main reason. Plots: dots, ranges."""
        reason = self._why_not_shaky()
        if reason:
            raise ValueError(reason)
        results = self._ask_again()
        first, second = sorted((self._side * v for v in results[0].values()), reverse=True)[:2]
        lead = 1 - max(second, 0) / first if first > 0 else 0
        return text_views.shaky(self, results, [self._main(v) for v in results], lead >= _CLEAR_LEAD, self._side, plot)

    def _second(self, first):
        return next((m for m in self._available() if m != first), None)

    def second_opinion(self, first=None, second=None, plot=None):
        """Whether another method points to the same words. Plots: sides, agreement."""
        first = first or self.method
        second = second or self._second(first)
        if second is None:
            raise ValueError("No second method suits this text. " + (
                self._why_not("integrated_gradients") or "Integrated Gradients is the usual method here."))
        if first == second:
            raise ValueError("Choose two different methods")
        return text_views.second(self, first, self.explanation(first), second, self.explanation(second), plot)

    def tipping_points(self, plot=None):
        """Counterfactuals: which words, when hidden, flip the answer. Plots: one_word, fewest."""
        now = bool(self._is_target(self._ask(self._without([()])))[0])
        ones = self._ask(self._without([(i,) for i in range(len(self.words))]))
        flips = self._is_target(ones) != now
        fewest, proven = self._fewest(now, ones, flips)
        there = None if fewest is None else self._ask(self._without([fewest]))[0]
        return text_views.tipping(self, now, ones[:, self._index], self._is_target(ones), fewest, proven, there, plot)

    def _fewest(self, now, ones, flips):
        """The fewest words to hide, and whether nothing smaller can do it."""
        count, side = len(self.words), 1 if now else -1
        best = lambda groups, found: groups[int(np.argmin(np.where(self._is_target(found) != now, side * found[:, self._index], np.inf)))]
        if flips.any():
            return best([(i,) for i in range(count)], ones), True
        if count <= MAX_EXACT_WORDS:
            codes = (np.arange(1 << count)[:, None] >> np.arange(count)) & 1
            hidden = codes.astype(bool)
            found = self._ask(~hidden)
            flipped, size = self._is_target(found) != now, hidden.sum(axis=1)
            if not flipped.any():
                return None, True
            rows = np.flatnonzero(flipped & (size == size[flipped].min()))
            return tuple(int(i) for i in np.flatnonzero(hidden[best(list(rows), found[rows])])), True
        # Too many combinations to try: hide the strongest words first, then put back any that are not needed.
        values = self.explanation().values
        order = sorted(range(count), key=lambda i: -side * values[i])
        groups = [tuple(order[:k]) for k in range(2, count + 1)]
        flipped = self._is_target(self._ask(self._without(groups))) != now
        if not flipped.any():
            return None, False
        group = groups[int(flipped.argmax())]
        for i in reversed(group):
            fewer = tuple(j for j in group if j != i)
            if fewer and bool(self._is_target(self._ask(self._without([fewer])))[0]) != now:
                group = fewer
        return tuple(sorted(group)), len(group) == 2

    # Results to reuse or share

    def data(self):
        """Each word with what it did, by every method that suits this text."""
        return pd.DataFrame({"word": self.words, **{m: list(self.explanation(m).values.values()) for m in self._available()}})

    def report(self, path, views=None, *, title=None):
        """Write a page that needs no code to read. It holds the whole text."""
        fits = {"shaky_reasons": self._why_not_shaky() is None, "second_opinion": self._second(self.method) is not None}
        wanted = [v for v in VIEWS if fits.get(v, True)] if views is None else list(views)
        if not wanted or not set(wanted) <= set(VIEWS) or len(set(wanted)) != len(wanted):
            raise ValueError(f"views must be chosen from {', '.join(VIEWS)}")
        made = {v: self.why(method=self.method) if v == "why" else getattr(self, v)() for v in wanted}
        return text_views.write_report(self, Path(path), made, title)

    def _repr_html_(self):
        return text_views.card(self)

    def __repr__(self):
        return f"<TextCase: {self.chance:.1%} chance of {self.target}, {len(self.words)} words>"


class _Asks:
    """Lets the table methods hide and show words: each column is 1 when its word shows."""

    def __init__(self, chances, classes):
        self._chances, self.classes = chances, classes

    def predict_proba(self, table):
        kept = np.asarray(table, dtype=float) > .5
        return np.concatenate([self._chances(kept[i:i + 64]) for i in range(0, len(kept), 64)])


def _bare(word):
    """The word without the punctuation around it, unless there is nothing else."""
    return re.sub(r"^\W+|\W+$", "", word) or word
