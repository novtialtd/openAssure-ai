"""How often is a "Say it" verdict right?

THE PLAN, written before any result was seen.

Customers: real credit card customers (UCI 350) and phone customers (UCI 563). Customers the models did not
learn from are split in two. The first half is for this test. The second half stays unused, for a retest if a
rule has to change.

Test 1, the true reason is known exactly. The model is additive: each detail adds its own fixed amount to the
log-odds. The true main reason is the detail that pushes most towards the decision, compared with the average of
ALL past customers. Three such models for each data set: straight lines, 5 steps and 10 steps per detail.

Test 2, real boosted models, like those in the notebooks. Details act together, so there is no exact truth. The
reference is Exact Shapley with 2,000 past customers, 10 times what check_claim uses. This measures whether a much
bigger calculation gives the same reason, and not whether the reason is true.

Cases: for each model, the same number of random customers on each side of the limit, as far as there are enough.

Pass marks, all needed:
  1. Of all "Say it" verdicts in Test 1, at least 95% name the true main reason, the 95% interval stays above 92%,
     and no single model is below 90%.
  2. The same for Test 2, against its reference.
  3. "Say it" is right more often than simply naming the top SHAP reason every time.
  4. "Say it" is given in at least 25% of cases. A check that never says yes is no use.

Measured without a pass mark: a model that flags a customer only when TWO details are both bad. Neither alone is
the reason. We report how often "Say it" still names one.

python tools/measure_say_it.py --data FOLDER [--cases 60] [--part 0/2] [--half first] --out results.csv
python tools/measure_say_it.py --summary results-0.csv results-1.csv
"""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler

URL = "https://archive.ics.uci.edu/static/public/{}/data.csv"


def read(number, folder):
    path = Path(folder) / f"uci-{number}.csv"
    if not path.exists():
        pd.read_csv(URL.format(number)).to_csv(path, index=False)
    return pd.read_csv(path)


def credit(folder):
    raw = read(350, folder)
    behind = raw[["X6", "X7", "X8", "X9", "X10", "X11"]].clip(lower=0)
    table = pd.DataFrame({
        "credit_limit": raw.X1, "share_of_limit_used": (100 * raw.X12 / raw.X1).round(), "months_behind_now": behind.X6,
        "late_months_before": (behind.iloc[:, 1:] > 0).sum(axis=1), "paid_last_month": raw.X18,
        "paid_in_5_months_before": raw[["X19", "X20", "X21", "X22", "X23"]].sum(axis=1)}).astype(float)
    return table, np.where(raw.Y == 1, "bad", "good"), 5000, .40


def phone(folder):
    raw = read(563, folder).drop_duplicates().reset_index(drop=True)
    raw.columns = [" ".join(c.split()) for c in raw.columns]
    table = pd.DataFrame({
        "complained": raw["Complains"].map({0: "no", 1: "yes"}), "failed_calls": raw["Call Failure"],
        "months_as_customer": raw["Subscription Length"], "calls_made": raw["Frequency of use"],
        "texts_sent": raw["Frequency of SMS"], "numbers_called": raw["Distinct Called Numbers"],
        "charge_level": raw["Charge Amount"]})
    return table, np.where(raw.Churn == 1, "bad", "good"), 700, .50


def additive(past, happened, steps):
    def change(column):
        if past[column].dtype.kind not in "if":
            return OneHotEncoder(sparse_output=False)
        return StandardScaler() if steps == 0 else KBinsDiscretizer(steps, encode="onehot-dense", strategy="quantile",
                                                                   quantile_method="averaged_inverted_cdf")
    split = ColumnTransformer([(c, change(c), [c]) for c in past.columns])
    return make_pipeline(split, LogisticRegression(max_iter=3000)).fit(past, happened)


def true_pushes(model, past, rows):
    """What each detail adds to the log-odds of "bad", compared with the average past customer."""
    split, line = model[0], model[-1]
    weights = line.coef_[0] * (1 if line.classes_[1] == "bad" else -1)
    a, b = split.transform(past), split.transform(rows)
    return pd.DataFrame({c: b[:, s] @ weights[s] - (a[:, s] @ weights[s]).mean()
                         for c, s in split.output_indices_.items() if c in past.columns}, index=rows.index)


class TwoTogether:
    """Flags a customer only when both details are bad."""
    classes_ = np.array(["bad", "good"])

    def __init__(self, first, second):
        self.first, self.second = first, second

    def fit(self, *_):
        return self

    def predict_proba(self, table):
        both = self.first(table) & self.second(table)
        bad = np.where(both, .8, .1)
        return np.column_stack([bad, 1 - bad])


def models(folder):
    for name, load in (("credit", credit), ("phone", phone)):
        table, happened, size, limit = load(folder)
        past, new, was, _ = train_test_split(table, happened, test_size=size, random_state=0, stratify=happened)
        for steps in (0, 5, 10):
            yield "1 known", f"{name}, {'lines' if not steps else f'{steps} steps'}", additive(past, was, steps), past, new, limit
        words = ColumnTransformer([(c, OneHotEncoder(drop="if_binary", sparse_output=False), [c]) for c in past.columns
                                   if past[c].dtype.kind not in "if"], remainder="passthrough")
        boosted = HistGradientBoostingClassifier(max_iter=150, learning_rate=.05, max_depth=4, min_samples_leaf=50 if size > 999 else 20,
                                                 early_stopping=False, random_state=0)
        yield "2 boosted", f"{name}, boosted", make_pipeline(words, boosted).fit(past, was), past, new, limit
        pair = ((lambda t: t.months_behind_now >= 1, lambda t: t.share_of_limit_used >= 50) if name == "credit" else
                (lambda t: t.failed_calls >= 8, lambda t: t.months_as_customer >= 35))
        yield "3 two together", f"{name}, two together", TwoTogether(*pair), past, new, limit


def measure(a):
    from openassureai import explore
    from openassureai.core import SklearnAdapter
    from openassureai.shapley import exact_shapley
    part, parts = map(int, a.part.split("/"))
    found, start = [], time.time()
    for k, (test, name, model, past, new, limit) in enumerate(models(a.data)):
        order = np.random.default_rng(7).permutation(new.index)
        half = new.loc[order[:len(order) // 2] if a.half == "first" else order[len(order) // 2:]]
        bad = model.predict_proba(half)[:, list(model.classes_).index("bad")] >= limit
        ids = list(half.index[bad][:a.cases])
        if test[0] != "3":
            ids += list(half.index[~bad][:a.cases])
        ids = ids[part::parts]
        truth = true_pushes(model, past, new.loc[ids]) if test[0] == "1" else None
        big = past.sample(min(2000, len(past)), random_state=99)
        for i in ids:
            case = explore(model, past, new.loc[[i]], target="bad", limit=limit)
            view, side = case.check_claim(), 1 if case.chance >= limit else -1
            if truth is not None:
                push = side * truth.loc[i]
            elif test[0] == "2":
                push = side * pd.Series(exact_shapley(SklearnAdapter(model), big, new.loc[[i]], "bad").values)
            else:
                push = None
            top, named = case.main_reason, None if push is None else push.idxmax()
            found.append({"test": test, "model": name, "case": i, "flagged": side > 0, "verdict": view.verdict, "named": top,
                          "true": named, "right": top == named,
                          "share": None if push is None or top is None else push[top] / push.max()})
        print(f"{time.time() - start:5.0f}s {name}: {len(ids)}", flush=True)
    pd.DataFrame(found).to_csv(a.out, index=False)


def interval(right, n):
    """Wilson 95% interval."""
    if not n:
        return 0., 1.
    z, p = 1.96, right / n
    middle, width = p + z * z / 2 / n, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return (middle - width) / (1 + z * z / n), (middle + width) / (1 + z * z / n)


def summary(files):
    data, fine = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in files]), True
    for test in ("1 known", "2 boosted"):
        part = data[data.test == test]
        say = part[part.verdict == "say"]
        rate, (low, high) = say.right.mean(), interval(say.right.sum(), len(say))
        worst = say.groupby("model").right.mean().min()
        print(f"\nTest {test}: {len(part)} cases. Say it: {len(say)} ({len(say) / len(part):.0%}), right {rate:.1%} "
              f"(95% interval {low:.1%} to {high:.1%}), worst model {worst:.1%}. Top SHAP reason every time: right {part.right.mean():.1%}")
        print(part.groupby("verdict").right.agg(["size", "mean"]).round(3).to_string())
        print(say.groupby("model").right.agg(["size", "mean"]).round(3).to_string())
        print("wrong Say it, strength of the named reason as a share of the true one:", say[~say.right].share.round(2).tolist())
        marks = {"right often enough": rate >= .95 and low >= .92 and worst >= .90, "better than top SHAP": rate > part.right.mean(),
                 "given often enough": len(say) / len(part) >= .25}
        print(marks)
        fine &= all(marks.values())
    pair = data[data.test == "3 two together"]
    print("\nTwo together (no pass mark):\n", pair.groupby(["model", "verdict"]).size().to_string())
    print("\nALL PASS MARKS MET" if fine else "\nNOT ALL PASS MARKS MET")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data"), p.add_argument("--cases", type=int, default=60), p.add_argument("--part", default="0/1")
    p.add_argument("--half", default="first", choices=["first", "second"]), p.add_argument("--out"), p.add_argument("--summary", nargs="+")
    a = p.parse_args()
    summary(a.summary) if a.summary else measure(a)
