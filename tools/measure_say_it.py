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

RESULT of this first round, on the first half: all pass marks met. But "Say it" named one of the two details in 88
of 120 two-detail cases. So check_claim got a third check: does the reason count on its own?

THE PLAN FOR THE SECOND ROUND, written before its results were seen. The cut-off of the new check is chosen on the
first half only, then fixed. Everything below uses the second half, which nothing has used before.
  The cut-off is 40%. On the first half, effects that add up shared 0%, two-detail models 50% to 66%, and boosted
    models 13% to 18% on average. Results there are not counted as proof.
  Tests 1 and 2 again, with the same four pass marks.
  Test 3, two together: six new pairs of details. "Say it" for only one of the two in at most 10% of the flagged
    cases, and at least 90% of "Say it with care" answers there name both.
  Test 4, networks that add up each detail's own effect, so the true main reason is known. Same marks as Test 1.
  Test 5, ordinary networks, against Exact Shapley with 2,000 past customers. Same marks as Test 2.
    Both are run with Integrated Gradients, the default with Captum, and with SHAP, the default without it.
  Test 6, texts: SMS messages and review sentences of 5 to 20 words, with word-count models whose true main word is
    known. Text has no "Say it". A steady main word must be right at least 95% of the time, with the 95% interval
    above 92% and no model below 90%, more often than the top word with no check, and be given in at least 25% of texts.

For the current run commands and the differences from the original studies, see VALIDATION.md.
If you split a run with --part 0/2 and --part 1/2, pass both CSVs to --summary.
"""
import argparse
import io
from pathlib import Path
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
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


FIRST_PAIRS = {"credit": [("months_behind_now", ">=", 1, "share_of_limit_used", ">=", 50)],
               "phone": [("failed_calls", ">=", 8, "months_as_customer", ">=", 35)]}
NEW_PAIRS = {"credit": [("late_months_before", ">=", 2, "credit_limit", "<=", 80000), ("share_of_limit_used", ">=", 50, "paid_last_month", "<=", 1000),
                        ("months_behind_now", ">=", 2, "paid_last_month", "<=", 2000)],
             "phone": [("complained", "==", "yes", "texts_sent", "<=", 20), ("calls_made", "<=", 30, "numbers_called", "<=", 15),
                       ("failed_calls", ">=", 10, "months_as_customer", "<=", 30)]}


def bad(column, sign, value):
    return {">=": lambda t: t[column] >= value, "<=": lambda t: t[column] <= value, "==": lambda t: t[column] == value}[sign]


def network(past, happened, adds_up):
    """A small PyTorch network for a table, its encode function, and its parts when they add up."""
    import torch

    numbers = lambda t: np.column_stack([(t[c] == "yes") if t[c].dtype.kind not in "if" else t[c] for c in t.columns]).astype(float)
    middle, spread = numbers(past).mean(axis=0), numbers(past).std(axis=0)
    encode = lambda t: ((numbers(t) - middle) / spread).clip(-5, 5).astype(np.float32)
    torch.manual_seed(0)

    class Net(torch.nn.Module):
        def __init__(self, count):
            super().__init__()
            layers = lambda n, w: torch.nn.Sequential(torch.nn.Linear(n, w), torch.nn.Tanh(), torch.nn.Linear(w, w), torch.nn.Tanh(), torch.nn.Linear(w, 1))
            self.parts = torch.nn.ModuleList([layers(1, 12) for _ in range(count)] if adds_up else [layers(count, 32)])

        def pushes(self, x):
            return torch.cat([p(x[:, [j]] if adds_up else x) for j, p in enumerate(self.parts)], 1)

        def forward(self, x):
            z = self.pushes(x).sum(1, keepdim=True)
            return torch.cat([-z / 2, z / 2], 1)

    net, x, y = Net(past.shape[1]), torch.tensor(encode(past)), torch.tensor((happened == "bad").astype(int))
    steps = torch.optim.Adam(net.parameters(), lr=.01)
    for _ in range(300):
        rows = torch.randint(len(x), (512,))
        steps.zero_grad()
        torch.nn.functional.cross_entropy(net(x[rows]), y[rows]).backward()
        steps.step()
    net.eval()
    return net, encode


def texts(folder):
    def get(number, name):
        path = Path(folder) / f"uci-{number}.zip"
        if not path.exists():
            with urllib.request.urlopen(f"https://archive.ics.uci.edu/static/public/{number}/{name}") as web:
                path.write_bytes(web.read())
        return zipfile.ZipFile(io.BytesIO(path.read_bytes()))

    with get(228, "sms+spam+collection.zip") as files:
        lines = files.read("SMSSpamCollection").decode("utf-8").split("\n")
    yield "sms", [(t, k) for k, _, t in (x.partition("\t") for x in lines) if t]
    with get(331, "sentiment+labelled+sentences.zip") as files:
        lines = [x for n in sorted(files.namelist()) if n.endswith("labelled.txt") and "__MACOSX" not in n for x in files.read(n).decode("utf-8").split("\n")]
    yield "reviews", [(t.strip(), k.strip()) for t, _, k in (x.rpartition("\t") for x in lines) if t.strip()]


def measure_texts(a, part, parts):
    from openassureai import explore_text
    for name, rows in texts(a.data):
        table = pd.DataFrame(rows, columns=["text", "kind"]).drop_duplicates("text").reset_index(drop=True)
        past, new = train_test_split(table, test_size=.4, random_state=0, stratify=table.kind)
        for kind, model in (("logistic", make_pipeline(CountVectorizer(binary=True), LogisticRegression(C=3, max_iter=3000))),
                            ("naive bayes", make_pipeline(CountVectorizer(), MultinomialNB()))):
            model.fit(past.text, past.kind)
            split, known = model[0].build_analyzer(), model[0].vocabulary_
            line = model[1].coef_[0] if kind == "logistic" else model[1].feature_log_prob_[1] - model[1].feature_log_prob_[0]

            def fits(text, split=split):
                words = [w for piece in text.split() for w in split(piece)]
                # Hiding one of two equal words changes nothing, so a repeated word has no single true effect.
                return 5 <= len(text.split()) <= 20 and len(set(words)) == len(words) and split(text) == words
            order = new.sample(frac=1, random_state=7)
            for i, text in list(order.text[order.text.map(fits)].items())[:2 * a.cases][part::parts]:
                side = 1 if model.predict([text])[0] == model.classes_[1] else -1
                push = np.array([side * sum(line[known[w]] for w in split(piece) if w in known) for piece in text.split()])
                case = explore_text(model, text)
                view, top = case.shaky_reasons(), None
                top = int(view.data.position[0])
                yield {"test": "6 texts", "model": f"{name}, {kind}", "case": i, "flagged": side > 0, "verdict": "steady" if view.steady else "shaky",
                       "named": case.words[top], "true": text.split()[int(push.argmax())], "right": bool(push.max() > 0 and push[top] >= push.max() - 1e-9),
                       "share": push[top] / push.max() if push.max() > 0 else None}


def models(folder, half="first", tests="123"):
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
        for first, s, v, second, s2, v2 in (FIRST_PAIRS if half == "first" else NEW_PAIRS)[name]:
            pair = TwoTogether(bad(first, s, v), bad(second, s2, v2))
            pair.names = {first, second}
            yield "3 two together", f"{name}, {first} + {second}", pair, past, new, limit
        for test, adds_up in (("4 network known", True), ("5 network", False)):
            if test[0] in tests:
                yield test, f"{name}, {'adds up' if adds_up else 'ordinary'}", network(past, was, adds_up), past, new, limit


def reference_pushes(adapter, background, row, target):
    """Average exact contributions across every background row, including a short last batch."""
    from openassureai.shapley import exact_shapley
    from openassureai.tables import MAX_BACKGROUND

    # Shapley values are linear in the coalition scores, which are means over rows.
    total = pd.Series(0., index=background.columns)
    used = 0
    for start in range(0, len(background), MAX_BACKGROUND):
        batch = background.iloc[start:start + MAX_BACKGROUND]
        result = exact_shapley(adapter, batch, row, target)
        count = result.metadata["background_rows"]
        total += count * pd.Series(result.values)
        used += count
    if used != len(background) or not used:
        raise ValueError(f"Reference used {used} of {len(background)} rows")
    return total / used, used


def measure(a):
    from openassureai import explore
    from openassureai.core import SklearnAdapter
    from openassureai.gradients import TorchTableAdapter, captum_available
    part, parts = map(int, a.part.split("/"))
    found, start = [], time.time()
    for k, (test, name, model, past, new, limit) in enumerate(models(a.data, a.half, a.tests)):
        if test[0] not in a.tests:
            continue
        net, options = None, {}
        if isinstance(model, tuple):
            net, encode = model
            options = {"encode": encode, "classes": ["good", "bad"]}
            model = TorchTableAdapter(net, ["good", "bad"], encode=encode)
            model.classes_ = np.array(["good", "bad"])
            name += ", Integrated Gradients" if captum_available() else ", SHAP"
        order = np.random.default_rng(7).permutation(new.index)
        half = new.loc[order[:len(order) // 2] if a.half == "first" else order[len(order) // 2:]]
        flagged = model.predict_proba(half)[:, list(model.classes_).index("bad")] >= limit
        ids = list(half.index[flagged][:a.cases])
        if test[0] != "3":
            ids += list(half.index[~flagged][:a.cases])
        ids = ids[part::parts]
        truth = true_pushes(model, past, new.loc[ids]) if test[0] == "1" else None
        if test[0] == "4":
            import torch
            with torch.no_grad():
                average = net.pushes(torch.tensor(encode(past))).mean(0)
                truth = pd.DataFrame((net.pushes(torch.tensor(encode(new.loc[ids]))) - average).numpy(), index=ids, columns=past.columns)
        big = past.sample(min(2000, len(past)), random_state=99)
        for i in ids:
            case = explore(net or model, past, new.loc[[i]], target="bad", limit=limit, **options)
            view, side = case.check_claim(), 1 if case.chance >= limit else -1
            reference_rows = None
            if truth is not None:
                push = side * truth.loc[i]
            elif test[0] in "25":
                reference, reference_rows = reference_pushes(model if net else SklearnAdapter(model), big, new.loc[[i]], "bad")
                push = side * reference
            else:
                push = None
            top, named = case.main_reason, None if push is None else push.idxmax()
            found.append({"test": test, "model": name, "case": i, "flagged": side > 0, "verdict": view.verdict, "named": top,
                          "checks": view.checks["comes_first"] + view.checks["drives_score"], "points": view.checks["points_this_way"],
                          "partner": max(view.together, key=view.together.get, default=None), "together": max(view.together.values(), default=0),
                          "both": None if test[0] != "3" else {top, next((f for f in case.features if case.labels[f] == view._also), None)} == model.names,
                          "background_rows": len(case.used), "reference_rows": reference_rows,
                          "true": named, "right": top == named,
                          "share": None if push is None or top is None else push[top] / push.max()})
        print(f"{time.time() - start:5.0f}s {name}: {len(ids)}", flush=True)
    if "6" in a.tests:
        found += measure_texts(a, part, parts)
    results = pd.DataFrame(found)
    results["part"] = part
    results["parts"] = parts
    results.to_csv(a.out, index=False)


def interval(right, n):
    """Wilson 95% interval."""
    if not n:
        return 0., 1.
    z, p = 1.96, right / n
    middle, width = p + z * z / 2 / n, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return (middle - width) / (1 + z * z / n), (middle + width) / (1 + z * z / n)


def summary(files):
    data = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in files], ignore_index=True)
    if "parts" in data:
        sizes = data.parts.unique()
        if len(sizes) != 1 or set(data.part) != set(range(int(sizes[0]))):
            raise ValueError("Include every part of a single run in the summary.")
    if data.duplicated(["test", "model", "case"]).any():
        raise ValueError("Repeated cases for the same test and model. Check the input files.")
    # Older text CSVs used 'say' as a placeholder for a steady top word.
    data.loc[(data.test == "6 texts") & (data.verdict == "say"), "verdict"] = "steady"
    fine = True
    for test in ("1 known", "2 boosted", "4 network known", "5 network", "6 texts"):
        part = data[data.test == test]
        if part.empty:
            continue
        if test in ("2 boosted", "5 network"):
            if "reference_rows" not in part or part.reference_rows.isna().any():
                print("Reference row counts unavailable for this run.")
                fine = False
            else:
                counts = part.groupby(["background_rows", "reference_rows"]).size()
                print(f"\n{test} cases by background and reference size:\n{counts.to_string()}")
                fine &= bool((part.reference_rows == 2000).all() and (part.background_rows == 200).all())
        verdict, label = ("steady", "Steady") if test == "6 texts" else ("say", "Say it")
        say = part[part.verdict == verdict]
        rate, (low, high) = say.right.mean(), interval(say.right.sum(), len(say))
        worst = say.groupby("model").right.mean().min()
        print(f"\nTest {test}: {len(part)} cases. {label}: {len(say)} ({len(say) / len(part):.0%}), "
              f"right {say.right.sum()} of {len(say)} ({rate:.1%}) "
              f"(95% interval {low:.1%} to {high:.1%}), worst model {worst:.1%}. Top reason with no check: right {part.right.mean():.1%}")
        print(part.groupby("verdict").right.agg(["size", "mean"]).round(3).to_string())
        print(say.groupby("model").right.agg(["size", "mean"]).round(3).to_string())
        print(f"wrong {label}, strength of the named reason as a share of the true one:", say[~say.right].share.round(2).tolist())
        marks = {"right often enough": bool(rate >= .95 and low >= .92 and worst >= .90),
                 "better than no check": bool(rate > part.right.mean()),
                 "given often enough": len(say) / len(part) >= .25}
        print(marks)
        fine &= all(marks.values())
    pair = data[data.test == "3 two together"]
    if len(pair):
        care = pair[pair.verdict == "care"]
        once, both = (pair.verdict == "say").mean(), care.both.astype(bool).mean()
        print(f"\nTwo together: {len(pair)} cases. Say it for one: {once:.1%}. Of {len(care)} with care, named both: {both:.1%}\n",
              pair.groupby(["model", "verdict"]).size().to_string())
        marks = {"one alone at most 10%": bool(once <= .10), "names both": bool(both >= .90)}
        print(marks)
        fine &= all(marks.values())
    print("\nALL PASS MARKS MET" if fine else "\nNOT ALL PASS MARKS MET")
    return fine


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Measure explanations on held-out cases or summarize result files.")
    p.add_argument("--data", type=Path, help="Folder for cached UCI data")
    p.add_argument("--cases", type=int, default=60, help="Maximum per decision side per model (default 60)")
    p.add_argument("--part", default="0/1", help="Zero-based part and total, e.g. 0/2")
    p.add_argument("--half", default="first", choices=["first", "second"])
    p.add_argument("--tests", default="123", help="Test numbers from the plan, e.g. 123456 or 45")
    p.add_argument("--out", type=Path, help="CSV output path")
    p.add_argument("--summary", nargs="+", help="Combine all parts of one run")
    p.add_argument("--require-pass", action="store_true", help="Fail the summary if any statistical target is missed")
    a = p.parse_args()
    if a.summary:
        passed = summary(a.summary)
        if a.require_pass and not passed:
            raise SystemExit(1)
    else:
        if a.require_pass:
            p.error("--require-pass applies to --summary")
        if not a.data or not a.out:
            p.error("provide --data and --out to run a measurement")
        if a.cases < 1 or not a.tests or set(a.tests) - set("123456"):
            p.error("use a positive case count and test numbers from 1 through 6")
        part, _, count = a.part.partition("/")
        if not part.isdecimal() or not count.isdecimal() or int(part) >= int(count):
            p.error("--part must be a zero-based part and total, e.g. 0/2")
        a.data.mkdir(parents=True, exist_ok=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        measure(a)
