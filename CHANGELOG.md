# Changelog

## 2.0.3

- The guides and five notebooks now show how to use OpenAssure AI and Studio locally. The Studio guide includes a terminal demo and a script for the Quick Start applicants.
- The [contributor guide](https://github.com/novtialtd/openAssure-ai/blob/main/CONTRIBUTING.md) covers the first test, notebook checks and pull request review. The [roadmap](https://github.com/novtialtd/openAssure-ai/blob/main/ROADMAP.md) links to starter issues.
- The installed-package check uses HTTPX directly for Studio and treats warnings as errors. The public API, explanation methods and runtime dependencies are unchanged.

## 2.0.2

- Decision reports now carry the claim verdict, including any second detail needed to explain the decision. Reports skip unavailable views by default.
- The stability check uses nearby observed numbers so a trial respects discrete values such as repayment terms.
- Multiclass scikit-learn SVC and NuSVC explanations now use class scores when the estimator returns pairwise margins.
- The validation script uses every row of the reference sample and records the counts. Text results measure the stability of the leading word.
- The documentation build verifies all four worked verdicts. The contribution guide covers setup, the repository layout and the test inventory.

## 2.0.1

- Fixed: `check_claim` could say “Say it” for one reason when the decision needed two details together. It now says “Say it with care” and names both. `view.together` has the numbers.
- Fixed: with Captum installed, `shaky_reasons` and `check_claim` stopped with an error for a PyTorch network when a column held whole numbers.
- Fixed: the page said that “Say it” had not been tested. It has been, now also for networks and texts. [Check a Reason](https://openassure-ai.readthedocs.io/en/latest/check_a_reason.html#what-our-tests-found) has the results, and the two marks that were missed.

## 2.0.0

The first full release. You no longer need `--pre` to install it.

- New: we measured how often “Say it” is right. On real customers and models whose true main reason was known, it was right in 97.3% of 409 cases. [Check a Reason](https://openassure-ai.readthedocs.io/en/latest/check_a_reason.html#what-our-tests-found) has the results and a known limit.
- New: tested on macOS, and on Python 3.14.
- Fixed: in a notebook, `report` and `export_html` showed only the file name. They now show the saved page too.

## 2.0.0rc23

- Changed: every plot now explains its marks when you point at them or tap them. Before, the whole-model plots, **Agreement** and some of the text plots did not.
- New: the documentation is online at [openassure-ai.readthedocs.io](https://openassure-ai.readthedocs.io).
- Changed: the Google Colab notebooks use real public data. There are five: **Start here**, **Explain a credit decision**, **Check a whole model**, **Explain a text** and **Methods and plots**. They replace the three with made-up data.

## 2.0.0rc22

- New: Studio has one simple path. **Decisions** shows first the cases that need a person to look, and folds the rest. **Find an applicant** searches everyone, by name or number. Open a case to see the decision, the verdict and four questions that open plots. **Check someone new** explains a person who is not in the list. **Save a report** saves the page as one file. Start it with `serve_studio(decisions=explore_all(...))`.
- Changed: the other Studio pages are under **More tools**. Studio opens there when no decisions are given. **Portfolio** is gone, because **Model inventory** shows the same models.
- Changed: Studio has no sign-in. It opens in the browser from a private link, which it also prints. Pass `open_browser=False` to only print it.
- Fixed: opening Studio could hang when several requests arrived at once.
- Fixed tabular explanations that picked the first column when multiple reasons tied.
  Claim checks now require a unique leader in all seven tries and a unique largest
  positive swap effect for “Say it”. Reports and overviews show ties explicitly.
- Fixed: a value at the edge of a **Map** plot could be cut off.
- Changed: new pictures of Studio and the reports.
- New: a documentation site, in `docs`. Every example on it runs when the site is built, so the results shown are real. Its Python API pages describe every public function and class. It is not online yet.
- Changed: every public function and class has a description in plain words, also shown by `help()`. The main ones list each option.
- Changed: the README is shorter and starts with `explore`.
- Changed: the older guides are shorter. The architecture page is gone; what was still current in it is in the other guides.

## 2.0.0rc21

- Changed: naming a plot, as in `case.why(plot="bars")`, now shows only that plot. Before, it opened that plot but still showed buttons for the others. Name no plot to get the buttons.
- Changed: `check_claim` labels its extra detail "See all 7 tries".
- Changed: the plots for one decision or one text show the value on each bar, such as +27 or −8, and explain each mark in plain words when you point at it or tap it. Before, only Steps in Shaky Reasons did. Steps in Why is now drawn the same way, as connected steps.

## 2.0.0rc20

- New: `case.check_claim()` checks whether you can say a decision was mainly because of one detail. The verdict is **Say it**, **Say it with care**, **Do not say it** or **Too close to call**, with the checks behind it. Name a detail to check a reason someone else gave. How often "Say it" is right has not been tested yet.
- Changed: when `case.report()` includes Shaky Reasons, "What moved the score" shows ranked bars, so the steps are drawn once.
- New: Shaky Reasons has a **Steps** plot, and it is the first one shown. It goes from the average to this case like a waterfall plot, but only the part of each step that was there in all 7 tries is solid. Each step explains itself when you point at it or tap it.
- Fixed: Shaky Reasons and `overview.main_reasons()` gave the wrong advice when the decision itself changed on asking again. They said to name more than one reason, though some of those were reasons for the opposite decision. These cases are now **Too close to call**, with advice to have a person review them. The view has a new `result`, and the table from `main_reasons()` has a new `result` column. The opening line of `case.report()` follows the same check: it names one reason only when that reason is steady. `steady` works as before, except that a case whose decision changed is never steady.

## 2.0.0rc19

- New: `explore` shows one decision from four sides. **Why** shows what moved the score. **Shaky Reasons** asks again to see whether the main reason holds up. **Second Opinion** compares two methods. **Tipping Points** finds what would flip the decision. Each has a choice of plots, and `case.report()` writes a page that needs no code to read. See `docs/views.md`.
- New: `explore_text` explains one text. **Why** highlights the words that moved the answer, **Shaky Reasons** says whether one word can be named as the main reason, **Second Opinion** compares two methods, and **Tipping Points** finds the words that flip it. It takes Hugging Face classifiers and scikit-learn text pipelines.
- New: `explore_all` shows what a model relies on across many cases. **Which details matter most?** ranks them with SHAP and, when you give the real outcomes, permutation importance. **Main reasons** shows what decisions came down to, and marks the reasons that change when asked again.
- New: Integrated Gradients for PyTorch table models and text networks, through Captum. It needs the new `captum` extra. `TorchTableAdapter` takes an `encode` step, so these models can start from tables with words and missing values.
- New: `exact_shapley` gives exact reasons for up to 12 columns.
- The `captum` extra is not part of `all`, because Captum installs Pillow, which has a security problem with no fix yet (CVE-2026-137940). It needs PyTorch 2.3 or later.
- Added a notebook for the four views.

## 2.0.0rc18

- Explanations now compare a case with up to 200 past cases, picked at random from all the ones you give. Before, only the first 32 to 40 were used, without saying so. On sorted data that could skew every explanation. **Values will change if you pass more than 32 past cases.** This covers SHAP, the exact method, interactions, regression and `TabularBinding`.
- Results record how many past cases were used (`background_rows`) and given (`background_given`), and the HTML report says so.
- `max_background` can be up to 200 everywhere. A lower number is faster but gives less steady reasons.
- A `TabularBinding` with more than 32 past cases gets a new alignment identity, so its results are not compared with earlier monitoring records.

## 2.0.0rc17

- Studio's example button now fills in realistic inputs. It is called **Fill with typical values** for one case and **Fill with made-up rows** for a table. `TabularBinding.describe()` gives an `example` summary for each column. It is `None`, and the button is hidden, when a model has fewer than 10 background rows. See the Studio guide for what this shows of the background data.
- The starter Studio models now have 32 background rows instead of one.
- The report's table of alternatives lists only what changes, with the current score and the goal. The JSON report is unchanged.
- Added two notebooks that run on Google Colab: a quick start and the lending decision, step by step. See `notebooks/`.
- A report on the last line of a notebook cell now appears on the page.
- Tested on Python 3.13, and with the versions Google Colab uses.

## 2.0.0rc16

- Tables can now hold words and missing values. This covers SHAP, the exact method, interactions, regression, global sensitivity, what-if search, quality tests, `TabularBinding` and the local API. LIME accepts words, but not missing numbers.
- `TabularBinding` takes `categories` and `allow_missing`. `describe()` lists each column's kind and choices.
- `stability` changes only numeric values that are present, and says so when there are none.
- Studio's form has a drop-down for word columns and accepts missing values. Its CSV box accepts words, quotes and empty cells, and names the row and column that has a problem.
- SHAP now gives the same answer every time for the same inputs. Before, repeated runs could differ noticeably on models with many columns. It also samples more as columns grow; set `max_evals` to change this. SHAP values will differ slightly from earlier versions.
- `TabularBinding` accepts up to 100 columns and chooses the method when `methods` is not given: exact for up to 8 columns, SHAP above that.
- Studio is easier to use with more than 10 columns: find an input by name, scroll inputs without losing the Run button, and see the top 10 features first. Printed reports still list every feature.
- Tested with XGBoost, including word columns, missing values, several classes and regression.
- Tested with LightGBM, in a separate CI job because its current release has an unfixed vulnerability. See the README's known limits.
- Tested with Hugging Face text classifiers (BERT, DistilBERT, RoBERTa) and image classifiers (ViT, ResNet), and with a trained sentiment model.
- Added a lending example that follows one made-up loan decision from model to report. See `docs/lending.md`.
- Added `shap_regression` for regression models with many columns.
- First version prepared for PyPI: `pip install openassureai`.
- SHAP no longer prints a progress bar.
- Results and identities for tables that hold only numbers are unchanged.

## 2.0.0rc15

- Renamed from OpenXAI Kit to OpenAssure AI. Import `openassureai` instead of `openxai_kit`.
- Separated the library from the service code.
- Added a free, single-user Studio: `openassureai.studio`.
- Moved `TabularBinding` to `openassureai.binding` and evidence checking to `openassureai.evidence`.
- Evidence schema names changed. Evidence signed before the rename must be issued again.
- Studio can use a server's sign-in page and session cookie. Local Studio still uses its token.
- Screens and reports show the full product name, OpenAssure AI.
- Fixed the Studio name wrapping in the sidebar. The browser check now covers it.
