# FAQ

## Why do SHAP and LIME give different reasons?

They ask different questions. SHAP shares the score out between the details. LIME explains a simpler copy of the model near this case. `case.second_opinion()` shows where they agree. If they do not, check the fit shown under LIME first.

## Does “Steady” mean the decision is fair?

No. It means the main reason stayed the same when we asked again. It says nothing about whether the decision is fair, correct or legal.

## What does “Too close to call” mean?

At least one trial changed the decision. A small input change can cause a large score change, so the original score can be some distance from the limit. A person should review the case before giving a reason.

## Why does LIME refuse my data?

LIME cannot use missing numbers. Use SHAP or Exact Shapley instead.

## Why is there no steps plot for LIME?

The steps go from the average to this case's score. LIME's reasons do not add up to the score, so they cannot be drawn that way.

## How large can my model be?

Up to 100 columns with SHAP and 12 with Exact Shapley. In Studio, Exact Shapley takes up to 8.

## How many past cases should I give?

Choose past cases that represent the comparison you want to make. The library uses up to 200 for the explanation. With at least 800, the three other samples each use a separate group of 200. With fewer, the groups can overlap.

## Why did my explanation change after an update?

Read the [changelog](https://github.com/novtialtd/openAssure-ai/blob/main/CHANGELOG.md), which says when values will change. New versions of your model's own library and of SHAP can also change them slightly.

## Can it explain ChatGPT or Claude?

No. It explains models that give a score or pick one answer.

## Is my data sent anywhere?

No. Everything runs on your computer. A report contains the case's values, so treat it like the data it came from.

## Is it free?

Yes. OpenAssure AI and Studio are open source under the [MIT licence](https://github.com/novtialtd/openAssure-ai/blob/main/LICENSE). Both run locally and require no commercial subscription or account.

A bundled part of LIME is under [BSD-2-Clause](https://github.com/novtialtd/openAssure-ai/blob/main/LICENSE-LIME.txt).
