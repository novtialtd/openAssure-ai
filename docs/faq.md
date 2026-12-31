# FAQ

## Why do SHAP and LIME give different reasons?

They ask different questions. SHAP shares the score out between the details. LIME explains a simpler copy of the model near this case. `case.second_opinion()` shows where they agree. If they do not, check the fit shown under LIME first.

## Does “Steady” mean the decision is fair?

No. It means the main reason stayed the same when we asked again. It says nothing about whether the decision is fair, correct or legal.

## What does “Too close to call” mean?

The score is so near the limit that a small change gave the other decision. Any reason would be a reason for a decision that may not hold. A person should review the case.

## Why does LIME refuse my data?

LIME cannot use missing numbers. Use SHAP or Exact Shapley instead.

## Why is there no steps plot for LIME?

The steps go from the average to this case's score. LIME's reasons do not add up to the score, so they cannot be drawn that way.

## How large can my model be?

Up to 100 columns with SHAP and 12 with Exact Shapley. In Studio, Exact Shapley takes up to 8.

## How many past cases should I give?

Give all you have. 200 are picked at random to compare with, and the 7 tries use other past cases as well. Give 800 or more if you can. With fewer, those groups overlap and the check is weaker.

## Why did my explanation change after an update?

Read the [changelog](https://github.com/novtialtd/openAssure-ai/blob/main/CHANGELOG.md), which says when values will change. New versions of your model's own library and of SHAP can also change them slightly.

## Can it explain ChatGPT or Claude?

No. It explains models that give a score or pick one answer.

## Is my data sent anywhere?

No. Everything runs on your computer. A report contains the case's values, so treat it like the data it came from.

## Is it free?

Yes. The library and Studio are open source under the [MIT licence](https://github.com/novtialtd/openAssure-ai/blob/main/LICENSE). A bundled part of LIME is under [BSD-2-Clause](https://github.com/novtialtd/openAssure-ai/blob/main/LICENSE-LIME.txt).
