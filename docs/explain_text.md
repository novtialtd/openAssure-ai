# Explain a Text

`explore_text` shows which words moved a model's answer, by hiding words and asking again.

## A first example

This trains a small model on made-up reviews. Any scikit-learn pipeline that takes a list of texts works the same way.

```{run}
:quiet:
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

places = ["The room", "The staff", "The breakfast", "The pool"]
liked = ["was clean", "was friendly", "was excellent", "made us happy"]
disliked = ["was dirty", "was terrible", "looked terrible", "made us angry"]
reviews = [f"{place} {words}" for words in liked + disliked for place in places]
answers = ["positive"] * 16 + ["negative"] * 16
reader = make_pipeline(CountVectorizer(), LogisticRegression()).fit(reviews, answers)
```

```{run}
from openassureai import explore_text

text = explore_text(reader, "The staff was friendly but the breakfast looked terrible")
text.why(plot="words")
```

Leave out `target`, as here, to explain the model's own answer.

## Choose a view and a plot

| View | Question | Plots |
|---|---|---|
| `text.why()` | Which words moved the answer? | `words` `bars` |
| `text.shaky_reasons()` | Can you name one word as the main reason? | `dots` `ranges` |
| `text.second_opinion()` | Does another method point to the same words? | `sides` `agreement` |
| `text.tipping_points()` | Which words, when hidden, flip the answer? | `one_word` `fewest` |

### Can you name one word?

```{run}
text.shaky_reasons(plot="dots")
```

### What would flip the answer?

```{run}
text.tipping_points(plot="one_word")
```

## Hugging Face models

Load the model and its fast tokenizer yourself. OpenAssure downloads nothing.

```python
case = explore_text(model, "It is hard to find anything bad about this hotel.", tokenizer=tokenizer,
                    classes=["negative", "positive"], target="negative")
case.why()
```

`classes` names the answers in the model's order. BERT, DistilBERT and RoBERTa have been tested.

The `captum` extra adds Integrated Gradients. That also gives you `second_opinion`, which needs two methods.

## What our tests found

The text API measures whether the leading word is **Steady**. See the [current word-count benchmark](check_a_reason.md#text-classifiers) for the rerun on short English texts.

An earlier study tested *Steady* on 800 texts from four public datasets, using simple models whose true main word can be worked out.

- Steady words were right 98.4% of the time (439 of 446). Always trusting the first word was right 82.4% of the time.
- 56% of the texts were steady.
- On one network, DistilBERT, all 47 steady words from 75 short reviews matched a fuller calculation.

All the texts were in English.

## Limits

- `shaky_reasons` needs 5 to 10 words for a network. For other models it needs at least 5, and was tested up to 40.
- Exact Shapley takes up to 10 words, and SHAP up to 100.
- Hidden words are replaced by the network's own blank, or left out for other models. This can leave a sentence nobody would write.
- `tipping_points` is certain to find the fewest words for texts of up to 10 words. For longer ones, the page says when there may be a smaller set.
- A longer text can take about a minute without a graphics card.
- Words must be separated by spaces. Split the words of Chinese and Japanese texts first.
- A report shows the whole text. Check that you may share it.
