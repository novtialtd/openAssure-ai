# Text, images and graphs

These functions change one part of the input at a time and measure how the score moves. A plus sign means the score fell when the part was hidden, so the part had raised it. The effects need not add up to the score.

`predict` is any function that takes a batch of inputs and returns one row of scores for each. For PyTorch models, use the ready-made wrappers.

Say what the scores are with `OutputSpec`: `"probability"`, `"logit"` for raw scores, or `"native"` for anything else.

## Images

This model reads handwritten digits. `explain_image` covers one 2 by 2 patch at a time:

```{run}
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from openassureai import OutputSpec, explain_image

digits = load_digits()
digit_reader = LogisticRegression(max_iter=1000).fit(digits.data / 16, digits.target)

def predict(images):
    return digit_reader.predict_proba(images.reshape(len(images), -1))

image = digits.images[0][:, :, None] / 16      # height, width, channels
result = explain_image(predict, image, target=0, patch_size=(2, 2), outputs=OutputSpec("probability"))
pd.DataFrame([{"patch": part.label, "effect": round(part.delta, 3)} for part in result.summary()[:4]])
```

- `reference` is what a covered patch is replaced with. The usual value is 0. Choose one that means “nothing here” for your images.
- `image_heatmap(result)` spreads the effects over the pixels, ready to draw.
- Prepare the image as your model needs it first. Nothing is resized.

For PyTorch, supply your own trained convolutional network as `network` and an image in the format it expects.
Replace `features.6` with the name of a convolution layer in that network. `grad_cam` gives a heat map from that layer.

```python
from openassureai import TorchVisionAdapter, grad_cam

adapter = TorchVisionAdapter(network, layout="HWC")
heat = grad_cam(adapter, image, target=0, layer="features.6")
```

Its values are relative, from 0 to 1. They are not probabilities.

## Text

[`explore_text`](explain_text.md) is the simple way. `explain_text` works on the numbers a tokenizer gives and lets you choose what a hidden token becomes.
Supply your own trained text classifier as `network` and its matching `tokenizer`. This example assumes a mask token and two output classes in the order `routine`, `review`.

```python
from openassureai import OutputSpec, TorchTextAdapter, explain_text

coded = tokenizer("duplicate invoice verified", return_special_tokens_mask=True)
result = explain_text(
    TorchTextAdapter(network), coded["input_ids"], attention_mask=coded["attention_mask"],
    protected_positions=[i for i, special in enumerate(coded["special_tokens_mask"]) if special],
    labels=tokenizer.convert_ids_to_tokens(coded["input_ids"]),
    reference_token_id=tokenizer.mask_token_id, target="review",
    outputs=OutputSpec("logit", ("routine", "review")))
```

## Graphs

`explain_graph` takes a NetworkX graph. It replaces one node's values, or removes one link, at a time. This toy model adds up the risk around an account:

```{run}
import networkx as nx
import numpy as np
import pandas as pd
from openassureai import explain_graph

accounts = nx.Graph([("Ana", "Ben"), ("Ana", "Cal")])
nx.set_node_attributes(accounts, {"Ana": 0.1, "Ben": 0.9, "Cal": 0.2}, "risk")

def nearby_risk(graph, node):
    return np.array([[graph.nodes[node]["risk"] + sum(graph.nodes[n]["risk"] for n in graph[node])]])

result = explain_graph(nearby_risk, accounts, target=0, target_node="Ana", node_attribute="risk")
pd.DataFrame([{"changed": part.label, "effect": round(part.delta, 3)} for part in result.summary()])
```

Leave out `target_node` if the model scores the whole graph. For PyTorch, use `TorchGraphAdapter`. The graph must have one kind of node and one kind of link.

## Many inputs, and reports

- `aggregate_structured(results)` averages the effects over many inputs.
- `render_structured_html(results)` gives a page, and `structured_report_json(results)` gives data. Both can contain the text or names in the input.

## Limits

- A covered patch or hidden word can make an input the model never saw in training. Check that the replacement makes sense for your model.
- Each part needs one call to the model. `ExplanationBudget` sets how many parts are allowed. The usual limit is 256.
- Not covered: finding or outlining objects in images, video, and models that write text.
