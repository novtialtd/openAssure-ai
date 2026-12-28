"""Explain a trained Hugging Face sentiment model. Downloads about 270 MB."""

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from openassureai import OutputSpec, TorchTextAdapter, explain_text, structured_report_json

MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"
# Sentence, the label it should get, and the word that should matter most.
CASES = [
    ("the film was wonderful", "POSITIVE", "wonderful"),
    ("the service was terrible", "NEGATIVE", "terrible"),
    ("an awful story from start to finish", "NEGATIVE", "awful"),
    ("we had a delightful evening", "POSITIVE", "delightful"),
]


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, use_safetensors=True)
    model.eval()
    names = tuple(model.config.id2label[i] for i in range(model.config.num_labels))
    failed = []
    for text, label, word in CASES:
        encoding = tokenizer(text, return_special_tokens_mask=True)
        with torch.no_grad():
            logits = model(**tokenizer(text, return_tensors="pt")).logits[0].numpy()
        result = explain_text(
            TorchTextAdapter(model), encoding["input_ids"],
            attention_mask=encoding["attention_mask"],
            protected_positions=[i for i, special in enumerate(encoding["special_tokens_mask"]) if special],
            labels=tokenizer.convert_ids_to_tokens(encoding["input_ids"]),
            reference_token_id=tokenizer.mask_token_id, target=label,
            outputs=OutputSpec("logit", names),
        )
        structured_report_json([result])
        top = result.summary()[0]
        print(f"{text!r}: {names[int(logits.argmax())]}, " + ", ".join(
            f"{c.label} {c.delta:+.2f}" for c in result.summary()))
        assert np.isclose(result.prediction, logits[names.index(label)], atol=1e-4), "Score differs from the model's own"
        if names[int(logits.argmax())] != label or top.label != word or top.delta <= 0:
            failed.append(text)
    if failed:
        raise SystemExit(f"Unexpected explanation for: {failed}")
    print(f"PASS {len(CASES)} sentences")


if __name__ == "__main__":
    main()
