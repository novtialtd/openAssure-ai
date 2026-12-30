"""Texts read by a Hugging Face network. Nothing is downloaded."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("captum")
from tokenizers import Tokenizer, models, pre_tokenizers, processors  # noqa: E402

from openassureai import explore_text  # noqa: E402

TEXT = "The room, was  awful!"
SPECIAL = ["[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"]


def tokenizer(kind):
    """Splits each word into letters. ``bytes`` keeps the space in front of a word, as RoBERTa does."""
    letters = sorted(set(pre_tokenizers.ByteLevel.alphabet()))
    vocab = {t: i for i, t in enumerate(SPECIAL + letters)}
    tool = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]"))
    tool.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False) if kind == "bytes" else pre_tokenizers.BertPreTokenizer()
    tool.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    return transformers.PreTrainedTokenizerFast(tokenizer_object=tool, pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]",
                                                mask_token="[MASK]", unk_token="[UNK]", model_max_length=64)


def network(answers=2):
    torch.manual_seed(0)
    return transformers.DistilBertForSequenceClassification(transformers.DistilBertConfig(
        vocab_size=300, dim=16, n_layers=2, n_heads=2, hidden_dim=32, num_labels=answers, max_position_embeddings=64))


@pytest.mark.parametrize("kind", ["plain", "bytes"])
def test_every_token_belongs_to_its_own_word(kind):
    tool, model = tokenizer(kind), network()
    model.train()
    case = explore_text(model, TEXT, tokenizer=tool, target="LABEL_1")
    assert case.words == ["The", "room", "was", "awful"] and model.training
    owner = case._reader.owner
    assert owner[0] == owner[-1] == -1 and list(np.unique(owner[1:-1])) == [0, 1, 2, 3] and (np.diff(owner[1:-1]) >= 0).all()
    model.eval()
    ids = np.array(tool(TEXT)["input_ids"])
    with torch.no_grad():
        whole = torch.softmax(model(input_ids=torch.tensor(ids[None])).logits, 1)[0, 1].item()
        ids[owner == 1] = tool.mask_token_id
        without = torch.softmax(model(input_ids=torch.tensor(ids[None])).logits, 1)[0, 1].item()
    assert case.chance == pytest.approx(whole, abs=1e-6)
    assert case.tipping_points().data.set_index("word").chance_without["room"] == pytest.approx(without, abs=1e-6)


def test_both_methods_add_up_and_can_be_compared(tmp_path):
    model = network(3)
    case = explore_text(model, TEXT, tokenizer=tokenizer("plain"), classes=["a", "b", "c"], target="b")
    for method, gap in (("exact", 1e-6), ("integrated_gradients", .005)):
        found = case.explanation(method)
        assert abs(found.baseline + sum(found.values.values()) - found.prediction) <= gap
    assert set(case.data()) == {"word", "exact", "integrated_gradients"}
    view = case.second_opinion()
    assert "Exact Shapley" in view._repr_html_() and len(view.data) == 4
    assert "Does a second method agree?" in case.report(tmp_path / "r.html").read_text(encoding="utf-8")
    assert all(p.grad is None for p in model.parameters())


def test_shaky_reasons_also_tries_other_ways_of_hiding_words():
    tool, model = tokenizer("plain"), network()
    case = explore_text(model, "the room was awful and cold", tokenizer=tool, target="LABEL_1")
    view = case.shaky_reasons()
    assert len(view.data) == 7 and "3 times with other ways of hiding words, and 3 times" in view._repr_html_()
    ways = case._reader.other_ways()
    kept = np.array([[True, True, False, True, True, False], [True] * 6])
    model.eval()
    with torch.no_grad():
        ids = tool("the room awful and", return_tensors="pt")["input_ids"]
        left_out = torch.softmax(model(input_ids=ids).logits, 1)[0].numpy()
    assert ways[2](kept)[0] == pytest.approx(left_out, abs=1e-5)
    for way in ways:
        assert way(kept)[1] == pytest.approx(case._ask(kept)[1], abs=1e-5)  # Nothing hidden: always the same answer.
    assert len({tuple(way(kept)[0].round(7)) for way in ways}) == 3
    with pytest.raises(ValueError, match="only been tested"):
        explore_text(model, "one two " * 6, tokenizer=tool).shaky_reasons()


def test_texts_and_models_that_do_not_fit_are_refused():
    tool = tokenizer("plain")
    with pytest.raises(ValueError, match="tokens long"):
        explore_text(network(), "word " * 40, tokenizer=tool)
    with pytest.raises(ValueError, match="tokenizer="):
        explore_text(network(), TEXT)
    many = network()
    many.config.problem_type = "multi_label_classification"
    with pytest.raises(ValueError, match="one answer"):
        explore_text(many, TEXT, tokenizer=tool)


def test_works_without_captum_and_says_how_to_add_it(monkeypatch):
    monkeypatch.setattr("openassureai.text_case.captum_available", lambda: False)
    case = explore_text(network(), TEXT, tokenizer=tokenizer("plain"), target="LABEL_1")
    assert "openassureai[captum]" in case.why()._body(True) and "openassureai[captum]" not in case.why(method="exact")._body(True)
    with pytest.raises(ValueError, match=r"openassureai\[captum\]"):
        case.second_opinion()
