"""Hugging Face classifiers with their real architectures and random weights.

Nothing is downloaded. ``tools/verify_huggingface.py`` checks a trained model.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from openassureai import (OutputSpec, TorchTextAdapter, TorchVisionAdapter, explain_image, explain_text, grad_cam)

SMALL = dict(vocab_size=50, num_labels=3)
TEXT = {
    "bert": lambda: transformers.BertForSequenceClassification(transformers.BertConfig(
        hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, **SMALL)),
    "distilbert": lambda: transformers.DistilBertForSequenceClassification(transformers.DistilBertConfig(
        dim=16, n_layers=2, n_heads=2, hidden_dim=32, **SMALL)),
    "roberta": lambda: transformers.RobertaForSequenceClassification(transformers.RobertaConfig(
        hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, **SMALL)),
}


@pytest.mark.parametrize("name", sorted(TEXT))
def test_text_classifiers(name):
    torch.manual_seed(0)
    model = TEXT[name]()
    model.train()
    ids, mask = [2, 11, 12, 13, 3, 1, 1], [1, 1, 1, 1, 1, 0, 0]  # Two padding tokens.
    names = tuple(model.config.id2label.values())
    result = explain_text(TorchTextAdapter(model), ids, attention_mask=mask, protected_positions=[0, 4],
                          reference_token_id=4, target=names[1], outputs=OutputSpec("logit", names))
    assert model.training  # The adapter turned dropout off, then put training mode back.
    model.eval()

    def direct(tokens):
        with torch.no_grad():
            return model(input_ids=torch.tensor([tokens]), attention_mask=torch.tensor([mask])).logits[0, 1].item()

    assert result.prediction == pytest.approx(direct(ids), abs=1e-5)
    assert [c.coordinates for c in result.components] == [(1, 2), (2, 3), (3, 4)]
    for part in result.components:
        changed = list(ids)
        changed[part.coordinates[0]] = 4
        assert part.delta == pytest.approx(direct(ids) - direct(changed), abs=1e-5)
        assert part.delta != 0


def _images(model):
    torch.manual_seed(0)
    image = np.random.default_rng(0).normal(size=(32, 32, 3)).astype(np.float32)
    adapter = TorchVisionAdapter(model)
    result = explain_image(adapter, image, target=1, patch_size=(16, 16), outputs=OutputSpec("logit"))
    model.eval()

    def direct(x):
        with torch.no_grad():
            return model(pixel_values=torch.tensor(x.transpose(2, 0, 1)[None].copy())).logits[0, 1].item()

    assert result.prediction == pytest.approx(direct(image), abs=1e-5)
    assert len(result.components) == 4
    for part in result.components:
        top, bottom, left, right = part.coordinates
        changed = image.copy()
        changed[top:bottom, left:right] = 0
        assert part.delta == pytest.approx(direct(image) - direct(changed), abs=1e-5)
    return adapter, image


def test_vision_transformer():
    torch.manual_seed(0)
    _images(transformers.ViTForImageClassification(transformers.ViTConfig(
        hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
        image_size=32, patch_size=8, num_labels=3)))


def test_resnet_with_grad_cam():
    torch.manual_seed(0)
    model = transformers.ResNetForImageClassification(transformers.ResNetConfig(
        embedding_size=8, hidden_sizes=[8, 16], depths=[1, 1], layer_type="basic", num_labels=3))
    adapter, image = _images(model)
    layer = "resnet.encoder.stages.1"
    cam = grad_cam(adapter, image, target=1, layer=layer, outputs=OutputSpec("logit"))
    # The same map, computed by hand from the layer's output and its gradient.
    kept = []
    handle = dict(model.named_modules())[layer].register_forward_hook(lambda m, i, out: kept.append(out))
    logits = model(pixel_values=torch.tensor(image.transpose(2, 0, 1)[None].copy())).logits
    handle.remove()
    gradient, = torch.autograd.grad(logits[0, 1], kept[0])
    expected = (gradient.mean((2, 3), keepdim=True) * kept[0]).sum(1)[0].relu().detach().numpy()
    np.testing.assert_allclose(np.array(cam.heatmap) * cam.raw_max, expected, atol=1e-5)
