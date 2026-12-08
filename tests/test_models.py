import numpy as np
import pytest
import torch

from floorplan_seg.inference import predict_probs
from floorplan_seg.models import DiceCELoss, ResNetUNet


@pytest.mark.parametrize("attention", [False, True])
def test_unet_output_shape_and_backward(attention):
    model = ResNetUNet(n_classes=5, encoder="resnet18", pretrained=False, attention=attention)
    x = torch.randn(2, 3, 128, 96)
    y = torch.randint(0, 5, (2, 128, 96))
    logits = model(x)
    assert logits.shape == (2, 5, 128, 96)
    loss = DiceCELoss()(logits, y)
    loss.backward()
    assert torch.isfinite(loss)


def test_tiled_prediction_covers_odd_sizes():
    model = ResNetUNet(n_classes=5, encoder="resnet18", pretrained=False)
    image = np.full((150, 230, 3), 255, np.uint8)
    probs = predict_probs(model, image, tile=128, overlap=32)
    assert probs.shape == (5, 150, 230)
    assert np.allclose(probs.sum(0), 1, atol=1e-4)
