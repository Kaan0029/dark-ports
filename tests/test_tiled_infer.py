import numpy as np
import torch

from portsar.train.nearshore import predict_maps


class _Stride32(torch.nn.Module):
    """Stride-32 down/up model: output depends on the /32 grid, like the U-Net."""

    def __init__(self):
        super().__init__()
        self.down = torch.nn.Conv2d(2, 2, 32, stride=32)
        self.local = torch.nn.Conv2d(2, 2, 3, padding=1)

    def forward(self, x):
        y = torch.nn.functional.interpolate(self.down(x), scale_factor=32, mode="nearest")
        return self.local(x) + y


def test_tiled_matches_full_scene():
    torch.manual_seed(0)
    m = _Stride32().eval()
    x = np.random.default_rng(0).normal(size=(2, 300, 410)).astype(np.float32)
    dev = torch.device("cpu")
    full = predict_maps(m, x, dev, 0)
    tiled = predict_maps(m, x, dev, 160, 32)
    assert torch.allclose(full, tiled, atol=1e-2)
