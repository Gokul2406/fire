import torch
from common import SETTINGS, run
from torch import nn


def block(c_in, c_out):
    return nn.Sequential(nn.Conv1d(c_in, c_out, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2))


class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(block(1, 8), block(8, 16), block(16, 32), nn.AdaptiveAvgPool1d(8),
                                 nn.Flatten(), nn.Linear(32 * 8, 1))

    def forward(self, x):  # (N, 500) -> logits (N,)
        return self.net(x.unsqueeze(1)).squeeze(-1)


if __name__ == "__main__":
    torch.manual_seed(SETTINGS["seed"])
    run("CNN", CNN1D())
