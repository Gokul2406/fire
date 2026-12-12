import torch
from common import SETTINGS, run
from torch import nn


class MLP(nn.Module):
    def __init__(self, n_in=500):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):  # (N, 500) -> logits (N,)
        return self.net(x).squeeze(-1)


if __name__ == "__main__":
    torch.manual_seed(SETTINGS["seed"])
    run("MLP", MLP())
