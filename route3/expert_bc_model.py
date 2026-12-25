"""Shared-trunk, per-expert-actuator behavior-cloning model for route3 experts."""
import torch
from torch import nn


class ExpertBC(nn.Module):
    def __init__(self, dims, actions, hidden=128, input_hidden=64):
        super().__init__()
        self.dims = [int(x) for x in dims]
        self.actions = [int(x) for x in actions]
        self.hidden = int(hidden)
        self.input_hidden = int(input_hidden)
        self.inputs = nn.ModuleList([
            nn.Sequential(nn.Linear(d, self.input_hidden), nn.Tanh())
            for d in self.dims
        ])
        self.trunk = nn.Sequential(
            nn.Linear(self.input_hidden, self.hidden), nn.Tanh(),
            nn.Linear(self.hidden, self.hidden), nn.Tanh(),
        )
        self.heads = nn.ModuleList([nn.Linear(self.hidden, a) for a in self.actions])

    def forward(self, expert, x):
        h = self.inputs[int(expert)](x)
        h = self.trunk(h)
        return self.heads[int(expert)](h)

    def config(self):
        return dict(dims=self.dims, actions=self.actions, hidden=self.hidden,
                    input_hidden=self.input_hidden)
