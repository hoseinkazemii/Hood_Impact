"""Layers shared by the PhysicsNeMo ports (physicsnemo.nn): the MLP and the activation table.

Ported from NVIDIA PhysicsNeMo 2.3.0 (https://github.com/NVIDIA/physicsnemo).
Copyright NVIDIA CORPORATION & AFFILIATES, Apache License 2.0.
"""
from __future__ import annotations

from torch import Tensor, nn

ACTIVATIONS = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh, "elu": nn.ELU}


def activation(name: str) -> nn.Module:
    if name not in ACTIVATIONS:
        raise ValueError(f"Unknown activation {name!r}; known: {sorted(ACTIVATIONS)}")
    return ACTIVATIONS[name]()


class Mlp(nn.Module):
    """physicsnemo.nn.Mlp without batch norm, spectral norm or Transformer Engine: ``layers`` Sequential."""

    def __init__(self, in_features: int, hidden_features: int | list[int], out_features: int,
                 act_layer: str | type[nn.Module] = "gelu", drop: float = 0.0):
        super().__init__()
        hidden = [hidden_features] if isinstance(hidden_features, int) else list(hidden_features)
        act = activation(act_layer) if isinstance(act_layer, str) else act_layer()
        dims = [in_features, *hidden, out_features]
        layers: list[nn.Module] = []
        for index, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            is_last = index == len(dims) - 2
            layers.append(nn.Linear(in_dim, out_dim))
            if not is_last:
                layers.append(act)
            if drop != 0:
                layers.append(nn.Dropout(drop))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)
