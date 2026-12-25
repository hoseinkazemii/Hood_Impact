"""Transolver (Wu et al., ICML 2024), ported from physicsnemo.models.transolver (PhysicsNeMo 2.3.0).

Physics attention: nodes are softly assigned to ``slice_num`` slices per head, attention
runs among the slice tokens, and the result is broadcast back to the nodes. Only the path
used here is ported: unstructured mesh, no Transformer Engine, no Transolver++ ("plus"),
no time input. Module and parameter names are PhysicsNeMo's, so upstream weights load
unchanged (tests/test_baselines.py compares the outputs with PhysicsNeMo's).

Copyright of the PhysicsNeMo code: NVIDIA CORPORATION & AFFILIATES, Apache License 2.0.
The PhysicsNeMo Transolver is modified from https://github.com/thuml/Transolver, which
carries this notice:

      Copyright (c) 2024 THUML @ Tsinghua University

      Permission is hereby granted, free of charge, to any person obtaining a copy
      of this software and associated documentation files (the "Software"), to deal
      in the Software without restriction, including without limitation the rights
      to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
      copies of the Software, and to permit persons to whom the Software is
      furnished to do so, subject to the following conditions:

      The above copyright notice and this permission notice shall be included in all
      copies or substantial portions of the Software.

      THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
      IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
      FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
      AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
      LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
      OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
      SOFTWARE.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layers import Mlp


def _project_input(x, project_x, heads, dim_head, project_fx=None):
    """(B, N, C) -> (B, N, heads, dim_head) projections, as physics_attention._project_input."""
    px = project_x(x).unflatten(-1, (heads, dim_head))
    if project_fx is None:
        return px
    return px, project_fx(x).unflatten(-1, (heads, dim_head))


def _compute_slices_from_projections(slice_projections, fx, temperature):
    """Slice weights (B, N, H, S) and slice tokens (B, H, S, D); Transolver's softmax path (plus=False)."""
    clamped_temp = torch.clamp(temperature, min=0.5, max=5).to(slice_projections.dtype)
    slice_weights = F.softmax(slice_projections / clamped_temp, dim=-1).to(slice_projections.dtype)
    slice_norm = slice_weights.sum(1) + 0.01
    normed_weights = slice_weights / slice_norm[:, None, :, :]
    slice_token = torch.matmul(normed_weights.permute(0, 2, 3, 1), fx.permute(0, 2, 1, 3))
    return slice_weights, slice_token


class PhysicsAttentionIrregularMesh(nn.Module):
    """Physics attention on an unstructured mesh (physicsnemo.nn.module.physics_attention)."""

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0, slice_num: int = 64):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim, self.dim_head, self.heads = dim, dim_head, heads
        self.scale = dim_head ** -0.5
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.temperature = nn.Parameter(torch.ones([1, 1, heads, 1]) * 0.5)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        torch.nn.init.orthogonal_(self.in_project_slice.weight)
        self.qkv_project = nn.Linear(dim_head, 3 * dim_head, bias=False)
        self.out_linear = nn.Linear(inner_dim, dim)
        self.out_dropout = nn.Dropout(dropout)
        self.in_project_x = nn.Linear(dim, inner_dim)
        self.in_project_fx = nn.Linear(dim, inner_dim)

    def project_input_onto_slices(self, x):
        return _project_input(x, self.in_project_x, self.heads, self.dim_head, self.in_project_fx)

    def _compute_slices_from_projections(self, slice_projections, fx):
        return _compute_slices_from_projections(slice_projections, fx, self.temperature)

    def _compute_slice_attention_sdpa(self, slice_tokens):
        qkv = self.qkv_project(slice_tokens).unflatten(-1, (3, self.dim_head))
        q, k, v = qkv.unbind(3)
        return F.scaled_dot_product_attention(q, k, v, is_causal=False)

    def _project_attention_outputs(self, out_slice_token, slice_weights):
        out_x = torch.einsum("bths,bhsd->bthd", slice_weights, out_slice_token).flatten(-2)
        return self.out_dropout(self.out_linear(out_x))

    def forward(self, x: Tensor) -> Tensor:
        x_mid, fx_mid = self.project_input_onto_slices(x)
        slice_weights, slice_tokens = self._compute_slices_from_projections(self.in_project_slice(x_mid), fx_mid)
        return self._project_attention_outputs(self._compute_slice_attention_sdpa(slice_tokens), slice_weights)


class TransolverBlock(nn.Module):
    def __init__(self, num_heads: int, hidden_dim: int, dropout: float, act: str = "gelu", mlp_ratio: int = 4,
                 last_layer: bool = False, out_dim: int = 1, slice_num: int = 32):
        super().__init__()
        self.last_layer = last_layer
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.Attn = PhysicsAttentionIrregularMesh(hidden_dim, heads=num_heads, dim_head=hidden_dim // num_heads,
                                                  dropout=dropout, slice_num=slice_num)
        self.ln_mlp1 = nn.Sequential(nn.LayerNorm(hidden_dim),
                                     Mlp(hidden_dim, hidden_dim * mlp_ratio, hidden_dim, act_layer=act))
        if last_layer:
            self.ln_mlp2 = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, out_dim))

    def forward(self, fx: Tensor) -> Tensor:
        fx = self.Attn(self.ln_1(fx)) + fx
        fx = self.ln_mlp1(fx) + fx
        return self.ln_mlp2(fx) if self.last_layer else fx


class Transolver(nn.Module):
    """physicsnemo.models.transolver.Transolver on an unstructured mesh (B, N, C_in) -> (B, N, out_dim).

    Upstream concatenates (embedding, fx); here the caller passes that
    concatenation as one input of ``in_dim`` channels.
    """

    def __init__(self, in_dim: int, out_dim: int, n_layers: int = 4, n_hidden: int = 256, dropout: float = 0.0,
                 n_head: int = 8, act: str = "gelu", mlp_ratio: int = 4, slice_num: int = 32):
        super().__init__()
        if n_hidden % n_head:
            raise ValueError(f"Transolver requires n_hidden % n_head == 0; got {n_hidden}, {n_head}")
        if n_layers < 1:
            raise ValueError("Transolver needs at least one layer")
        self.preprocess = Mlp(in_dim, n_hidden * 2, n_hidden, act_layer=act)
        self.n_hidden = n_hidden
        self.blocks = nn.ModuleList([
            TransolverBlock(num_heads=n_head, hidden_dim=n_hidden, dropout=dropout, act=act, mlp_ratio=mlp_ratio,
                            out_dim=out_dim, slice_num=slice_num, last_layer=index == n_layers - 1)
            for index in range(n_layers)
        ])
        self.apply(self._init_weights)  # overrides the orthogonal slice init, as upstream

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        if isinstance(module, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def forward(self, fx: Tensor) -> Tensor:
        fx = self.preprocess(fx)
        for block in self.blocks:
            fx = block(fx)
        return fx
