"""Shared test fixtures for latent2sculpture."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.numpy import save_file


class TinyAttention(nn.Module):
    """Minimal attention module for testing hook registration."""

    def __init__(self, d_model: int = 32, n_heads: int = 2):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch, seq, _ = x.shape
        qkv = self.qkv(x).reshape(batch, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each: (batch, seq, n_heads, head_dim)
        q = q.transpose(1, 2)  # (batch, n_heads, seq, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        attn_weights = torch.softmax(attn_weights, dim=-1)
        attn_out = torch.matmul(attn_weights, v)  # (batch, n_heads, seq, head_dim)
        attn_out = attn_out.transpose(1, 2).reshape(batch, seq, self.d_model)
        return self.out_proj(attn_out), attn_weights


class TinyTransformerLayer(nn.Module):
    def __init__(self, d_model: int = 32, n_heads: int = 2):
        super().__init__()
        self.attn = TinyAttention(d_model, n_heads)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Linear(d_model * 4, d_model))
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        attn_out, attn_weights = self.attn(self.ln1(x))
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    """Minimal 2-layer transformer for testing."""

    def __init__(self, d_model: int = 32, n_heads: int = 2, n_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([TinyTransformerLayer(d_model, n_heads) for _ in range(n_layers)])
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers

    def forward(self, x):
        hidden_states = [x]
        all_attn_weights = []
        for layer in self.layers:
            attn_out, attn_weights = layer.attn(layer.ln1(x))
            x = x + attn_out
            x = x + layer.mlp(layer.ln2(x))
            hidden_states.append(x)
            all_attn_weights.append(attn_weights)
        return x, hidden_states, all_attn_weights


@pytest.fixture
def tiny_model():
    """Create a tiny 2-layer transformer for testing."""
    return TinyTransformer(d_model=32, n_heads=2, n_layers=2)


@pytest.fixture
def sample_activations(tmp_path: Path) -> Path:
    """Create a sample activations.safetensors file."""
    n_layers, n_tokens, d_model, n_heads = 4, 8, 64, 4
    rng = np.random.default_rng(42)

    tensors = {
        "attention_output": rng.standard_normal((n_layers, n_tokens, d_model)).astype(np.float32),
        "attention_weights": rng.standard_normal((n_layers, n_heads, n_tokens, n_tokens)).astype(np.float32),
        "residual_stream": rng.standard_normal((n_layers, n_tokens, d_model)).astype(np.float32),
    }
    metadata = {
        "model_name": "test-model",
        "prompt": "test prompt for sculpture",
        "token_strings": json.dumps(["test", "prompt", "for", "sculpture", "Ġis", "Ġgreat", "Ġand", "Ġfun"]),
        "n_layers": str(n_layers),
        "n_tokens": str(n_tokens),
        "d_model": str(d_model),
    }

    path = tmp_path / "activations.safetensors"
    save_file(tensors, str(path), metadata=metadata)
    return path


@pytest.fixture
def sample_pointcloud(tmp_path: Path) -> Path:
    """Create a sample pointcloud.safetensors with a sphere-like distribution."""
    rng = np.random.default_rng(42)
    # Generate points on a noisy sphere for interesting mesh topology
    n_points = 200
    theta = rng.uniform(0, 2 * np.pi, n_points)
    phi = rng.uniform(0, np.pi, n_points)
    r = 0.7 + 0.15 * rng.standard_normal(n_points)

    x = r * np.sin(phi) * np.cos(theta)
    y = r * np.sin(phi) * np.sin(theta)
    z = r * np.cos(phi)

    points = np.stack([x, y, z], axis=1).astype(np.float32)

    metadata = {
        "method": "pca",
        "activation_type": "residual_stream",
        "original_shape": json.dumps([4, 50, 768]),
        "n_points": str(n_points),
        "model_name": "test-model",
        "prompt": "test prompt",
    }

    path = tmp_path / "pointcloud.safetensors"
    save_file({"points": points}, str(path), metadata=metadata)
    return path
