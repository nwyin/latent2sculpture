"""Tests for activation extraction (Stage 1)."""

from __future__ import annotations

import numpy as np
import torch

from tests.conftest import TinyTransformer


class TestTinyModelActivations:
    """Test that we can capture activations from a tiny transformer."""

    def test_tiny_model_forward(self, tiny_model):
        """Basic forward pass produces outputs."""
        x = torch.randn(1, 5, 32)  # batch=1, seq=5, d_model=32
        out, hidden_states, attn_weights = tiny_model(x)
        assert out.shape == (1, 5, 32)

    def test_hidden_states_count(self, tiny_model):
        """Hidden states includes embedding + one per layer."""
        x = torch.randn(1, 5, 32)
        _, hidden_states, _ = tiny_model(x)
        # input + 2 layers = 3 hidden states
        assert len(hidden_states) == 3

    def test_hidden_states_shapes(self, tiny_model):
        """Each hidden state has correct shape."""
        x = torch.randn(1, 5, 32)
        _, hidden_states, _ = tiny_model(x)
        for h in hidden_states:
            assert h.shape == (1, 5, 32)

    def test_attention_weights_count(self, tiny_model):
        """One set of attention weights per layer."""
        x = torch.randn(1, 5, 32)
        _, _, attn_weights = tiny_model(x)
        assert len(attn_weights) == 2

    def test_attention_weights_shape(self, tiny_model):
        """Attention weights have (batch, n_heads, seq, seq) shape."""
        x = torch.randn(1, 5, 32)
        _, _, attn_weights = tiny_model(x)
        for w in attn_weights:
            assert w.shape == (1, 2, 5, 5)

    def test_hook_captures_attention_output(self, tiny_model):
        """Forward hooks correctly capture attention module outputs."""
        captured = []
        hooks = []

        for layer in tiny_model.layers:

            def make_hook():
                def hook(module, input, output):
                    # TinyAttention returns (attn_out, attn_weights)
                    captured.append(output[0].detach().cpu().numpy())

                return hook

            h = layer.attn.register_forward_hook(make_hook())
            hooks.append(h)

        x = torch.randn(1, 5, 32)
        tiny_model(x)

        for h in hooks:
            h.remove()

        assert len(captured) == 2
        for arr in captured:
            assert arr.shape == (1, 5, 32)

    def test_residual_stream_from_hidden_states(self, tiny_model):
        """Can extract residual stream (skip embedding layer)."""
        x = torch.randn(1, 5, 32)
        _, hidden_states, _ = tiny_model(x)

        # Skip index 0 (input embedding), keep layers 1..n
        residual = np.stack([h[0].detach().numpy() for h in hidden_states[1:]], axis=0)
        assert residual.shape == (2, 5, 32)  # (n_layers, n_tokens, d_model)


class TestArchitectureDetection:
    """Test auto-detection of model architecture naming patterns."""

    def test_detect_known_architectures(self):
        from latent2sculpture.extract import detect_architecture

        class FakeConfig:
            model_type = "gpt2"

        class FakeModel:
            config = FakeConfig()

        result = detect_architecture(FakeModel())
        assert result["architecture"] == "gpt2"
        assert "transformer.h.{i}" in result["layer_template"]

    def test_detect_llama(self):
        from latent2sculpture.extract import detect_architecture

        class FakeConfig:
            model_type = "llama"

        class FakeModel:
            config = FakeConfig()

        result = detect_architecture(FakeModel())
        assert result["architecture"] == "llama"
        assert "model.layers.{i}" in result["layer_template"]

    def test_unknown_architecture_raises(self):
        import pytest

        from latent2sculpture.extract import detect_architecture

        class FakeConfig:
            model_type = "unknown_arch_xyz"

        class FakeModel:
            config = FakeConfig()

            def named_modules(self):
                return [("layer1", None), ("layer2", None)]

        with pytest.raises(ValueError, match="Unknown model architecture"):
            detect_architecture(FakeModel())
