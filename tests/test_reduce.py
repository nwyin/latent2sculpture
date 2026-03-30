"""Tests for dimensionality reduction (Stage 2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import load_file

from latent2sculpture.reduce import (
    SUPPORTED_ACTIVATION_TYPES,
    SUPPORTED_METHODS,
    normalize_points,
    reduce_activations,
    reshape_activations,
)


class TestReshapeActivations:
    def test_basic_reshape(self):
        arr = np.random.randn(4, 8, 64).astype(np.float32)
        result = reshape_activations(arr)
        assert result.shape == (32, 64)

    def test_preserves_data(self):
        arr = np.arange(24).reshape(2, 3, 4).astype(np.float32)
        result = reshape_activations(arr)
        # First row should be the first token of the first layer
        np.testing.assert_array_equal(result[0], arr[0, 0])
        # Last row should be the last token of the last layer
        np.testing.assert_array_equal(result[-1], arr[-1, -1])


class TestNormalizePoints:
    def test_output_range(self):
        points = np.random.randn(50, 3).astype(np.float32) * 100
        normalized = normalize_points(points)
        assert normalized.min() >= -1.0 - 1e-6
        assert normalized.max() <= 1.0 + 1e-6

    def test_exact_bounds(self):
        points = np.array([[0, 0, 0], [10, 20, 30]], dtype=np.float32)
        normalized = normalize_points(points)
        np.testing.assert_allclose(normalized[0], [-1, -1, -1])
        np.testing.assert_allclose(normalized[1], [1, 1, 1])

    def test_degenerate_dimension(self):
        """When a dimension has zero range, normalization shouldn't crash."""
        points = np.array([[1, 0, 0], [2, 0, 1]], dtype=np.float32)
        normalized = normalize_points(points)
        assert not np.any(np.isnan(normalized))
        assert not np.any(np.isinf(normalized))


class TestReduceActivations:
    def test_pca_output_shape(self, sample_activations, tmp_path):
        out = tmp_path / "pc.safetensors"
        reduce_activations(sample_activations, out, method="pca", activation_type="residual_stream")

        tensors = load_file(str(out))
        points = tensors["points"]
        # 4 layers x 8 tokens = 32 points
        assert points.shape == (32, 3)

    def test_pca_output_range(self, sample_activations, tmp_path):
        out = tmp_path / "pc.safetensors"
        reduce_activations(sample_activations, out, method="pca")

        tensors = load_file(str(out))
        points = tensors["points"]
        assert points.min() >= -1.0 - 1e-6
        assert points.max() <= 1.0 + 1e-6

    def test_pca_metadata(self, sample_activations, tmp_path):
        out = tmp_path / "pc.safetensors"
        reduce_activations(sample_activations, out, method="pca")

        with safe_open(str(out), framework="numpy") as f:
            meta = f.metadata()
        assert meta["method"] == "pca"
        assert meta["activation_type"] == "residual_stream"
        assert "explained_variance_ratio" in meta

    def test_tsne_output(self, sample_activations, tmp_path):
        out = tmp_path / "pc.safetensors"
        reduce_activations(sample_activations, out, method="tsne")

        tensors = load_file(str(out))
        assert tensors["points"].shape == (32, 3)

    def test_umap_output(self, sample_activations, tmp_path):
        out = tmp_path / "pc.safetensors"
        reduce_activations(sample_activations, out, method="umap")

        tensors = load_file(str(out))
        assert tensors["points"].shape == (32, 3)

    def test_attention_output_type(self, sample_activations, tmp_path):
        out = tmp_path / "pc.safetensors"
        reduce_activations(sample_activations, out, method="pca", activation_type="attention_output")

        tensors = load_file(str(out))
        assert tensors["points"].shape == (32, 3)

    def test_unsupported_activation_type(self, sample_activations, tmp_path):
        out = tmp_path / "pc.safetensors"
        with pytest.raises(ValueError, match="Unsupported activation type"):
            reduce_activations(sample_activations, out, activation_type="attention_weights")

    def test_unsupported_method(self, sample_activations, tmp_path):
        out = tmp_path / "pc.safetensors"
        with pytest.raises(ValueError, match="Unsupported method"):
            reduce_activations(sample_activations, out, method="autoencoder")

    def test_creates_parent_dirs(self, sample_activations, tmp_path):
        out = tmp_path / "nested" / "dir" / "pc.safetensors"
        reduce_activations(sample_activations, out, method="pca")
        assert out.exists()
