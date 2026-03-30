"""Stage 2: Dimensionality reduction of activations to 3D point clouds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

SUPPORTED_ACTIVATION_TYPES = ("residual_stream", "attention_output")
SUPPORTED_METHODS = ("pca", "tsne", "umap")


def load_activations(input_path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Load activation tensors and metadata from a safetensors file."""
    input_path = str(input_path)
    tensors = load_file(input_path)
    # safetensors metadata is in the file header
    from safetensors import safe_open

    with safe_open(input_path, framework="numpy") as f:
        metadata = f.metadata()
    return tensors, metadata


def reshape_activations(activations: np.ndarray) -> np.ndarray:
    """Reshape (n_layers, n_tokens, d_model) to (n_layers * n_tokens, d_model).

    One point per token per layer.
    """
    n_layers, n_tokens, d_model = activations.shape
    return activations.reshape(n_layers * n_tokens, d_model)


def reduce_pca(points_nd: np.ndarray) -> tuple[np.ndarray, dict[str, str]]:
    """Reduce to 3D using PCA. Returns (points_3d, extra_metadata)."""
    pca = PCA(n_components=3)
    points_3d = pca.fit_transform(points_nd)
    extra = {
        "explained_variance_ratio": json.dumps(pca.explained_variance_ratio_.tolist()),
    }
    return points_3d, extra


def reduce_tsne(points_nd: np.ndarray, perplexity: float = 30.0) -> tuple[np.ndarray, dict[str, str]]:
    """Reduce to 3D using t-SNE. Returns (points_3d, extra_metadata)."""
    # Perplexity must be less than n_samples
    effective_perplexity = min(perplexity, max(1.0, points_nd.shape[0] - 1))
    tsne = TSNE(n_components=3, perplexity=effective_perplexity, random_state=42)
    points_3d = tsne.fit_transform(points_nd)
    extra = {
        "perplexity": str(effective_perplexity),
        "kl_divergence": str(tsne.kl_divergence_),
    }
    return points_3d, extra


def reduce_umap(points_nd: np.ndarray, n_neighbors: int = 15, min_dist: float = 0.1) -> tuple[np.ndarray, dict[str, str]]:
    """Reduce to 3D using UMAP. Returns (points_3d, extra_metadata)."""
    import umap

    effective_n_neighbors = min(n_neighbors, points_nd.shape[0] - 1)
    reducer = umap.UMAP(n_components=3, n_neighbors=effective_n_neighbors, min_dist=min_dist, random_state=42)
    points_3d = reducer.fit_transform(points_nd)
    extra = {
        "n_neighbors": str(effective_n_neighbors),
        "min_dist": str(min_dist),
    }
    return points_3d, extra


def normalize_points(points: np.ndarray) -> np.ndarray:
    """Normalize point cloud coordinates to [-1, 1] range."""
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    ranges = maxs - mins
    # Avoid division by zero for degenerate dimensions
    ranges[ranges == 0] = 1.0
    return 2.0 * (points - mins) / ranges - 1.0


def reduce_activations(
    input_path: str | Path,
    output_path: str | Path,
    method: str = "pca",
    activation_type: str = "residual_stream",
) -> Path:
    """Load activations, reduce to 3D, normalize, and save point cloud.

    Args:
        input_path: Path to activations.safetensors
        output_path: Path to write pointcloud.safetensors
        method: One of 'pca', 'tsne', 'umap'
        activation_type: One of 'residual_stream', 'attention_output'

    Returns:
        Path to the saved pointcloud file.
    """
    if activation_type not in SUPPORTED_ACTIVATION_TYPES:
        raise ValueError(f"Unsupported activation type: '{activation_type}'. Supported: {SUPPORTED_ACTIVATION_TYPES}")
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method: '{method}'. Supported: {SUPPORTED_METHODS}")

    tensors, metadata = load_activations(input_path)
    activations = tensors[activation_type]
    points_nd = reshape_activations(activations)

    if method == "pca":
        points_3d, extra_meta = reduce_pca(points_nd)
    elif method == "tsne":
        points_3d, extra_meta = reduce_tsne(points_nd)
    elif method == "umap":
        points_3d, extra_meta = reduce_umap(points_nd)

    points_3d = normalize_points(points_3d)

    output_tensors = {"points": points_3d.astype(np.float32)}
    output_metadata = {
        "method": method,
        "activation_type": activation_type,
        "original_shape": json.dumps(list(activations.shape)),
        "n_points": str(points_3d.shape[0]),
        "model_name": metadata.get("model_name", ""),
        "prompt": metadata.get("prompt", ""),
        **extra_meta,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(output_tensors, str(output_path), metadata=output_metadata)
    return output_path
