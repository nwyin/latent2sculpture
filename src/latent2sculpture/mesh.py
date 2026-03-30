"""Stage 3: Convert 3D point clouds to STL meshes via Gaussian KDE + marching cubes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file
from scipy import ndimage


def load_pointcloud(input_path: str | Path) -> tuple[np.ndarray, dict[str, str]]:
    """Load point cloud and metadata from a safetensors file."""
    input_path = str(input_path)
    tensors = load_file(input_path)
    with safe_open(input_path, framework="numpy") as f:
        metadata = f.metadata()
    return tensors["points"], metadata


def compute_density_field(
    points: np.ndarray,
    grid_size: int = 64,
    bandwidth: float | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compute a 3D density field from a point cloud using Gaussian kernel estimation.

    Instead of scipy.stats.gaussian_kde (which evaluates per-query-point and is slow on
    a dense grid), we splat each point onto the voxel grid and convolve with a Gaussian.

    Args:
        points: (N, 3) array of 3D coordinates, expected in [-1, 1].
        grid_size: Resolution of the voxel grid per axis.
        bandwidth: Gaussian kernel bandwidth (std dev in grid units).
            If None, uses Scott's rule: N^(-1/7) * grid_size * 0.5.

    Returns:
        Tuple of (density_field, (x_coords, y_coords, z_coords)).
        density_field has shape (grid_size, grid_size, grid_size).
    """
    n_points = points.shape[0]

    # Pad slightly beyond [-1, 1] so edge points aren't clipped
    pad = 0.1
    lo, hi = -1.0 - pad, 1.0 + pad

    x_coords = np.linspace(lo, hi, grid_size)
    y_coords = np.linspace(lo, hi, grid_size)
    z_coords = np.linspace(lo, hi, grid_size)

    # Voxel size
    voxel_size = (hi - lo) / (grid_size - 1)

    # Map points to grid indices (continuous)
    grid_points = (points - lo) / voxel_size  # (N, 3) in [0, grid_size-1]

    # Splat points onto grid using nearest voxel
    density = np.zeros((grid_size, grid_size, grid_size), dtype=np.float64)
    indices = np.clip(np.round(grid_points).astype(int), 0, grid_size - 1)
    for idx in indices:
        density[idx[0], idx[1], idx[2]] += 1.0

    # Compute bandwidth using Scott's rule if not specified
    if bandwidth is None:
        bandwidth = max(1.0, n_points ** (-1.0 / 7.0) * grid_size * 0.5)

    # Convolve with Gaussian kernel
    density = ndimage.gaussian_filter(density, sigma=bandwidth)

    return density, (x_coords, y_coords, z_coords)


def extract_mesh(
    density: np.ndarray,
    coords: tuple[np.ndarray, np.ndarray, np.ndarray],
    iso_level: float = 0.5,
):
    """Extract an isosurface from a density field using marching cubes.

    Args:
        density: 3D density field array.
        coords: Tuple of (x, y, z) coordinate arrays for the grid axes.
        iso_level: Threshold level, as a fraction of the density range (0-1).

    Returns:
        trimesh.Trimesh object.
    """
    import trimesh
    from skimage.measure import marching_cubes

    # Compute absolute threshold from relative iso_level
    d_min, d_max = density.min(), density.max()
    if d_max - d_min < 1e-10:
        raise ValueError("Density field is uniform — cannot extract isosurface. Try a wider bandwidth or more points.")
    threshold = d_min + iso_level * (d_max - d_min)

    verts, faces, normals, _ = marching_cubes(density, level=threshold)

    # Map vertices from grid indices back to world coordinates
    x, y, z = coords
    scale = np.array([x[-1] - x[0], y[-1] - y[0], z[-1] - z[0]]) / np.array(density.shape)
    offset = np.array([x[0], y[0], z[0]])
    verts = verts * scale + offset

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)
    return mesh


def cleanup_mesh(mesh):
    """Remove small disconnected components and ensure watertight mesh."""
    # Split into connected components, keep the largest
    components = mesh.split(only_watertight=False)
    if len(components) > 1:
        mesh = max(components, key=lambda c: c.area)

    # Fill holes to make watertight
    mesh.fill_holes()

    return mesh


def generate_mesh(
    input_path: str | Path,
    output_path: str | Path,
    grid_size: int = 64,
    bandwidth: float | None = None,
    iso_level: float = 0.5,
) -> Path:
    """Full meshing pipeline: load point cloud -> density field -> marching cubes -> STL.

    Args:
        input_path: Path to pointcloud.safetensors
        output_path: Path to write sculpture.stl
        grid_size: Voxel grid resolution per axis.
        bandwidth: KDE bandwidth (None for auto via Scott's rule).
        iso_level: Isosurface threshold as fraction of density range (0-1).

    Returns:
        Path to the saved STL file.
    """
    points, metadata = load_pointcloud(input_path)

    density, coords = compute_density_field(points, grid_size=grid_size, bandwidth=bandwidth)
    mesh = extract_mesh(density, coords, iso_level=iso_level)
    mesh = cleanup_mesh(mesh)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_path), file_type="stl")
    return output_path
