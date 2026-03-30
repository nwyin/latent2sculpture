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


def generate_skeleton_mesh(
    points: np.ndarray,
    tube_radius: float = 0.02,
    k_neighbors: int = 6,
    tube_segments: int = 8,
):
    """Generate a branching mesh by building a graph from the point cloud and tubing edges.

    1. Build a k-nearest-neighbors graph from the 3D points.
    2. Compute a minimum spanning tree — this gives the "skeleton" with natural branching.
    3. Add back some non-tree edges for extra connectivity (controlled by k_neighbors).
    4. Generate a tube (cylinder) mesh along each edge.

    The result is a coral/tree/neural-network-like structure.
    """
    import trimesh
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.spatial import KDTree

    n = points.shape[0]
    effective_k = min(k_neighbors, n - 1)

    # Build KNN graph
    tree = KDTree(points)
    distances, indices = tree.query(points, k=effective_k + 1)  # +1 because first neighbor is self

    # Build sparse distance matrix for MST
    from scipy.sparse import lil_matrix

    graph = lil_matrix((n, n))
    for i in range(n):
        for j_idx in range(1, effective_k + 1):  # skip self
            j = indices[i, j_idx]
            d = distances[i, j_idx]
            graph[i, j] = d
            graph[j, i] = d

    # Minimum spanning tree gives the skeleton
    mst = minimum_spanning_tree(graph.tocsr())
    mst_edges = set()
    rows, cols = mst.nonzero()
    for r, c in zip(rows, cols):
        mst_edges.add((min(r, c), max(r, c)))

    # Add some extra KNN edges beyond MST for richer connectivity
    extra_k = min(3, effective_k)
    all_edges = set(mst_edges)
    for i in range(n):
        for j_idx in range(1, extra_k + 1):
            j = indices[i, j_idx]
            all_edges.add((min(i, j), max(i, j)))

    # Generate tube mesh for each edge
    meshes = []
    for i, j in all_edges:
        p0, p1 = points[i], points[j]
        length = np.linalg.norm(p1 - p0)
        if length < 1e-8:
            continue

        # Create a cylinder along Z axis, then transform
        cyl = trimesh.creation.cylinder(radius=tube_radius, height=length, sections=tube_segments)

        # Compute rotation from Z-axis to edge direction
        direction = (p1 - p0) / length
        z_axis = np.array([0.0, 0.0, 1.0])

        # Rotation matrix from z_axis to direction
        v = np.cross(z_axis, direction)
        s = np.linalg.norm(v)
        c = np.dot(z_axis, direction)

        if s < 1e-8:
            if c > 0:
                rot = np.eye(4)
            else:
                rot = np.eye(4)
                rot[0, 0] = -1
                rot[2, 2] = -1
        else:
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            r_mat = np.eye(3) + vx + vx @ vx * (1 - c) / (s * s)
            rot = np.eye(4)
            rot[:3, :3] = r_mat

        # Translate to midpoint
        midpoint = (p0 + p1) / 2
        rot[:3, 3] = midpoint

        cyl.apply_transform(rot)
        meshes.append(cyl)

    # Add small spheres at each point for smooth joints
    for p in points:
        sphere = trimesh.creation.icosphere(subdivisions=1, radius=tube_radius * 1.3)
        sphere.apply_translation(p)
        meshes.append(sphere)

    combined = trimesh.util.concatenate(meshes)
    return combined


def generate_mesh(
    input_path: str | Path,
    output_path: str | Path,
    grid_size: int = 64,
    bandwidth: float | None = None,
    iso_level: float = 0.5,
    strategy: str = "density",
    tube_radius: float = 0.02,
    k_neighbors: int = 6,
) -> Path:
    """Full meshing pipeline: load point cloud -> mesh -> STL.

    Args:
        input_path: Path to pointcloud.safetensors
        output_path: Path to write sculpture.stl
        grid_size: Voxel grid resolution per axis (density strategy only).
        bandwidth: KDE bandwidth, None for auto (density strategy only).
        iso_level: Isosurface threshold 0-1 (density strategy only).
        strategy: 'density' for KDE + marching cubes, 'skeleton' for branching tubes.
        tube_radius: Radius of skeleton tubes (skeleton strategy only).
        k_neighbors: KNN connections per point (skeleton strategy only).

    Returns:
        Path to the saved STL file.
    """
    points, metadata = load_pointcloud(input_path)

    if strategy == "skeleton":
        mesh = generate_skeleton_mesh(points, tube_radius=tube_radius, k_neighbors=k_neighbors)
    else:
        density, coords = compute_density_field(points, grid_size=grid_size, bandwidth=bandwidth)
        mesh = extract_mesh(density, coords, iso_level=iso_level)
        mesh = cleanup_mesh(mesh)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_path), file_type="stl")
    return output_path
