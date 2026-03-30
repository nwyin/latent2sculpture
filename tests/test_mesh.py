"""Tests for mesh generation (Stage 3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from latent2sculpture.mesh import compute_density_field, extract_mesh, generate_mesh


class TestDensityField:
    def test_output_shape(self):
        points = np.random.randn(100, 3).astype(np.float32) * 0.5
        density, coords = compute_density_field(points, grid_size=32)
        assert density.shape == (32, 32, 32)

    def test_coords_shape(self):
        points = np.random.randn(100, 3).astype(np.float32) * 0.5
        _, (x, y, z) = compute_density_field(points, grid_size=32)
        assert x.shape == (32,)
        assert y.shape == (32,)
        assert z.shape == (32,)

    def test_density_is_nonnegative(self):
        points = np.random.randn(100, 3).astype(np.float32) * 0.5
        density, _ = compute_density_field(points, grid_size=32)
        assert np.all(density >= 0)

    def test_density_nonzero_near_points(self):
        """Density should be positive somewhere — the splatting should produce signal."""
        points = np.zeros((10, 3), dtype=np.float32)  # all at origin
        density, _ = compute_density_field(points, grid_size=16, bandwidth=2.0)
        assert density.max() > 0

    def test_bandwidth_affects_smoothness(self):
        rng = np.random.default_rng(42)
        points = rng.standard_normal((50, 3)).astype(np.float32) * 0.5

        density_narrow, _ = compute_density_field(points, grid_size=32, bandwidth=1.0)
        density_wide, _ = compute_density_field(points, grid_size=32, bandwidth=4.0)

        # Wider bandwidth should produce a smoother (lower variance) field
        assert density_wide.var() < density_narrow.var()

    def test_grid_size_affects_resolution(self):
        points = np.random.randn(50, 3).astype(np.float32) * 0.5
        density_lo, _ = compute_density_field(points, grid_size=16)
        density_hi, _ = compute_density_field(points, grid_size=64)
        assert density_lo.shape == (16, 16, 16)
        assert density_hi.shape == (64, 64, 64)


class TestExtractMesh:
    def test_produces_trimesh(self):
        import trimesh

        rng = np.random.default_rng(42)
        points = rng.standard_normal((200, 3)).astype(np.float32) * 0.5
        density, coords = compute_density_field(points, grid_size=32, bandwidth=2.0)
        mesh = extract_mesh(density, coords, iso_level=0.3)
        assert isinstance(mesh, trimesh.Trimesh)
        assert len(mesh.vertices) > 0
        assert len(mesh.faces) > 0

    def test_uniform_density_raises(self):
        density = np.ones((32, 32, 32))
        coords = (np.linspace(-1, 1, 32),) * 3
        with pytest.raises(ValueError, match="uniform"):
            extract_mesh(density, coords)

    def test_iso_level_affects_volume(self):
        rng = np.random.default_rng(42)
        points = rng.standard_normal((200, 3)).astype(np.float32) * 0.5
        density, coords = compute_density_field(points, grid_size=32, bandwidth=2.0)

        mesh_low = extract_mesh(density, coords, iso_level=0.2)
        mesh_high = extract_mesh(density, coords, iso_level=0.6)

        # Lower iso_level = more volume = more vertices
        assert len(mesh_low.vertices) > len(mesh_high.vertices)


class TestGenerateMesh:
    def test_end_to_end(self, sample_pointcloud, tmp_path):
        out = tmp_path / "test.stl"
        result = generate_mesh(sample_pointcloud, out, grid_size=32, bandwidth=2.0, iso_level=0.3)
        assert result.exists()
        assert result.stat().st_size > 0

    def test_stl_is_valid(self, sample_pointcloud, tmp_path):
        import trimesh

        out = tmp_path / "test.stl"
        generate_mesh(sample_pointcloud, out, grid_size=32, bandwidth=2.0, iso_level=0.3)

        mesh = trimesh.load(str(out))
        assert isinstance(mesh, trimesh.Trimesh)
        assert len(mesh.vertices) > 0
        assert len(mesh.faces) > 0

    def test_creates_parent_dirs(self, sample_pointcloud, tmp_path):
        out = tmp_path / "deep" / "nested" / "test.stl"
        generate_mesh(sample_pointcloud, out, grid_size=32, bandwidth=2.0, iso_level=0.3)
        assert out.exists()

    def test_grid_size_parameter(self, sample_pointcloud, tmp_path):
        """Different grid sizes should produce different meshes."""
        out_lo = tmp_path / "lo.stl"
        out_hi = tmp_path / "hi.stl"

        generate_mesh(sample_pointcloud, out_lo, grid_size=16, bandwidth=2.0, iso_level=0.3)
        generate_mesh(sample_pointcloud, out_hi, grid_size=64, bandwidth=2.0, iso_level=0.3)

        # Higher resolution should generally produce a larger file
        assert out_lo.stat().st_size != out_hi.stat().st_size
