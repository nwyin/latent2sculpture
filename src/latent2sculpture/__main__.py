"""CLI entry point for latent2sculpture."""

from __future__ import annotations

from pathlib import Path

import click


@click.group()
def cli():
    """Turn language model activations into 3D-printable sculptures."""


@cli.command()
@click.option("--prompt", required=True, help="Text prompt to process through the model.")
@click.option("--model", default="gpt2", show_default=True, help="HuggingFace model ID.")
@click.option("--output", default="activations.safetensors", show_default=True, help="Output path for activations.")
def extract(prompt: str, model: str, output: str):
    """Extract activations from a transformer model (runs on Modal GPU)."""
    from latent2sculpture.modal_app import run_extract_modal

    click.echo(f"Extracting activations from '{model}' on Modal...")
    click.echo(f"Prompt: {prompt!r}")
    out = run_extract_modal(prompt, model, output)
    click.echo(f"Saved activations to {out}")


@cli.command()
@click.option("--input", "input_path", required=True, help="Path to activations.safetensors.")
@click.option("--method", default="pca", type=click.Choice(["pca", "tsne", "umap"]), show_default=True, help="Dimensionality reduction method.")
@click.option(
    "--activation-type",
    default="residual_stream",
    type=click.Choice(["residual_stream", "attention_output"]),
    show_default=True,
    help="Which activation tensor to reduce.",
)
@click.option("--output", default="pointcloud.safetensors", show_default=True, help="Output path for point cloud.")
def reduce(input_path: str, method: str, activation_type: str, output: str):
    """Reduce activations to a 3D point cloud."""
    from latent2sculpture.reduce import reduce_activations

    click.echo(f"Reducing {activation_type} with {method}...")
    out = reduce_activations(input_path, output, method=method, activation_type=activation_type)
    click.echo(f"Saved point cloud to {out}")


@cli.command()
@click.option("--input", "input_path", required=True, help="Path to pointcloud.safetensors.")
@click.option(
    "--strategy",
    default="density",
    type=click.Choice(["density", "skeleton"]),
    show_default=True,
    help="Meshing strategy: 'density' (KDE + marching cubes) or 'skeleton' (branching tubes).",
)
@click.option("--grid-size", default=64, show_default=True, help="Voxel grid resolution (density only).")
@click.option("--bandwidth", default=None, type=float, help="KDE bandwidth, auto if not set (density only).")
@click.option("--iso-level", default=0.5, show_default=True, help="Isosurface threshold 0-1 (density only).")
@click.option("--tube-radius", default=0.02, show_default=True, help="Tube radius (skeleton only).")
@click.option("--k-neighbors", default=6, show_default=True, help="KNN connections per point (skeleton only).")
@click.option("--output", default="sculpture.stl", show_default=True, help="Output path for STL mesh.")
def mesh(
    input_path: str,
    strategy: str,
    grid_size: int,
    bandwidth: float | None,
    iso_level: float,
    tube_radius: float,
    k_neighbors: int,
    output: str,
):
    """Generate a 3D mesh from a point cloud."""
    from latent2sculpture.mesh import generate_mesh

    if strategy == "skeleton":
        click.echo(f"Generating skeleton mesh (tube_radius={tube_radius}, k={k_neighbors})...")
    else:
        click.echo(f"Generating density mesh (grid={grid_size}, bandwidth={'auto' if bandwidth is None else bandwidth}, iso={iso_level})...")
    out = generate_mesh(
        input_path,
        output,
        grid_size=grid_size,
        bandwidth=bandwidth,
        iso_level=iso_level,
        strategy=strategy,
        tube_radius=tube_radius,
        k_neighbors=k_neighbors,
    )
    click.echo(f"Saved mesh to {out}")


@cli.command()
@click.option("--prompt", required=True, help="Text prompt to process.")
@click.option("--model", default="gpt2", show_default=True, help="HuggingFace model ID.")
@click.option("--method", default="pca", type=click.Choice(["pca", "tsne", "umap"]), show_default=True, help="Dimensionality reduction method.")
@click.option(
    "--activation-type",
    default="residual_stream",
    type=click.Choice(["residual_stream", "attention_output"]),
    show_default=True,
    help="Which activation tensor to reduce.",
)
@click.option("--grid-size", default=64, show_default=True, help="Voxel grid resolution per axis.")
@click.option("--bandwidth", default=None, type=float, help="KDE bandwidth (auto if not set).")
@click.option("--iso-level", default=0.5, show_default=True, help="Isosurface threshold (0-1).")
@click.option("--output", default="sculpture.stl", show_default=True, help="Output path for STL mesh.")
def run(prompt: str, model: str, method: str, activation_type: str, grid_size: int, bandwidth: float | None, iso_level: float, output: str):
    """Run the full pipeline: extract -> reduce -> mesh."""
    import tempfile

    from latent2sculpture.mesh import generate_mesh
    from latent2sculpture.modal_app import run_extract_modal
    from latent2sculpture.reduce import reduce_activations

    with tempfile.TemporaryDirectory() as tmpdir:
        act_path = Path(tmpdir) / "activations.safetensors"
        pc_path = Path(tmpdir) / "pointcloud.safetensors"

        click.echo(f"[1/3] Extracting activations from '{model}' on Modal...")
        run_extract_modal(prompt, model, str(act_path))

        click.echo(f"[2/3] Reducing {activation_type} with {method}...")
        reduce_activations(str(act_path), str(pc_path), method=method, activation_type=activation_type)

        click.echo(f"[3/3] Generating mesh (grid={grid_size})...")
        out = generate_mesh(str(pc_path), output, grid_size=grid_size, bandwidth=bandwidth, iso_level=iso_level)

    click.echo(f"Done! Saved sculpture to {out}")


if __name__ == "__main__":
    cli()
