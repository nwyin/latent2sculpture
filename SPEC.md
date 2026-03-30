# latent2sculpture

Turn language model activations into 3D-printable sculptures. Pass a concept ("justice is the foundation of civilization") through a transformer, capture internal activations across all layers, reduce to 3D coordinates, and generate a mesh.

## Architecture

```
prompt ──> [extract] ──> activations.safetensors ──> [reduce] ──> pointcloud.safetensors ──> [mesh] ──> sculpture.stl
              │                                        │                                      │
          Modal GPU                                 Local                                   Local
         (inference)                            (dim reduction)                        (marching cubes)
```

Three stage commands, each reading the previous stage's output from disk. This enables:
- Re-running reduction/meshing without re-running inference
- Experimenting with different params at each stage independently
- Caching expensive GPU inference results

## Stage 1: `extract` — Activation Capture

**Run on**: Modal (GPU, always — no local fallback)

**Input**: `--prompt "justice is the foundation of civilization" --model gpt2`

**Output**: `activations.safetensors` containing:
- `attention_output` tensor: shape `(n_layers, n_tokens, d_model)` — output of multi-head attention post-projection
- `attention_weights` tensor: shape `(n_layers, n_heads, n_tokens, n_tokens)` — raw attention affinities (captured for future use, not consumed by `reduce` in v1)
- `residual_stream` tensor: shape `(n_layers, n_tokens, d_model)` — full residual after attention + MLP
- Metadata in safetensors header dict: model name, prompt text, token strings (JSON-encoded), layer count

**Implementation**:
- Use HuggingFace `transformers` with `output_hidden_states=True` and `output_attentions=True` in the forward call — this works across all HuggingFace model architectures without manual hook registration
- For attention output (post-projection), register forward hooks. Use auto-detection: inspect the model class and match against known layer-naming patterns (GPT2: `transformer.h[i].attn`, LLaMA/Mistral: `model.layers[i].self_attn`). Fail with a clear error listing the model's named modules if architecture is unknown.
- Model-agnostic: accept any HuggingFace model ID via `--model`
- Start with `gpt2` (12 layers, 768-dim, 12 heads) for development

**Important**: Prompts should be sentences or paragraphs, not single words. A single word like "justice" produces only ~30 points (2-3 tokens x 12 layers), which is too sparse for interesting geometry. A sentence like "justice is the foundation of civilization" gives ~120+ points.

**Modal setup**:
- Single `@modal.function` that loads model, runs inference, returns activations
- GPU: A10G sufficient for models up to ~7B
- Cache model weights in Modal volume to avoid re-downloading

### Alternative activation targets (future exploration)
- **MLP outputs only**: isolate the "knowledge retrieval" component
- **Attention heads individually**: one point cloud per head, compare head specialization
- **Key/Query/Value vectors**: capture the raw QKV before attention computation
- **Layer norm outputs**: pre/post layer norm activations to see normalization effects
- **Embedding layer**: initial token embeddings before any transformer layers

## Stage 2: `reduce` — Dimensionality Reduction

**Run on**: Local (CPU)

**Input**: `activations.safetensors` + `--method pca --activation-type residual_stream`

**Output**: `pointcloud.safetensors` containing:
- `points` tensor: shape `(n_points, 3)` — 3D coordinates
- Metadata in header: method used, activation type, original shape, explained variance (for PCA)

**Supported activation types for v1**: `residual_stream` and `attention_output` only. Both have shape `(n_layers, n_tokens, d_model)` which reshapes cleanly to `(n_layers * n_tokens, d_model)` — one point per token per layer.

**Not supported in v1**: `attention_weights` — 4D tensor `(n_layers, n_heads, n_tokens, n_tokens)` needs special handling. Captured in extract for future use.

### Attention weights reduction strategies (future exploration)
- **Flatten heads + tokens**: reshape to `(n_layers, n_heads * n_tokens * n_tokens)`, each layer becomes one high-dimensional point
- **One point per head per layer**: compute a summary statistic (entropy, mean, max) of each `(n_tokens, n_tokens)` matrix, giving `(n_layers * n_heads)` scalar features to cluster
- **Flatten to 2D**: reshape to `(n_layers * n_heads, n_tokens * n_tokens)`, treat each head-layer combo as a high-dim point

**Aggregation**: One point per token per layer. For GPT-2 with a 10-token prompt: 12 layers x 10 tokens = 120 points.

**Supported methods** (via `--method` flag):
| Method | Library | Notes |
|--------|---------|-------|
| `pca` | scikit-learn | Fast, deterministic, linear. Top 3 components = X/Y/Z. Reports explained variance ratio. |
| `tsne` | scikit-learn | Non-linear, preserves local structure. `perplexity` tunable. Non-deterministic. |
| `umap` | umap-learn | Non-linear, preserves local + global structure. `n_neighbors` and `min_dist` tunable. |

**Point cloud normalization**: After reduction, normalize all coordinates to `[-1, 1]` range so downstream meshing has consistent scale regardless of activation magnitudes.

### Alternative aggregation strategies (future exploration)
- **Mean-pool tokens per layer**: average all token vectors per layer. One point per layer. Captures layer-level concept evolution. Produces sparser but more interpretable clouds.
- **Last token per layer**: use only the final token's activation (autoregressive "conclusion" at each depth). Common in LLM interpretability work.
- **Max-pool tokens per layer**: take the max activation across tokens. Highlights the most activated token at each depth.
- **Concatenate then reduce**: flatten all activations into one large matrix, reduce globally. Loses layer structure but may reveal cross-layer patterns.

## Stage 3: `mesh` — Surface Reconstruction

**Run on**: Local (CPU)

**Input**: `pointcloud.safetensors` + `--grid-size 64 --bandwidth 0.3 --iso-level 0.5`

**Output**: `sculpture.stl`

**Pipeline**:
1. **Density field estimation**: Gaussian KDE over the 3D point cloud. Bandwidth controls smoothness.
2. **Voxelization**: Evaluate KDE on a regular 3D grid of size `--grid-size` (default 64).
3. **Isosurface extraction**: Marching cubes at `--iso-level` threshold (default 0.5, normalized to density range).
4. **Mesh cleanup**: Remove small disconnected components, ensure watertight manifold.
5. **Export**: Write STL via trimesh.

**Key parameters**:
| Param | Default | Effect |
|-------|---------|--------|
| `--grid-size` | 64 | Voxel grid resolution. 64 = fast iteration, 256 = print quality |
| `--bandwidth` | auto | KDE bandwidth. Auto uses Scott's rule. Lower = more detail, higher = smoother |
| `--iso-level` | 0.5 | Isosurface threshold (0-1, relative to density range). Lower = larger volume |

### Alternative meshing strategies (future exploration)
- **Delaunay triangulation / Alpha shapes**: triangulate point cloud directly. Preserves raw point structure more faithfully. Can produce non-manifold geometry that needs post-processing. Good for sparse, structured clouds.
- **Ball pivoting algorithm (BPA)**: surface reconstruction by rolling a virtual ball over points. Works well for sparse clouds but needs ball-radius tuning. Available in Open3D.
- **Poisson surface reconstruction**: fits an implicit function whose gradient matches estimated normals. Produces very smooth results but requires good normal estimation. Available in Open3D.
- **Convex/Concave hull**: simplest approach — wrap the point cloud. Loses internal structure entirely. Only useful as a baseline.
- **Neural implicit surfaces (future)**: train a small MLP to predict occupancy from coordinates. Overkill for prototype but interesting for artistic control.

### Alternative density field methods (future exploration)
- **Voxel binning**: bin points into 3D grid, count per voxel. Fast and simple but blocky unless grid is very fine. No smoothness control.
- **RBF interpolation**: radial basis functions for smoother interpolation than KDE. More control over kernel shape. Scipy `Rbf` or custom implementation.
- **Distance field**: compute signed distance from each voxel to nearest point. Produces thin shells around the point cloud rather than filled volumes.

## CLI Interface

```bash
# Stage 1: Extract activations (runs on Modal)
python -m latent2sculpture extract \
  --prompt "justice is the foundation of civilization" \
  --model gpt2 \
  --output activations.safetensors

# Stage 2: Reduce to 3D (local)
python -m latent2sculpture reduce \
  --input activations.safetensors \
  --method pca \
  --activation-type residual_stream \
  --output pointcloud.safetensors

# Stage 3: Generate mesh (local)
python -m latent2sculpture mesh \
  --input pointcloud.safetensors \
  --grid-size 128 \
  --bandwidth 0.3 \
  --output sculpture.stl

# Shortcut: full pipeline
python -m latent2sculpture run \
  --prompt "justice is the foundation of civilization" \
  --model gpt2 \
  --method pca \
  --activation-type residual_stream \
  --grid-size 128 \
  --output sculpture.stl
```

## Dependencies

```
transformers       # model loading + inference
torch              # tensor ops
modal              # cloud GPU inference
scikit-learn       # PCA, t-SNE
umap-learn         # UMAP
scipy              # Gaussian KDE, marching cubes
safetensors        # activation/pointcloud serialization
trimesh            # mesh cleanup, validation, STL export
numpy              # array ops
click              # CLI framework
```

## Project Structure

```
src/
  latent2sculpture/
    __init__.py
    __main__.py          # CLI entry point (click)
    extract.py           # Stage 1: activation capture
    reduce.py            # Stage 2: dimensionality reduction
    mesh.py              # Stage 3: point cloud -> STL
    modal_app.py         # Modal app definition + remote function
pyproject.toml
tests/
  test_extract.py        # Test hook registration + activation shapes using tiny 2-layer transformer
  test_reduce.py         # Test each reduction method, output shapes, normalization
  test_mesh.py           # Test density field, marching cubes, STL validity via trimesh
  conftest.py            # Shared fixtures: tiny model, sample activations, sample point clouds
```

## Testing Strategy

- **extract tests**: Create a minimal 2-layer transformer (not GPT-2) locally in the test fixture. Verify that hooks capture the correct tensor shapes. Do NOT call Modal in tests — Modal integration is tested manually.
- **reduce tests**: Use pre-computed activation fixtures (small tensors). Verify each method produces `(N, 3)` output, coordinates are in `[-1, 1]`, metadata is correct.
- **mesh tests**: Use synthetic point clouds (e.g., sphere, random). Verify STL output exists, is valid (watertight, non-degenerate) via trimesh, and grid-size parameter affects resolution.

## Requirements

- R1: `extract` command captures `attention_output`, `attention_weights`, and `residual_stream` from every layer of a HuggingFace transformer model, running on Modal GPU. Uses `output_hidden_states`/`output_attentions` for residual stream and attention weights; uses auto-detected forward hooks for attention output.
- R2: `reduce` command accepts activations (safetensors) and produces a 3D point cloud using PCA, t-SNE, or UMAP (selectable via `--method`). Supports `--activation-type residual_stream` and `--activation-type attention_output` only in v1.
- R3: `mesh` command converts a 3D point cloud to a watertight STL mesh via Gaussian KDE + marching cubes with configurable `--grid-size`, `--bandwidth`, and `--iso-level`
- R4: Each stage reads/writes `.safetensors` files (except mesh which outputs `.stl`) so stages can be run independently
- R5: `run` command chains all three stages end-to-end
- R6: Default model is `gpt2`, activations are one-point-per-token-per-layer
- R7: Point cloud coordinates normalized to `[-1, 1]` before meshing
- R8: Model architecture auto-detection for hook registration — support GPT-2 and LLaMA/Mistral naming patterns, fail with clear error for unknown architectures
- R9: Project uses `src/` layout, Python 3.12, uv for dependency management, pyproject.toml

## Verification

```bash
uv run pytest tests/ -v                                # all tests pass
uvx ruff check src/latent2sculpture/                   # no lint errors
uvx ruff format --check src/latent2sculpture/          # formatting clean
```

## Success Criteria

- All verification commands pass
- `extract` produces correctly-shaped activation tensors for GPT-2 (verified by test with tiny model)
- `reduce` produces `(N, 3)` point clouds in `[-1, 1]` range for PCA, t-SNE, and UMAP (verified by test)
- `mesh` produces a valid, watertight STL file (verified by trimesh validation in test)
- Full `run` command goes from prompt string to `.stl` file on disk
- Pipeline works end-to-end: a sentence prompt through GPT-2 produces a non-degenerate 3D mesh

## Phase 2 Ideas (not in scope for v1)

- `attention_weights` support in `reduce` (see documented strategies above)
- Vertex coloring by layer depth or activation magnitude (OBJ export)
- Web viewer (three.js) for interactive mesh preview
- Jupyter notebook for point cloud exploration
- Alternative meshing strategies (alpha shapes, Poisson, BPA)
- Multi-prompt comparison (overlay or diff sculptures)
- Larger models (LLaMA 3 8B, Mistral 7B)
- Animation: interpolate between two prompts, export frame sequence
- Physical printing pipeline: auto-orient, add supports, estimate print time
- Alternative aggregation strategies (mean-pool, last-token, etc.)
