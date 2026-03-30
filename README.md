# latent2sculpture

Turn language model activations into 3D-printable sculptures.

Pass a concept through a transformer, capture the internal activations as the prompt flows through every attention layer, reduce those high-dimensional vectors down to 3D coordinates, and generate a mesh you can view, share, or print.

```
"justice is the foundation       activations        point cloud         sculpture
 of civilization"             (28 layers x 6 tokens  (168 points        (watertight
        │                      x 1536 dims)           in 3D)             STL mesh)
        │                          │                    │                    │
        ▼                          ▼                    ▼                    ▼
   ┌─────────┐              ┌───────────┐         ┌──────────┐       ┌───────────┐
   │ extract  │──────────▶  │  reduce   │────────▶│   mesh   │──────▶│ viewer.html│
   │(Modal GPU)│             │(PCA/UMAP/ │         │(KDE +    │       │(Three.js)  │
   │          │              │ t-SNE)    │         │ marching │       │            │
   └─────────┘              └───────────┘         │ cubes)   │       └───────────┘
                                                  └──────────┘
```

Each stage writes its output to disk (safetensors), so you can re-run downstream stages with different parameters without re-running inference.

## Setup

```bash
git clone https://github.com/nwyin/latent2sculpture.git
cd latent2sculpture
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
```

You'll also need:
- A [Modal](https://modal.com) account with `modal token set` configured (for GPU inference)
- The model you want to use must be accessible on HuggingFace (some like LLaMA are gated)

## Quickstart

### 1. Extract activations

Run a prompt through a model on Modal's GPUs and capture all internal activations:

```bash
uv run latent2sculpture extract \
  --prompt "justice is the foundation of civilization" \
  --model Qwen/Qwen2.5-1.5B \
  --output activations.safetensors
```

This captures three tensors from every layer:
- **residual_stream** — the cumulative representation after each layer (attention + MLP)
- **attention_output** — the raw output of the attention mechanism (pre-accumulation)
- **attention_weights** — token-to-token attention affinities

### 2. Reduce to 3D

Map the high-dimensional activations down to 3D coordinates:

```bash
uv run latent2sculpture reduce \
  --input activations.safetensors \
  --method umap \
  --activation-type residual_stream \
  --output pointcloud.safetensors
```

Methods and what they produce:
- `pca` — linear, deterministic. Tends to produce smooth arcs because the residual stream evolves gradually layer-to-layer. PC1 often captures 95%+ of variance.
- `umap` — non-linear, preserves local+global structure. Breaks the smooth trajectory into clusters. More abstract shapes.
- `tsne` — non-linear, preserves local structure. Produces organic blobby clusters. Good for complex, multi-lobed sculptures.

You can also vary `--activation-type`:
- `residual_stream` — smoother, each layer builds on the last
- `attention_output` — more scattered, captures what attention alone contributes

### 3. Generate mesh

Convert the 3D point cloud into a solid mesh:

```bash
uv run latent2sculpture mesh \
  --input pointcloud.safetensors \
  --grid-size 128 \
  --iso-level 0.3 \
  --output sculpture.stl
```

Key parameters:
- `--grid-size` — voxel resolution. `64` for fast iteration, `256` for print quality
- `--bandwidth` — KDE smoothing. Auto (Scott's rule) by default. Lower = more detail, higher = smoother blobs
- `--iso-level` — isosurface threshold (0-1). Lower = larger/thicker forms, higher = tighter around dense regions

### 4. View

Open `viewer.html` in a browser and drag your `.stl` file onto it. Orbit with mouse, scroll to zoom, shift+drag to pan. Toggle wireframe, cycle colors.

### One-shot

Run the full pipeline in a single command:

```bash
uv run latent2sculpture run \
  --prompt "justice is the foundation of civilization" \
  --model Qwen/Qwen2.5-1.5B \
  --method umap \
  --activation-type attention_output \
  --grid-size 128 \
  --output sculpture.stl
```

## Tips for interesting shapes

- **Use UMAP or t-SNE**, not PCA. PCA on the residual stream produces smooth arcs because ~98% of variance falls on one axis.
- **Use `attention_output`** for more scattered, abstract geometry. The residual stream accumulates smoothly; attention outputs don't.
- **Longer prompts = more points.** "justice" alone gives ~30 points. A full sentence gives 100+. A paragraph gives 500+.
- **Bigger models = more layers = richer topology.** GPT-2 has 12 layers; Qwen2.5-1.5B has 28. Each layer x each token = one point.
- **Lower iso-level** (0.2-0.3) captures more of the density field's structure vs the default 0.5.
- **Try different prompts** for the same model — different concepts produce different activation geometries.

## Supported models

Any HuggingFace causal LM with one of these architectures: GPT-2, LLaMA, Mistral, Phi, Qwen2, Gemma. The model must be accessible (not gated, or you need HF auth configured in Modal).

Tested:
- `gpt2` — 12 layers, 768-dim. Fast, good for iteration.
- `Qwen/Qwen2.5-1.5B` — 28 layers, 1536-dim. Good balance of depth and speed.

## What's in the repo

```
src/latent2sculpture/
  extract.py        activation capture with auto-detected forward hooks
  modal_app.py      Modal GPU function for remote inference
  reduce.py         PCA / t-SNE / UMAP dimensionality reduction
  mesh.py           Gaussian KDE + marching cubes + mesh cleanup
  __main__.py       CLI (click)
tests/              37 tests covering all three stages
viewer.html         drag-and-drop STL viewer (Three.js)
SPEC.md             full technical spec with design decisions
```

## Future directions

See [SPEC.md](SPEC.md) for documented alternatives and phase 2 ideas, including:

- Attention weights reduction (the 4D tensor needs special handling — several strategies documented)
- Alternative meshing: Delaunay/alpha shapes, ball pivoting, Poisson reconstruction, neural implicit surfaces
- Alternative density fields: RBF interpolation, signed distance fields
- Vertex coloring by layer depth or activation magnitude
- Multi-prompt comparison (overlay or diff sculptures)
- Prompt interpolation animation
- Larger models (7B+)
- Physical printing pipeline
