"""Modal app for running model inference on cloud GPUs."""

from __future__ import annotations

import modal

app = modal.App("latent2sculpture")

model_volume = modal.Volume.from_name("latent2sculpture-models", create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "transformers>=4.40", "torch>=2.2", "safetensors>=0.4", "numpy>=1.26", "accelerate>=0.30"
)


@app.function(image=image, gpu="A10G", volumes={"/models": model_volume}, timeout=600)
def extract_on_gpu(prompt: str, model_name: str = "gpt2") -> tuple[dict[str, bytes], dict[str, str]]:
    """Run activation extraction on a Modal GPU.

    Returns serialized numpy arrays (as bytes) and metadata dict.
    We serialize inside Modal to avoid pickling issues with large arrays.
    """
    import io
    import json

    import numpy as np
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Use the volume for caching model weights
    cache_dir = "/models"

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        output_attentions=True,
        output_hidden_states=True,
        device_map="auto",
    )

    # Import extract logic — we inline it here to avoid complex Modal serialization
    import torch

    model.eval()

    # Detect architecture and register hooks for attention output
    model_type = getattr(model.config, "model_type", None)
    patterns = {
        "gpt2": ("transformer.h.{i}", "attn"),
        "llama": ("model.layers.{i}", "self_attn"),
        "mistral": ("model.layers.{i}", "self_attn"),
        "phi": ("model.layers.{i}", "self_attn"),
        "qwen2": ("model.layers.{i}", "self_attn"),
        "gemma": ("model.layers.{i}", "self_attn"),
    }

    if model_type not in patterns:
        raise ValueError(f"Unknown model architecture: {model_type}")

    layer_template, attn_name = patterns[model_type]

    # Get number of layers
    n_layers = None
    for attr in ("n_layer", "num_hidden_layers", "num_layers"):
        if hasattr(model.config, attr):
            n_layers = getattr(model.config, attr)
            break
    if n_layers is None:
        raise ValueError("Cannot determine number of layers")

    attn_outputs = []
    hooks = []

    def get_module(path):
        mod = model
        for part in path.split("."):
            mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
        return mod

    for i in range(n_layers):
        attn_path = f"{layer_template.format(i=i)}.{attn_name}"
        attn_module = get_module(attn_path)

        def make_hook(idx):
            def hook(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                attn_outputs.append(out.detach().cpu().float().numpy())

            return hook

        hooks.append(attn_module.register_forward_hook(make_hook(i)))

    inputs = tokenizer(prompt, return_tensors="pt")
    # Move inputs to same device as model
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    token_strings = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0].cpu())

    with torch.no_grad():
        outputs = model(**inputs)

    for h in hooks:
        h.remove()

    hidden_states = outputs.hidden_states
    residual_stream = np.stack([h[0].cpu().float().numpy() for h in hidden_states[1:]], axis=0)

    attentions = outputs.attentions
    attention_weights = np.stack([a[0].cpu().float().numpy() for a in attentions], axis=0)

    attention_output = np.stack(attn_outputs, axis=0)
    if attention_output.ndim == 4:
        attention_output = attention_output[:, 0, :, :]

    # Serialize arrays to bytes for Modal transport
    serialized = {}
    for name, arr in [
        ("attention_output", attention_output.astype(np.float32)),
        ("attention_weights", attention_weights.astype(np.float32)),
        ("residual_stream", residual_stream.astype(np.float32)),
    ]:
        buf = io.BytesIO()
        np.save(buf, arr)
        serialized[name] = buf.getvalue()

    metadata = {
        "model_name": model_name,
        "prompt": prompt,
        "token_strings": json.dumps(list(token_strings)),
        "n_layers": str(residual_stream.shape[0]),
        "n_tokens": str(residual_stream.shape[1]),
        "d_model": str(residual_stream.shape[2]),
    }

    model_volume.commit()
    return serialized, metadata


def run_extract_modal(prompt: str, model_name: str, output_path: str) -> str:
    """Run extraction on Modal and save results locally as safetensors."""
    import io
    from pathlib import Path

    import numpy as np
    from safetensors.numpy import save_file

    with modal.enable_output():
        with app.run():
            serialized, metadata = extract_on_gpu.remote(prompt, model_name)

    # Deserialize arrays
    tensors = {}
    for name, buf_bytes in serialized.items():
        arr = np.load(io.BytesIO(buf_bytes))
        tensors[name] = arr

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata=metadata)
    return str(out)
