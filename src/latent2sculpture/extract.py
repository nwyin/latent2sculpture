"""Stage 1: Extract activations from a transformer model via forward hooks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class ActivationCapture:
    """Captures activations from transformer attention layers via forward hooks."""

    attention_outputs: list[np.ndarray] = field(default_factory=list)
    attention_weights: list[np.ndarray] = field(default_factory=list)
    residual_stream: list[np.ndarray] = field(default_factory=list)
    _hooks: list[torch.utils.hooks.RemovableHook] = field(default_factory=list)

    def clear(self) -> None:
        self.attention_outputs.clear()
        self.attention_weights.clear()
        self.residual_stream.clear()

    def remove_hooks(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()


def detect_architecture(model) -> dict[str, str]:
    """Auto-detect transformer layer naming patterns.

    Returns dict with keys: 'layer_template', 'attn_module', 'architecture'.
    Raises ValueError for unknown architectures with helpful debug info.
    """
    model_type = getattr(model.config, "model_type", None)

    patterns = {
        "gpt2": {"layer_template": "transformer.h.{i}", "attn_module": "attn", "architecture": "gpt2"},
        "llama": {"layer_template": "model.layers.{i}", "attn_module": "self_attn", "architecture": "llama"},
        "mistral": {"layer_template": "model.layers.{i}", "attn_module": "self_attn", "architecture": "mistral"},
        "phi": {"layer_template": "model.layers.{i}", "attn_module": "self_attn", "architecture": "phi"},
        "qwen2": {"layer_template": "model.layers.{i}", "attn_module": "self_attn", "architecture": "qwen2"},
        "gemma": {"layer_template": "model.layers.{i}", "attn_module": "self_attn", "architecture": "gemma"},
    }

    if model_type in patterns:
        return patterns[model_type]

    # Fallback: try to find attention modules by inspection
    named_modules = {name: mod for name, mod in model.named_modules()}
    module_names = list(named_modules.keys())

    raise ValueError(
        f"Unknown model architecture: model_type='{model_type}'. "
        f"Cannot auto-detect layer naming pattern. "
        f"Top-level modules: {[n for n in module_names if n.count('.') <= 2][:20]}"
    )


def get_num_layers(model) -> int:
    """Get the number of transformer layers from model config."""
    for attr in ("n_layer", "num_hidden_layers", "num_layers"):
        if hasattr(model.config, attr):
            return getattr(model.config, attr)
    raise ValueError(f"Cannot determine number of layers from config: {model.config}")


def _get_nested_module(model, dotted_path: str) -> torch.nn.Module:
    """Retrieve a submodule by dotted path like 'transformer.h.0.attn'."""
    parts = dotted_path.split(".")
    mod = model
    for part in parts:
        if part.isdigit():
            mod = mod[int(part)]
        else:
            mod = getattr(mod, part)
    return mod


def register_hooks(model, capture: ActivationCapture) -> None:
    """Register forward hooks on all attention layers to capture activations."""
    arch = detect_architecture(model)
    n_layers = get_num_layers(model)

    for i in range(n_layers):
        layer_path = arch["layer_template"].format(i=i)
        attn_path = f"{layer_path}.{arch['attn_module']}"

        # Hook on the attention module to capture its output
        attn_module = _get_nested_module(model, attn_path)

        def make_attn_hook(layer_idx):
            def hook(module, input, output):
                # GPT-2 attn returns (attn_output, present, attn_weights) or (attn_output, present)
                # LLaMA/Mistral returns (attn_output, attn_weights, past_key_value)
                if isinstance(output, tuple):
                    attn_out = output[0]
                else:
                    attn_out = output
                capture.attention_outputs.append(attn_out.detach().cpu().numpy())

            return hook

        h = attn_module.register_forward_hook(make_attn_hook(i))
        capture._hooks.append(h)


def extract_activations(
    prompt: str,
    model_name: str = "gpt2",
    model=None,
    tokenizer=None,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Run a prompt through a model and capture activations from all layers.

    Args:
        prompt: Input text to process.
        model_name: HuggingFace model ID.
        model: Pre-loaded model (optional, for testing).
        tokenizer: Pre-loaded tokenizer (optional, for testing).

    Returns:
        Tuple of (tensors_dict, metadata_dict) ready for safetensors serialization.
    """
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(model_name, output_attentions=True, output_hidden_states=True)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    model.eval()
    capture = ActivationCapture()
    register_hooks(model, capture)

    inputs = tokenizer(prompt, return_tensors="pt")
    token_strings = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    with torch.no_grad():
        outputs = model(**inputs)

    capture.remove_hooks()

    # Residual stream from output_hidden_states: tuple of (n_layers+1,) tensors of shape (batch, seq, hidden)
    # Skip the embedding layer (index 0), keep layers 1..n
    hidden_states = outputs.hidden_states
    residual_stream = np.stack([h[0].cpu().numpy() for h in hidden_states[1:]], axis=0)  # (n_layers, n_tokens, d_model)

    # Attention weights from output_attentions: tuple of n_layers tensors of shape (batch, n_heads, seq, seq)
    attentions = outputs.attentions
    attention_weights = np.stack([a[0].cpu().numpy() for a in attentions], axis=0)  # (n_layers, n_heads, n_tokens, n_tokens)

    # Attention outputs from our hooks
    attention_output = np.stack(capture.attention_outputs, axis=0)  # (n_layers, 1, n_tokens, d_model) or (n_layers, n_tokens, d_model)
    # Squeeze batch dimension if present
    if attention_output.ndim == 4:
        attention_output = attention_output[:, 0, :, :]  # (n_layers, n_tokens, d_model)

    n_layers = residual_stream.shape[0]

    tensors = {
        "attention_output": attention_output.astype(np.float32),
        "attention_weights": attention_weights.astype(np.float32),
        "residual_stream": residual_stream.astype(np.float32),
    }

    metadata = {
        "model_name": model_name,
        "prompt": prompt,
        "token_strings": json.dumps(token_strings),
        "n_layers": str(n_layers),
        "n_tokens": str(residual_stream.shape[1]),
        "d_model": str(residual_stream.shape[2]),
    }

    return tensors, metadata


def save_activations(tensors: dict[str, np.ndarray], metadata: dict[str, str], output_path: str | Path) -> Path:
    """Save activation tensors and metadata to a safetensors file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output_path), metadata=metadata)
    return output_path
