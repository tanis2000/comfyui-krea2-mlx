import json
import os
import platform
import re

import folder_paths
from comfy_api.latest import io

from ..nodes_registry import comfy_node

MODEL_CHOICES = [
    "krea2",
]

QUANTIZE_CHOICES = ["none", "8", "4"]

# MLXBits/krea-2-mlx-q8 and -q4 are genuine mflux-native pre-quantized
# exports -- confirmed via their own weight-index metadata
# ({"quantization_level": "8"/"4", "mflux_version": "0.18.0"}) and README
# (library_name: mflux, base_model: krea/Krea-2-Turbo, usage example using
# mflux-generate-krea2), not guessed from a naming convention. A separate
# repo (SceneWorks/krea-2-turbo-mlx) was checked and rejected: it's a
# diffusers-native pipeline export (Krea2Transformer2DModel, diffusers
# library tags) with a different weight-key schema than mflux's own Krea2
# loader expects, so it is NOT wired in here. Using these avoids downloading
# krea/Krea-2-Turbo's full bf16 original (which also requires HF-gated
# access approval, see MLX_INTEGRATION_NOTES.md) and quantizing locally.
_PREQUANTIZED_REPO_MAP = {
    ("krea2", "8"): "MLXBits/krea-2-mlx-q8",
    ("krea2", "4"): "MLXBits/krea-2-mlx-q4",
}


def _resolve_prequantized_repo(model_name: str, quantize: str) -> str | None:
    return _PREQUANTIZED_REPO_MAP.get((model_name, quantize))


def _log_resolved_source(model_name: str, quantize: str, custom_model_path: str, resolved_path: str | None) -> None:
    if custom_model_path.strip():
        source = f"custom_model_path override: {resolved_path}"
    elif resolved_path:
        source = f"pre-quantized: {resolved_path}"
    else:
        source = f"original checkpoint for '{model_name}' (bf16, quantizing locally to {quantize})"
    print(f"[comfyui-krea2-mlx] model_name={model_name!r} quantize={quantize!r} -> {source}", flush=True)


_PIPELINE_CACHE = {}


def _check_apple_silicon():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError(
            "comfyui-krea2-mlx requires Apple Silicon (macOS + arm64). "
            "MLX has no CUDA/Windows/Linux backend."
        )


def _quantize_arg(quantize: str):
    return None if quantize == "none" else int(quantize)


def _parse_loras(raw: str) -> tuple[list[str], list[float]]:
    """Parses `name:strength` lines (or a JSON list of {name/path, strength})
    into (lora_paths, lora_scales) for mflux's constructor kwargs. Resolves
    bare ComfyUI lora filenames via folder_paths (same "loras" folder/registry
    CUDA workflows already use). Values that are already absolute paths are
    passed through unresolved (power-user override)."""
    text = str(raw or "").strip()
    if not text:
        return [], []

    parsed = None
    try:
        parsed = json.loads(text)
    except Exception:
        pass

    entries = []
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                name = str(item.get("name") or item.get("path") or "").strip()
                strength = item.get("strength", 1.0)
            else:
                name = str(item or "").strip()
                strength = 1.0
            if name and name != "[none]":
                entries.append((name, strength))
    else:
        for line in re.split(r"[\r\n]+", text):
            line = line.strip()
            if not line or line == "[none]":
                continue
            if ":" in line:
                name, _, strength_text = line.rpartition(":")
                try:
                    strength = float(strength_text)
                except ValueError:
                    name, strength = line, 1.0
            else:
                name, strength = line, 1.0
            name = name.strip()
            if name:
                entries.append((name, strength))

    paths, scales = [], []
    for name, strength in entries:
        resolved = name if os.path.isabs(name) else folder_paths.get_full_path("loras", name)
        paths.append(resolved or name)
        scales.append(float(strength))
    return paths, scales


@comfy_node(name="Krea2ModelLoader", description="Krea-2 MLX Model Loader")
class Krea2ModelLoader(io.ComfyNode):
    """Load a Krea-2 MLX pipeline for text-to-image / img2img."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Krea2ModelLoader",
            category="Krea2MLX",
            inputs=[
                io.Combo.Input("model_name", options=MODEL_CHOICES),
                io.Combo.Input("quantize", options=QUANTIZE_CHOICES, default="8"),
                io.String.Input(
                    "custom_model_path",
                    default="",
                    optional=True,
                    tooltip="Overrides model_name if set (local path or HF repo id).",
                ),
                io.String.Input(
                    "loras",
                    multiline=True,
                    default="",
                    optional=True,
                    tooltip="One LoRA per line: 'name.safetensors:0.8' (strength optional, "
                    "defaults to 1.0), or a JSON list of {name, strength}. Names are "
                    "resolved against ComfyUI's loras folder.",
                ),
            ],
            outputs=[
                io.Custom("KREA2_PIPELINE").Output(display_name="pipeline"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model_name: str,
        quantize: str,
        custom_model_path: str = "",
        loras: str = "",
    ) -> io.NodeOutput:
        _check_apple_silicon()
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.krea2.variants.txt2img.krea2 import Krea2

        resolved_path = custom_model_path.strip() or _resolve_prequantized_repo(model_name, quantize)
        _log_resolved_source(model_name, quantize, custom_model_path, resolved_path)
        lora_paths, lora_scales = _parse_loras(loras)
        cache_key = (model_name, quantize, resolved_path, tuple(zip(lora_paths, lora_scales)))
        cached = _PIPELINE_CACHE.get(cache_key)
        if cached is not None:
            return io.NodeOutput(cached)

        pipeline = Krea2(
            model_config=ModelConfig.from_name(model_name),
            quantize=_quantize_arg(quantize),
            model_path=resolved_path,
            lora_paths=lora_paths or None,
            lora_scales=lora_scales or None,
        )

        _PIPELINE_CACHE.clear()
        _PIPELINE_CACHE[cache_key] = pipeline
        return io.NodeOutput(pipeline)
