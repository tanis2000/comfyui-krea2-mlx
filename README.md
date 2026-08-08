# comfyui-krea2-mlx

ComfyUI nodes for running **Krea-2** image generation natively on Apple
Silicon, via [MLX](https://github.com/ml-explore/mlx) and
[filipstrand/mflux](https://github.com/filipstrand/mflux) — no CUDA/Windows
backend required.

Wraps mflux's `Krea2` model as a native `io.ComfyNode` (v3 schema) pair
(loader + generate).

## Requirements

- macOS on Apple Silicon (arm64). Every node raises immediately on any other
  platform — there is no CPU/CUDA fallback in this pack.
- Python ≥ 3.10.
- `pip install -r requirements.txt` (`mlx`, `mflux`, `huggingface_hub`).

## Nodes

- **Krea2ModelLoader** → `KREA2_PIPELINE`
  Loads Krea-2 Turbo (`quantize` 4/8/none), optional `custom_model_path`
  override, and optional multiline `loras` (`name.safetensors:0.8` per line,
  or a JSON list of `{name, strength}` — resolved against ComfyUI's `loras`
  folder).
- **Krea2Generate** — text-to-image, or img2img if `image` is connected.
  Accepts `negative_prompt` directly (unlike some other mflux model
  families, Krea-2 does not hard-reject it). Defaults mirror mflux's own
  Krea-2 Turbo CLI defaults: 8 steps, guidance 1.0.

## Combining with comfyui-zimage-mlx

Krea-2 alone only does first-pass text-to-image. To reproduce the CUDA
"Krea2 + ZImage enhancer" two-pass workflow, install
[comfyui-zimage-mlx](https://github.com/vrgamegirl19/comfyui-zimage-mlx)
alongside this pack and, in the graph, connect `Krea2Generate`'s `IMAGE`
output into a `ZImageGenerate` node's `image` input for the img2img refine
pass. No special combiner node is needed — both packs speak plain ComfyUI
`IMAGE` tensors.

## Notes

- Only one pipeline is cached at a time — loading a new model evicts the
  previous one.
- `image_strength`'s direction has not been independently re-verified for
  Krea-2. In the sibling `comfyui-flux2klein-mlx` pack, this parameter turned
  out inverted from the usual img2img convention (higher = closer to source,
  fewer denoise steps used) — confirm actual behavior here before trusting
  the direction.
