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

## Pre-quantized downloads

At `quantize` 4 or 8, the loader automatically resolves to
`MLXBits/krea-2-mlx-q4`/`-q8` instead of downloading the full bf16 original
from `krea/Krea-2-Turbo` and quantizing it locally — confirmed genuinely
compatible (not guessed from a naming convention) via the repo's own
weight-index metadata (`quantization_level`, `mflux_version: "0.18.0"`) and
README, which explicitly documents it was saved with `mflux` itself. This
also sidesteps `krea/Krea-2-Turbo`'s HF gating (manual "request access"
approval) for the common quantized tiers, since the MLXBits mirrors are not
gated. A different community repo (`SceneWorks/krea-2-turbo-mlx`) was
checked and rejected — it's a `diffusers`-format pipeline export
(`Krea2Transformer2DModel`/`Krea2Pipeline`), a different weight-key schema
than this pack's `mflux`-based loader expects, so it is **not** wired in.
Setting `custom_model_path` explicitly always overrides this. The ComfyUI
console prints which path was taken.

**Known mflux/pre-quantized-repo mismatch, and how this pack works around
it**: mflux 0.18.1's `Krea2WeightDefinition` hardcodes the transformer
component's weight filename as a single literal `turbo.safetensors`, and its
own `get_download_patterns()` only ever fetches that exact filename. The
MLXBits repos above ship the transformer as root-level numbered shards
instead (`0.safetensors`..`N.safetensors` + `model.safetensors.index.json`),
so a plain, un-patched download never produces a `turbo.safetensors` and
`Krea2Initializer` fails with `FileNotFoundError: Missing specified weight
files ... ['turbo.safetensors']` before generation ever runs — a real,
reproducible bug against the actually-installed mflux version, not something
fixable in mflux from this pack. The loader now works around it:
`_ensure_turbo_safetensors()` (`nodes/loaders.py`) does its own narrowly
-scoped `snapshot_download` for the root-level shards (mflux's own
restrictive `allow_patterns` never fetches them), then merges them via
`mlx.load`/`mx.save_safetensors` into a `turbo.safetensors` file inside the
same HF cache snapshot directory. One-time and idempotent per snapshot —
once present, mflux's own loader finds it via the literal filename on every
subsequent load. Verified end-to-end (pipeline load + real generation)
against the actually-installed mflux 0.18.1.

## Combining with comfyui-zimage-mlx

Krea-2 alone only does first-pass text-to-image. To reproduce the CUDA
"Krea2 + ZImage enhancer" two-pass workflow, install
[comfyui-zimage-mlx](https://github.com/vrgamegirl19/comfyui-zimage-mlx)
alongside this pack and, in the graph, connect `Krea2Generate`'s `IMAGE`
output into a `ZImageGenerate` node's `image` input for the img2img refine
pass. No special combiner node is needed — both packs speak plain ComfyUI
`IMAGE` tensors.

## Example workflow

[`examples/krea2_mlx_text_to_image.json`](examples/krea2_mlx_text_to_image.json) —
a minimal `Krea2ModelLoader` → `Krea2Generate` → `PreviewImage` graph using
the pre-quantized 8-bit build. Load it in ComfyUI via **Workflow → Open** (or
drag the file onto the canvas).

![Krea-2 MLX example workflow](examples/krea2_mlx_workflow_screenshot.png)

Ran end-to-end via direct Python calls against the real installed package
(pipeline load + generation, mirroring this repo's own "layer 1" testing
methodology) after the `turbo.safetensors` merge fix above:

![Krea-2 MLX example output](examples/krea2_mlx_text_to_image_output.png)

## Notes

- Only one pipeline is cached at a time — loading a new model evicts the
  previous one.
- `image_strength`'s direction has not been independently re-verified for
  Krea-2. In the sibling `comfyui-flux2klein-mlx` pack, this parameter turned
  out inverted from the usual img2img convention (higher = closer to source,
  fewer denoise steps used) — confirm actual behavior here before trusting
  the direction.
