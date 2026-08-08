import os
import tempfile

import numpy as np
import torch
from comfy_api.latest import io, ui
from PIL import Image

from ..nodes_registry import comfy_node


def _tensor_to_image_path(image_tensor) -> str:
    array = (image_tensor[0].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    image = Image.fromarray(array)
    handle, path = tempfile.mkstemp(suffix=".png", prefix="krea2_mlx_cond_")
    os.close(handle)
    image.save(path)
    return path


def _pil_to_tensor(image: Image.Image):
    array = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def _save_output(image_tensor, filename_prefix: str, cls) -> io.NodeOutput:
    """Same on-disk convention as the stock SaveImage node (ImageSaveHelper,
    folder_type=output) so ComfyUI's native /history endpoint reports it."""
    results = ui.ImageSaveHelper.save_images(
        image_tensor,
        filename_prefix=filename_prefix,
        folder_type=io.FolderType.output,
        cls=cls,
    )
    return io.NodeOutput(image_tensor, ui=ui.SavedImages(results))


@comfy_node(name="Krea2Generate", description="Krea-2 MLX Generate")
class Krea2Generate(io.ComfyNode):
    """Text-to-image / img2img generation with a Krea-2 MLX pipeline.

    Also usable as the "enhancer" second pass of a Krea-2 + Z-Image chain by
    connecting a Z-Image node's IMAGE output into `image` here (or the
    reverse -- see comfyui-zimage-mlx), since both packs speak plain IMAGE
    tensors and can be chained in either order directly on the graph.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Krea2Generate",
            category="Krea2MLX",
            inputs=[
                io.Custom("KREA2_PIPELINE").Input("pipeline"),
                io.String.Input("prompt", multiline=True, default=""),
                io.String.Input("negative_prompt", multiline=True, default="", optional=True),
                io.Image.Input("image", optional=True),
                io.Int.Input("height", default=1024, min=64, max=2048, step=8),
                io.Int.Input("width", default=1024, min=64, max=2048, step=8),
                io.Int.Input("num_inference_steps", default=8, min=1, max=50),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF),
                io.Float.Input("guidance", default=1.0, min=0.0, max=20.0, step=0.1),
                io.Float.Input(
                    "image_strength",
                    default=0.3,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    tooltip="Only used when `image` is connected (img2img). Not independently "
                    "re-verified for Krea-2 -- Flux2Klein's img2img strength turned out "
                    "inverted from the usual convention (higher = closer to source, fewer "
                    "denoise steps used), confirm this pipeline's actual behavior before "
                    "trusting the direction.",
                ),
                io.String.Input("filename_prefix", default="krea2_mlx/image"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
            outputs=[
                io.Image.Output(),
            ],
        )

    @classmethod
    def execute(
        cls,
        pipeline,
        prompt: str,
        height: int,
        width: int,
        num_inference_steps: int,
        seed: int,
        guidance: float,
        filename_prefix: str,
        negative_prompt: str = "",
        image=None,
        image_strength: float = 0.3,
    ) -> io.NodeOutput:
        image_path = None
        if image is not None:
            image_path = _tensor_to_image_path(image)

        try:
            result = pipeline.generate_image(
                seed=seed,
                prompt=prompt,
                negative_prompt=negative_prompt.strip() or None,
                num_inference_steps=num_inference_steps,
                height=height,
                width=width,
                guidance=guidance,
                image_path=image_path,
                image_strength=image_strength if image_path else None,
            )
        finally:
            if image_path is not None:
                os.remove(image_path)

        return _save_output(_pil_to_tensor(result.image), filename_prefix, cls)
