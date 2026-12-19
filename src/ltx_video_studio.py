"""Colab-friendly LTX-Video image-to-video studio."""

from __future__ import annotations

import gc
import os
import shutil
import time
from pathlib import Path
from typing import Any


MODEL_ID = "Lightricks/LTX-Video"
DEFAULT_NEGATIVE_PROMPT = "worst quality, blurry, jittery, distorted"


def _get_hf_token() -> str | None:
    try:
        from google.colab import userdata
    except ImportError:
        return os.environ.get("HF_TOKEN")
    try:
        return userdata.get("HF_TOKEN") or os.environ.get("HF_TOKEN")
    except userdata.SecretNotFoundError:
        return os.environ.get("HF_TOKEN")


def _fit_image(image: Any, width: int, height: int) -> Any:
    from PIL import Image

    image = image.convert("RGB")
    scale = max(width / image.width, height / image.height)
    image = image.resize(
        (round(image.width * scale), round(image.height * scale)),
        Image.Resampling.LANCZOS,
    )
    left = (image.width - width) // 2
    top = (image.height - height) // 2
    return image.crop((left, top, left + width, top + height))


def _load_pipeline() -> Any:
    import torch
    from diffusers import LTXImageToVideoPipeline
    from transformers import BitsAndBytesConfig, T5EncoderModel

    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU in Colab: Runtime > Change runtime type.")

    token = _get_hf_token()
    print("Loading the 8-bit text encoder...")
    text_encoder = T5EncoderModel.from_pretrained(
        MODEL_ID,
        subfolder="text_encoder",
        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        token=token,
    )

    print("Loading the video pipeline...")
    pipeline = LTXImageToVideoPipeline.from_pretrained(
        MODEL_ID,
        text_encoder=text_encoder,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        token=token,
    )
    pipeline.vae.enable_tiling()
    pipeline.vae.enable_slicing()
    pipeline.enable_model_cpu_offload()
    gc.collect()
    torch.cuda.empty_cache()
    return pipeline


def _generate(
    pipeline: Any,
    image_path: str | Path,
    prompt: str,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    width: int = 384,
    height: int = 256,
    frames: int = 25,
    steps: int = 25,
    seed: int = 42,
    fps: int = 24,
) -> Path:
    import torch
    from PIL import Image
    from diffusers.utils import export_to_video

    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError("Width and height must be positive multiples of 32.")
    if frames < 1 or (frames - 1) % 8:
        raise ValueError("Frame count must be 8n+1, for example 25, 33, or 49.")
    if steps < 1 or fps < 1:
        raise ValueError("Steps and FPS must be positive.")

    output_dir = Path("/content") if Path("/content").is_dir() else Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"video_{time.time_ns()}.mp4"

    try:
        with Image.open(image_path) as source_image:
            image = _fit_image(source_image, width, height)
        generator = torch.Generator("cpu").manual_seed(int(seed))
        result = pipeline(
            image=image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_frames=frames,
            num_inference_steps=steps,
            generator=generator,
        ).frames[0]
        export_to_video(result, str(output_path), fps=fps)
        return output_path
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError(
            "GPU ran out of memory. Reduce the resolution or frame count and retry."
        ) from error
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _save_videos_to_drive() -> None:
    from google.colab import drive

    drive.mount("/content/drive")
    destination = Path("/content/drive/MyDrive/LTX_Videos")
    destination.mkdir(parents=True, exist_ok=True)
    for video_path in Path("/content").glob("video_*.mp4"):
        shutil.copy2(video_path, destination / video_path.name)
    print(f"Saved videos to {destination}")


def launch(save_to_drive: bool = False) -> None:
    import ipywidgets as widgets
    from IPython.display import FileLink, Video, clear_output, display

    pipeline = _load_pipeline()
    uploader = widgets.FileUpload(
        accept=".jpg,.jpeg,.png",
        multiple=False,
        description="Upload image",
    )
    prompt = widgets.Textarea(
        value="The subject moves slowly and naturally, cinematic camera motion",
        description="Prompt",
        layout=widgets.Layout(width="650px", height="80px"),
    )
    negative_prompt = widgets.Textarea(
        value=DEFAULT_NEGATIVE_PROMPT,
        description="Negative",
        layout=widgets.Layout(width="650px", height="50px"),
    )
    resolution = widgets.Dropdown(
        options=[
            ("384x256", (384, 256)),
            ("480x320", (480, 320)),
            ("512x320", (512, 320)),
        ],
        value=(384, 256),
        description="Resolution",
    )
    frames = widgets.Dropdown(options=[25, 33, 49], value=25, description="Frames")
    steps = widgets.IntSlider(value=25, min=10, max=40, description="Steps")
    seed = widgets.IntText(value=42, description="Seed")
    generate_button = widgets.Button(
        description="Generate video",
        button_style="success",
    )
    output = widgets.Output()

    def on_generate(_: Any) -> None:
        with output:
            clear_output()
            uploaded = uploader.value
            if not uploaded:
                print("Upload an image first.")
                return

            if isinstance(uploaded, dict):
                item = next(iter(uploaded.values()))
            else:
                item = uploaded[0]
            content = item["content"] if isinstance(item, dict) else item.content
            image_path = Path("/content/input_image.png")
            image_path.write_bytes(bytes(content))

            print("Generating video. This may take several minutes...")
            width, height = resolution.value
            video_path = _generate(
                pipeline,
                image_path,
                prompt.value,
                negative_prompt.value,
                width,
                height,
                frames.value,
                steps.value,
                seed.value,
            )
            clear_output()
            display(Video(str(video_path), embed=True, width=480))
            display(FileLink(str(video_path)))
            print(f"Video saved at {video_path}")
            if save_to_drive:
                _save_videos_to_drive()

    generate_button.on_click(on_generate)
    display(
        widgets.VBox(
            [
                uploader,
                prompt,
                negative_prompt,
                resolution,
                frames,
                steps,
                seed,
                generate_button,
                output,
            ]
        )
    )
