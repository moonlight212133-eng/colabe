"""Colab-friendly LTX-Video image-to-video studio."""

from __future__ import annotations

import gc
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any


MODEL_ID = "Lightricks/LTX-Video"
DEFAULT_NEGATIVE_PROMPT = "worst quality, blurry, jittery, distorted"


def _configure_logging() -> tuple[logging.Logger, Path]:
    log_dir = Path("/content/logs") if Path("/content").is_dir() else Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "ltx_video_studio.log"

    logger = logging.getLogger("ltx_video_studio")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
        logger.addHandler(file_handler)
    return logger, log_path


LOGGER, LOG_PATH = _configure_logging()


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
    LOGGER.info("Checking runtime and importing model dependencies.")
    try:
        import torch
        from diffusers import LTXImageToVideoPipeline
        from transformers import BitsAndBytesConfig, T5EncoderModel
    except Exception:
        LOGGER.exception("Could not import model dependencies.")
        raise

    if not torch.cuda.is_available():
        LOGGER.error("No CUDA GPU is available.")
        raise RuntimeError("Enable a GPU in Colab: Runtime > Change runtime type.")

    device = torch.cuda.get_device_properties(0)
    LOGGER.info(
        "Using GPU %s (%.2f GiB VRAM); loading model %s.",
        device.name,
        device.total_memory / 1024**3,
        MODEL_ID,
    )
    try:
        token = _get_hf_token()
        LOGGER.info("Loading 8-bit text encoder.")
        text_encoder = T5EncoderModel.from_pretrained(
            MODEL_ID,
            subfolder="text_encoder",
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            dtype=torch.float16,
            low_cpu_mem_usage=True,
            token=token,
        )

        LOGGER.info("Loading video pipeline.")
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
        LOGGER.info("Model loaded and configured successfully.")
        return pipeline
    except Exception:
        LOGGER.exception("Model loading failed.")
        raise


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

    LOGGER.info(
        "Starting video generation: resolution=%sx%s, frames=%s, steps=%s, seed=%s.",
        width,
        height,
        frames,
        steps,
        seed,
    )
    if width <= 0 or height <= 0 or width % 32 or height % 32:
        LOGGER.error("Invalid resolution: %sx%s.", width, height)
        raise ValueError("Width and height must be positive multiples of 32.")
    if frames < 1 or (frames - 1) % 8:
        LOGGER.error("Invalid frame count: %s.", frames)
        raise ValueError("Frame count must be 8n+1, for example 25, 33, or 49.")
    if steps < 1 or fps < 1:
        LOGGER.error("Invalid generation settings: steps=%s, fps=%s.", steps, fps)
        raise ValueError("Steps and FPS must be positive.")

    LOGGER.info("Opening input image: %s.", image_path)
    output_dir = Path("/content") if Path("/content").is_dir() else Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"video_{time.time_ns()}.mp4"

    try:
        with Image.open(image_path) as source_image:
            image = _fit_image(source_image, width, height)
        LOGGER.info("Input image prepared; running model inference.")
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
        LOGGER.info("Inference finished; exporting video to %s.", output_path)
        export_to_video(result, str(output_path), fps=fps)
        LOGGER.info("Video generation completed: %s.", output_path)
        return output_path
    except torch.cuda.OutOfMemoryError as error:
        LOGGER.exception("GPU ran out of memory during video generation.")
        raise RuntimeError(
            "GPU ran out of memory. Reduce the resolution or frame count and retry."
        ) from error
    except Exception:
        LOGGER.exception("Video generation or export failed.")
        raise
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        LOGGER.debug("Released temporary GPU and Python memory.")


def _save_videos_to_drive() -> None:
    from google.colab import drive

    LOGGER.info("Mounting Google Drive to save generated videos.")
    drive.mount("/content/drive")
    destination = Path("/content/drive/MyDrive/LTX_Videos")
    destination.mkdir(parents=True, exist_ok=True)
    copied = 0
    for video_path in Path("/content").glob("video_*.mp4"):
        shutil.copy2(video_path, destination / video_path.name)
        copied += 1
    LOGGER.info("Copied %s video(s) to %s.", copied, destination)


def launch(save_to_drive: bool = False) -> None:
    import ipywidgets as widgets
    from IPython.display import FileLink, Video, clear_output, display

    LOGGER.info("Starting LTX-Video Studio.")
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
            try:
                uploaded = uploader.value
                if not uploaded:
                    LOGGER.warning("Generation requested without an uploaded image.")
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
            except Exception as error:
                LOGGER.exception("Generate button workflow failed.")
                print(f"Error: {type(error).__name__}: {error}")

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
    LOGGER.info("Studio ready. Log file: %s.", LOG_PATH)
    display(FileLink(str(LOG_PATH)))
