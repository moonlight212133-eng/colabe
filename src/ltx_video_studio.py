"""Colab-friendly LTX-Video image-to-video studio."""

from __future__ import annotations

import gc
from importlib import metadata
import json
import logging
import os
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator


MODEL_OPTIONS = {
    "svd_xt": {
        "label": "SVD-XT - بديل أخف، بلا وصف نصي (صورة إلى فيديو)",
        "model_id": "stabilityai/stable-video-diffusion-img2vid-xt",
        "supports_prompt": False,
    },
    "ltx_2b_distilled": {
        "label": "LTX-Video 2B distilled - افتراضي، يدعم الوصف النصي",
        "model_id": "Lightricks/LTX-Video",
        "supports_prompt": True,
    },
}
DEFAULT_MODEL_KEY = "ltx_2b_distilled"
MAX_RAM_GIB = 12  # Preventive application budget; not an OS-enforced hard cap.
MODEL_RAM_RESERVE_GIB = {"svd_xt": 6, "ltx_2b_distilled": 9}
INFERENCE_RAM_RESERVE_GIB = 1
SVD_WIDTH = 1024
SVD_HEIGHT = 576
SVD_FRAMES = 25
LTX_DISTILLED_CHECKPOINT = "ltxv-2b-0.9.8-distilled.safetensors"
LTX_DISTILLED_UPSCALER = "ltxv-spatial-upscaler-0.9.8.safetensors"
LTX_DISTILLED_TEXT_ENCODER = "PixArt-alpha/PixArt-XL-2-1024-MS"
LTX_DISTILLED_STEPS = 10
LTX_DISTILLED_FIRST_PASS = {
    "timesteps": [1.0000, 0.9937, 0.9875, 0.9812, 0.9750, 0.9094, 0.7250],
    "guidance_scale": 1,
    "stg_scale": 0,
    "rescaling_scale": 1,
    "skip_block_list": [42],
}
LTX_DISTILLED_SECOND_PASS = {
    "timesteps": [0.9094, 0.7250, 0.4219],
    "guidance_scale": 1,
    "stg_scale": 0,
    "rescaling_scale": 1,
    "skip_block_list": [42],
}
DEFAULT_NEGATIVE_PROMPT = "worst quality, blurry, jittery, distorted"
OUTPUT_DIMENSIONS = {
    "cinema": {"low": (384, 256), "balanced": (480, 320), "high": (576, 384)},
    "wide": {"low": (512, 320), "balanced": (640, 384), "high": (768, 480)},
    "square": {"low": (320, 320), "balanced": (448, 448), "high": (576, 576)},
    "portrait": {"low": (256, 384), "balanced": (320, 480), "high": (384, 576)},
}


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


@contextmanager
def _use_safetensors_pread() -> Iterator[None]:
    """
    Keep safetensors loading on its standard safe_open/from_pretrained path.

    Older code globally monkey-patched safetensors and Diffusers loaders and
    built a full Python dictionary for each checkpoint. That can create large
    host-RAM peaks and affects unrelated model-loading code in the same kernel.
    """
    LOGGER.info(
        "Using the standard safetensors loader (no global loader monkey-patching)."
    )
    yield


def _read_cgroup_memory() -> tuple[str, int, int | None] | None:
    cgroup_files = (
        (
            Path("/sys/fs/cgroup/memory.current"),
            Path("/sys/fs/cgroup/memory.max"),
            "cgroup v2",
        ),
        (
            Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
            Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
            "cgroup v1",
        ),
    )
    for usage_path, limit_path, cgroup_name in cgroup_files:
        if not usage_path.is_file() or not limit_path.is_file():
            continue
        try:
            usage_bytes = int(usage_path.read_text(encoding="utf-8").strip())
            limit_text = limit_path.read_text(encoding="utf-8").strip()
            limit_bytes = None if limit_text == "max" else int(limit_text)
        except (OSError, ValueError) as error:
            LOGGER.warning(
                "Could not read %s memory limits: %s",
                cgroup_name,
                error,
            )
            return None
        if limit_bytes is not None and limit_bytes >= 1 << 60:
            limit_bytes = None
        return cgroup_name, usage_bytes, limit_bytes
    return None


def _check_ram_budget(stage: str, reserve_gib: float = 0) -> None:
    import psutil

    memory = psutil.virtual_memory()
    usage_bytes = max(0, memory.total - memory.available)
    limit_bytes = MAX_RAM_GIB * 1024**3
    source = "host RAM"
    cgroup_memory = _read_cgroup_memory()
    if cgroup_memory is not None:
        cgroup_name, cgroup_usage, cgroup_limit = cgroup_memory
        usage_bytes = max(usage_bytes, cgroup_usage)
        source = f"host RAM/{cgroup_name}"
        if cgroup_limit is not None:
            limit_bytes = min(limit_bytes, cgroup_limit)

    projected_bytes = usage_bytes + int(reserve_gib * 1024**3)
    LOGGER.info(
        "RAM budget %s: %s usage %.2f GiB + %.2f GiB reserved = %.2f GiB / %.2f GiB limit.",
        stage,
        source,
        usage_bytes / 1024**3,
        reserve_gib,
        projected_bytes / 1024**3,
        limit_bytes / 1024**3,
    )
    if projected_bytes > limit_bytes:
        raise MemoryError(
            f"RAM budget exceeded before {stage}: projected usage "
            f"{projected_bytes / 1024**3:.2f} GiB exceeds the "
            f"{limit_bytes / 1024**3:.2f} GiB limit."
        )


def _log_memory_usage(stage: str, torch: Any) -> None:
    import psutil

    memory = psutil.virtual_memory()
    LOGGER.info(
        "RAM %s: host available %.2f/%.2f GiB.",
        stage,
        memory.available / 1024**3,
        memory.total / 1024**3,
    )
    try:
        process_memory = psutil.Process().memory_info()
    except psutil.Error as error:
        LOGGER.warning("Could not read process memory usage: %s", error)
    else:
        LOGGER.info(
            "RAM %s: process RSS %.2f GiB; virtual memory %.2f GiB.",
            stage,
            process_memory.rss / 1024**3,
            process_memory.vms / 1024**3,
        )
    cgroup_memory = _read_cgroup_memory()
    if cgroup_memory is None:
        LOGGER.info("RAM %s: container memory limit is not exposed.", stage)
    else:
        cgroup_name, usage_bytes, limit_bytes = cgroup_memory
        if limit_bytes is None:
            LOGGER.info(
                "RAM %s: %s usage %.2f GiB; no finite container limit reported.",
                stage,
                cgroup_name,
                usage_bytes / 1024**3,
            )
        else:
            LOGGER.info(
                "RAM %s: %s usage %.2f/%.2f GiB; %.2f GiB available.",
                stage,
                cgroup_name,
                usage_bytes / 1024**3,
                limit_bytes / 1024**3,
                max(0, limit_bytes - usage_bytes) / 1024**3,
            )

    if torch.cuda.is_available():
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            LOGGER.info(
                "VRAM %s: device available %.2f/%.2f GiB.",
                stage,
                free_bytes / 1024**3,
                total_bytes / 1024**3,
            )
            LOGGER.info(
                "VRAM %s: process allocated %.2f GiB; reserved %.2f GiB; peak allocated %.2f GiB; peak reserved %.2f GiB.",
                stage,
                torch.cuda.memory_allocated() / 1024**3,
                torch.cuda.memory_reserved() / 1024**3,
                torch.cuda.max_memory_allocated() / 1024**3,
                torch.cuda.max_memory_reserved() / 1024**3,
            )
        except RuntimeError as error:
            LOGGER.warning("Could not read CUDA memory usage: %s", error)


def _validate_loaded_components(
    pipeline: Any,
    component_names: tuple[str, ...],
    expected_device: str | None = None,
) -> None:
    for name in component_names:
        component = getattr(pipeline, name, None)
        parameters = getattr(component, "parameters", None)
        if not callable(parameters):
            raise RuntimeError(
                f"Model component '{name}' is missing loaded weights."
            )
        parameter_count = 0
        meta_parameter_count = 0
        devices = set()
        for parameter in parameters():
            parameter_count += 1
            if parameter.is_meta:
                meta_parameter_count += 1
            else:
                devices.add(parameter.device.type)
        if parameter_count == 0 or meta_parameter_count:
            raise RuntimeError(
                f"Model component '{name}' has no parameters or "
                f"{meta_parameter_count} unloaded meta parameters."
            )
        if expected_device is not None and devices != {expected_device}:
            raise RuntimeError(
                f"Model component '{name}' is on {sorted(devices)}, "
                f"expected only {expected_device}."
            )
        LOGGER.info(
            "Model component verified: %s (%s), parameters=%s, device=%s.",
            name,
            type(component).__name__,
            parameter_count,
            sorted(devices),
        )


class _LTX2BDistilledPipeline:
    def __init__(self, pipeline: Any, device: Any) -> None:
        import torch

        self.pipeline = pipeline
        self.device = device
        original_upsample = pipeline._upsample_latents

        def upsample_with_temporary_gpu(upsampler: Any, latents: Any) -> Any:
            LOGGER.info("Moving the spatial upscaler to GPU for the latent upscaling stage.")
            upsampler.to(device)
            try:
                return original_upsample(upsampler, latents)
            finally:
                upsampler.to("cpu")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                LOGGER.info("Spatial upscaler returned to CPU after latent upscaling.")

        # LTXMultiScalePipeline calls this method with (upsampler, latents).
        # Assigning it on the instance keeps the original pipeline API intact.
        pipeline._upsample_latents = upsample_with_temporary_gpu

    def remove_all_hooks(self) -> None:
        self.pipeline.video_pipeline.remove_all_hooks()

    def __call__(
        self,
        *,
        image: Any,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        num_frames: int,
        num_inference_steps: int,
        generator: Any,
        frame_rate: int,
    ) -> Any:
        import numpy as np
        import torch
        import torch.nn.functional as functional
        from PIL import Image
        from ltx_video.inference import (
            calculate_padding,
            load_image_to_tensor_with_resize_and_crop,
        )
        from ltx_video.pipelines.pipeline_ltx_video import ConditioningItem
        from ltx_video.utils.skip_layer_strategy import SkipLayerStrategy

        if num_inference_steps != LTX_DISTILLED_STEPS:
            raise ValueError(
                f"The distilled LTX recipe uses {LTX_DISTILLED_STEPS} fixed steps."
            )

        padded_height = ((height - 1) // 32 + 1) * 32
        padded_width = ((width - 1) // 32 + 1) * 32
        padded_frames = ((num_frames - 2) // 8 + 1) * 8 + 1
        padding = calculate_padding(height, width, padded_height, padded_width)
        conditioning = load_image_to_tensor_with_resize_and_crop(
            image,
            target_height=height,
            target_width=width,
        )
        conditioning = functional.pad(conditioning, padding)
        conditioning_items = [
            ConditioningItem(
                media_item=conditioning,
                media_frame_number=0,
                conditioning_strength=1.0,
            )
        ]

        # Encode the prompt once. The distilled recipe uses guidance_scale=1,
        # so the negative branch is not used; provide zero negative embeddings
        # rather than spending another T5 pass on an empty negative prompt.
        video_pipeline = self.pipeline.video_pipeline
        (
            prompt_embeds,
            prompt_attention_mask,
            _,
            _,
        ) = video_pipeline.encode_prompt(
            prompt,
            do_classifier_free_guidance=False,
            device=self.device,
            text_encoder_max_tokens=256,
        )
        negative_prompt_embeds = torch.zeros_like(prompt_embeds)
        negative_prompt_attention_mask = torch.zeros_like(prompt_attention_mask)

        result = self.pipeline(
            downscale_factor=0.6666666,
            decode_timestep=0.05,
            decode_noise_scale=0.025,
            stochastic_sampling=False,
            first_pass=LTX_DISTILLED_FIRST_PASS,
            second_pass=LTX_DISTILLED_SECOND_PASS,
            skip_layer_strategy=SkipLayerStrategy.AttentionValues,
            generator=generator,
            output_type="pt",
            callback_on_step_end=None,
            height=padded_height,
            width=padded_width,
            num_frames=padded_frames,
            frame_rate=frame_rate,
            prompt=None,
            prompt_embeds=prompt_embeds,
            prompt_attention_mask=prompt_attention_mask,
            negative_prompt=None,
            negative_prompt_embeds=negative_prompt_embeds,
            negative_prompt_attention_mask=negative_prompt_attention_mask,
            media_items=None,
            conditioning_items=conditioning_items,
            is_video=True,
            vae_per_channel_normalize=True,
            image_cond_noise_scale=0.15,
            mixed_precision=False,
            # Upstream LTX implementation moves the FP16 transformer back
            # to CPU after each denoising pass. The quantized text encoder's
            # wrapper deliberately keeps that one component on CUDA.
            offload_to_cpu=True,
            device=self.device,
            enhance_prompt=False,
        ).images

        pad_left, pad_right, pad_top, pad_bottom = padding
        bottom = -pad_bottom if pad_bottom else result.shape[3]
        right = -pad_right if pad_right else result.shape[4]
        result = result[:, :, :num_frames, pad_top:bottom, pad_left:right]
        frames = []
        for frame in result[0].permute(1, 2, 3, 0).float().cpu().numpy():
            frame_image = Image.fromarray(
                (np.clip(frame, 0, 1) * 255).astype(np.uint8)
            )
            if frame_image.size != (width, height):
                frame_image = frame_image.resize(
                    (width, height),
                    Image.Resampling.LANCZOS,
                )
            frames.append(frame_image)
        return SimpleNamespace(frames=[frames])


def _load_ltx_2b_distilled_pipeline(
    model_id: str,
    token: str | None,
    torch: Any,
) -> _LTX2BDistilledPipeline:
    from huggingface_hub import hf_hub_download

    checkpoint_path = hf_hub_download(
        repo_id=model_id,
        filename=LTX_DISTILLED_CHECKPOINT,
        token=token,
    )
    upscaler_path = hf_hub_download(
        repo_id=model_id,
        filename=LTX_DISTILLED_UPSCALER,
        token=token,
    )
    device = torch.device("cuda")

    with _use_safetensors_pread():
        from safetensors import safe_open
        from transformers import BitsAndBytesConfig, T5EncoderModel, T5Tokenizer
        from ltx_video.models.autoencoders.causal_video_autoencoder import (
            CausalVideoAutoencoder,
        )
        from ltx_video.models.autoencoders.latent_upsampler import LatentUpsampler
        from ltx_video.models.transformers.symmetric_patchifier import (
            SymmetricPatchifier,
        )
        from ltx_video.models.transformers.transformer3d import Transformer3DModel
        from ltx_video.pipelines.pipeline_ltx_video import (
            LTXMultiScalePipeline,
            LTXVideoPipeline,
        )
        from ltx_video.schedulers.rf import RectifiedFlowScheduler

        with safe_open(checkpoint_path, framework="pt", device="cpu") as safe_file:
            metadata = safe_file.metadata() or {}
        checkpoint_config = json.loads(metadata.get("config", "{}"))
        allowed_inference_steps = checkpoint_config.get("allowed_inference_steps")

        LOGGER.info("Loading the 4-bit PixArt text encoder on CUDA.")
        text_encoder = T5EncoderModel.from_pretrained(
            LTX_DISTILLED_TEXT_ENCODER,
            subfolder="text_encoder",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            ),
            torch_dtype=torch.float16,
            device_map={"": "cuda:0"},
            low_cpu_mem_usage=True,
            offload_state_dict=True,
            token=token,
        )
        tokenizer = T5Tokenizer.from_pretrained(
            LTX_DISTILLED_TEXT_ENCODER,
            subfolder="tokenizer",
            token=token,
        )
        vae = CausalVideoAutoencoder.from_pretrained(
            checkpoint_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        transformer = Transformer3DModel.from_pretrained(
            checkpoint_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            offload_state_dict=True,
        )
        scheduler = RectifiedFlowScheduler.from_pretrained(checkpoint_path)
        patchifier = SymmetricPatchifier(patch_size=1)
        vae = vae.to(device)
        transformer = transformer.to(device)

        class ResidentQuantizedTextEncoder(torch.nn.Module):
            def __init__(self, model: Any) -> None:
                super().__init__()
                self.model = model

            def forward(self, *args: Any, **kwargs: Any) -> Any:
                return self.model(*args, **kwargs)

            def to(self, *args: Any, **kwargs: Any) -> Any:
                destination = kwargs.get("device")
                if destination is None and args:
                    destination = args[0]
                if destination is not None:
                    destination_type = torch.device(destination).type
                    if destination_type == "cpu":
                        # bitsandbytes 4-bit modules are intentionally kept on
                        # their CUDA load device. The LTX pipeline's
                        # offload_to_cpu flag still offloads its FP16
                        # transformer after each denoising pass.
                        return self
                    if destination_type != device.type:
                        raise RuntimeError(
                            "The quantized LTX text encoder must remain on CUDA."
                        )
                return self

            def cpu(self) -> Any:
                # nn.Module.cpu() uses _apply() directly rather than calling
                # the overridden .to(); override it to keep 4-bit weights on CUDA.
                return self

            def __getattr__(self, name: str) -> Any:
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    model = super().__getattr__("model")
                    return getattr(model, name)

        text_encoder.eval()
        vae.eval()
        transformer.eval()
        text_encoder = ResidentQuantizedTextEncoder(text_encoder)
        video_pipeline = LTXVideoPipeline(
            transformer=transformer,
            patchifier=patchifier,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=scheduler,
            vae=vae,
            prompt_enhancer_image_caption_model=None,
            prompt_enhancer_image_caption_processor=None,
            prompt_enhancer_llm_model=None,
            prompt_enhancer_llm_tokenizer=None,
            allowed_inference_steps=allowed_inference_steps,
        )
        latent_upsampler = LatentUpsampler.from_pretrained(
            upscaler_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        latent_upsampler.eval()
        pipeline = LTXMultiScalePipeline(
            video_pipeline,
            latent_upsampler=latent_upsampler,
        )

    _validate_loaded_components(
        video_pipeline,
        ("transformer", "text_encoder", "vae"),
    )
    return _LTX2BDistilledPipeline(pipeline, device)


def _log_runtime_versions(torch: Any) -> None:
    packages = (
        "diffusers",
        "accelerate",
        "transformers",
        "safetensors",
        "bitsandbytes",
    )
    package_versions = []
    for package in packages:
        try:
            package_versions.append(f"{package}={metadata.version(package)}")
        except metadata.PackageNotFoundError:
            package_versions.append(f"{package}=not installed")

    LOGGER.info(
        "Runtime versions: Python %s; torch=%s; %s.",
        sys.version.split()[0],
        torch.__version__,
        "; ".join(package_versions),
    )
    LOGGER.info(
        "CUDA runtime: build=%s; allocator configuration=%s.",
        torch.version.cuda,
        os.environ.get("PYTORCH_ALLOC_CONF")
        or os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
        or "default",
    )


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


def _load_pipeline(model_key: str = DEFAULT_MODEL_KEY) -> Any:
    if model_key not in MODEL_OPTIONS:
        raise ValueError(f"Unknown video model: {model_key}")

    os.environ["USE_TF"] = "0"
    model_id = MODEL_OPTIONS[model_key]["model_id"]
    LOGGER.info("Checking runtime and importing model dependencies.")
    LOGGER.info("Transformers TensorFlow integration disabled; this studio uses PyTorch.")
    torch_was_imported = "torch" in sys.modules
    try:
        allocator_variable = (
            "PYTORCH_ALLOC_CONF"
            if "PYTORCH_ALLOC_CONF" in os.environ
            else "PYTORCH_CUDA_ALLOC_CONF"
        )
        allocator_options = [
            option.strip()
            for option in os.environ.get(allocator_variable, "").split(",")
            if option.strip()
        ]
        expandable_option = next(
            (
                index
                for index, option in enumerate(allocator_options)
                if option.split(":", 1)[0].strip() == "expandable_segments"
            ),
            None,
        )
        if expandable_option is None:
            allocator_options.append("expandable_segments:True")
        else:
            allocator_options[expandable_option] = "expandable_segments:True"
        os.environ[allocator_variable] = ",".join(allocator_options)
        LOGGER.info(
            "CUDA allocator configuration: %s=%s.",
            allocator_variable,
            os.environ[allocator_variable],
        )
        if torch_was_imported:
            LOGGER.warning(
                "PyTorch was already imported before allocator configuration; "
                "restart the runtime for this setting to take effect."
            )
        import torch
        if model_key == "svd_xt":
            from diffusers import StableVideoDiffusionPipeline
    except Exception:
        LOGGER.exception("Could not import model dependencies.")
        raise

    _log_runtime_versions(torch)
    if not torch.cuda.is_available():
        LOGGER.error("No CUDA GPU is available.")
        raise RuntimeError("Enable a GPU in Colab: Runtime > Change runtime type.")

    device = torch.cuda.get_device_properties(0)
    LOGGER.info(
        "Using GPU %s (%.2f GiB VRAM, compute capability %s.%s); loading model %s.",
        device.name,
        device.total_memory / 1024**3,
        device.major,
        device.minor,
        model_id,
    )
    _log_memory_usage("before model loading", torch)
    torch.cuda.reset_peak_memory_stats()
    stage_name = "checking RAM budget before model loading"
    stage_started = time.perf_counter()
    try:
        LOGGER.info("Model stage started: %s.", stage_name)
        _check_ram_budget(stage_name, MODEL_RAM_RESERVE_GIB[model_key])
        LOGGER.info(
            "Model stage completed: %s (%.1f sec).",
            stage_name,
            time.perf_counter() - stage_started,
        )
        stage_name = "resolving model credentials"
        stage_started = time.perf_counter()
        LOGGER.info("Model stage started: %s.", stage_name)
        token = _get_hf_token()
        LOGGER.info(
            "Model stage completed: %s (%.1f sec).",
            stage_name,
            time.perf_counter() - stage_started,
        )
        if model_key == "svd_xt":
            stage_name = "downloading and loading SVD-XT fp16 weights on CUDA"
            stage_started = time.perf_counter()
            LOGGER.info(
                "Model stage started: %s (CPU-first loading, fp16, CPU offload).",
                stage_name,
            )
            with _use_safetensors_pread():
                pipeline = StableVideoDiffusionPipeline.from_pretrained(
                    model_id,
                    torch_dtype=torch.float16,
                    variant="fp16",
                    use_safetensors=True,
                    low_cpu_mem_usage=True,
                    token=token,
                )
            _validate_loaded_components(
                pipeline,
                ("image_encoder", "unet", "vae"),
            )
            LOGGER.info(
                "Model stage completed: %s (%.1f sec).",
                stage_name,
                time.perf_counter() - stage_started,
            )
            stage_name = "configuring SVD-XT inference and CPU offload"
            stage_started = time.perf_counter()
            LOGGER.info("Model stage started: %s.", stage_name)
            pipeline.unet.enable_forward_chunking()
            # Install offload hooks while the pipeline is still CPU-resident.
            pipeline.enable_model_cpu_offload()
        else:
            stage_name = (
                "downloading official LTX-Video 2B distilled weights and "
                "loading the pipeline"
            )
            stage_started = time.perf_counter()
            LOGGER.info(
                "Model stage started: %s (fp16, 4-bit text encoder, safetensors backend=pread).",
                stage_name,
            )
            pipeline = _load_ltx_2b_distilled_pipeline(model_id, token, torch)

        LOGGER.info(
            "Model stage completed: %s (%.1f sec).",
            stage_name,
            time.perf_counter() - stage_started,
        )
        stage_name = "releasing temporary memory and checking final usage"
        stage_started = time.perf_counter()
        LOGGER.info("Model stage started: %s.", stage_name)
        collected_objects = gc.collect()
        LOGGER.info("Garbage collector released %s objects.", collected_objects)
        _check_ram_budget("after model loading")
        _log_memory_usage("after pipeline load", torch)
        torch.cuda.empty_cache()
        _log_memory_usage(
            "after SVD CPU offload"
            if model_key == "svd_xt"
            else "after resident LTX setup",
            torch,
        )
        LOGGER.info(
            "Model stage completed: %s (%.1f sec).",
            stage_name,
            time.perf_counter() - stage_started,
        )
        LOGGER.info("Model loaded and configured successfully.")
        return pipeline
    except Exception:
        LOGGER.error(
            "Model loading failed during stage '%s' after %.1f sec.",
            stage_name,
            time.perf_counter() - stage_started,
        )
        _log_memory_usage("after model loading failure", torch)
        LOGGER.exception("Model loading traceback:")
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
    model_key: str = DEFAULT_MODEL_KEY,
) -> Path:
    import torch
    from PIL import Image
    from diffusers.utils import export_to_video

    if model_key not in MODEL_OPTIONS:
        raise ValueError(f"Unknown video model: {model_key}")
    if model_key == "svd_xt":
        width, height, frames = SVD_WIDTH, SVD_HEIGHT, SVD_FRAMES
    elif steps != LTX_DISTILLED_STEPS:
        raise ValueError(
            f"LTX-Video 2B distilled uses {LTX_DISTILLED_STEPS} fixed steps."
        )

    LOGGER.info(
        "Starting %s video generation: resolution=%sx%s, frames=%s, steps=%s, seed=%s.",
        model_key,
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
    stage_name = "checking RAM budget before video generation"
    stage_started = time.perf_counter()

    try:
        LOGGER.info("Generation stage started: %s.", stage_name)
        _check_ram_budget(stage_name, INFERENCE_RAM_RESERVE_GIB)
        LOGGER.info(
            "Generation stage completed: %s (%.1f sec).",
            stage_name,
            time.perf_counter() - stage_started,
        )
        stage_name = "opening and preparing the input image"
        stage_started = time.perf_counter()
        LOGGER.info("Generation stage started: %s.", stage_name)
        with Image.open(image_path) as source_image:
            image = _fit_image(source_image, width, height)
        LOGGER.info(
            "Generation stage completed: %s (%.1f sec); prepared image dimensions=%sx%s.",
            stage_name,
            time.perf_counter() - stage_started,
            image.width,
            image.height,
        )
        stage_name = "running model inference"
        stage_started = time.perf_counter()
        LOGGER.info("Generation stage started: %s.", stage_name)
        generator = torch.Generator("cpu").manual_seed(int(seed))
        if model_key == "svd_xt":
            result = pipeline(
                image=image,
                width=width,
                height=height,
                num_frames=frames,
                num_inference_steps=steps,
                decode_chunk_size=2,
                generator=generator,
            ).frames[0]
        else:
            result = pipeline(
                image=image,
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_frames=frames,
                num_inference_steps=steps,
                generator=generator,
                frame_rate=fps,
            ).frames[0]
        LOGGER.info(
            "Generation stage completed: %s (%.1f sec).",
            stage_name,
            time.perf_counter() - stage_started,
        )
        stage_name = "exporting generated frames to video"
        stage_started = time.perf_counter()
        LOGGER.info("Generation stage started: %s; output=%s.", stage_name, output_path)
        export_to_video(result, str(output_path), fps=fps)
        LOGGER.info(
            "Generation stage completed: %s (%.1f sec).",
            stage_name,
            time.perf_counter() - stage_started,
        )
        LOGGER.info("Video generation completed: %s.", output_path)
        return output_path
    except torch.cuda.OutOfMemoryError as error:
        LOGGER.exception(
            "GPU ran out of memory during generation stage '%s' after %.1f sec.",
            stage_name,
            time.perf_counter() - stage_started,
        )
        raise RuntimeError(
            "GPU ran out of memory. Reduce the resolution or frame count and retry."
        ) from error
    except Exception:
        LOGGER.exception(
            "Video generation failed during stage '%s' after %.1f sec.",
            stage_name,
            time.perf_counter() - stage_started,
        )
        raise
    finally:
        # Drop references to per-generation objects before asking CUDA to
        # release cached blocks. The resident pipeline is deliberately kept.
        try:
            del result
        except UnboundLocalError:
            pass
        try:
            del image
        except UnboundLocalError:
            pass
        try:
            del generator
        except UnboundLocalError:
            pass

        # Delete only the studio's own temporary upload copy. Never remove an
        # arbitrary caller-provided image path.
        try:
            temporary_image = Path(image_path)
            studio_temp_image = Path("/content/input_image.png")
            if (
                temporary_image.exists()
                and temporary_image.resolve() == studio_temp_image.resolve()
            ):
                temporary_image.unlink()
                LOGGER.info("Deleted temporary input image: %s.", temporary_image)
        except OSError:
            LOGGER.warning(
                "Could not delete temporary input image %s.",
                image_path,
                exc_info=True,
            )

        collected_objects = gc.collect()
        LOGGER.info(
            "Post-generation cleanup: Python garbage collector released %s objects.",
            collected_objects,
        )

        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                LOGGER.warning(
                    "CUDA synchronize failed during post-generation cleanup.",
                    exc_info=True,
                )
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                LOGGER.warning(
                    "CUDA cache cleanup failed after generation.",
                    exc_info=True,
                )

        _log_memory_usage("after generation cleanup", torch)
        LOGGER.info(
            "Post-generation cleanup completed. The loaded model remains resident "
            "for the next video; only temporary generation data and unused CUDA "
            "cache blocks were released."
        )


def _resolve_video_timing(duration_seconds: float, fps: int) -> tuple[int, float]:
    if duration_seconds <= 0 or fps <= 0:
        raise ValueError("Duration and FPS must be positive.")
    requested_frames = duration_seconds * fps
    frame_steps = max(1, int((requested_frames - 1) / 8 + 0.5))
    frames = 1 + 8 * frame_steps
    return frames, frames / fps


def _save_videos_to_drive(video_path: Path) -> None:
    from google.colab import drive

    LOGGER.info("Mounting Google Drive to save generated videos.")
    drive.mount("/content/drive")
    destination = Path("/content/drive/MyDrive/LTX_Videos")
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(video_path, destination / video_path.name)
    LOGGER.info("Saved video to %s.", destination / video_path.name)


def _launch_studio(save_to_drive: bool, model_key: str) -> None:
    import ipywidgets as widgets
    from IPython.display import FileLink, HTML, Video, clear_output, display
    from PIL import Image
    from html import escape
    from io import BytesIO
    from secrets import randbelow

    active_model_key = model_key
    supports_prompt = MODEL_OPTIONS[active_model_key]["supports_prompt"]
    LOGGER.info(
        "Starting video studio with model %s.",
        MODEL_OPTIONS[model_key]["model_id"],
    )
    display(
        HTML(
            """
            <style>
            .ltx-studio {
                background: #0b1020 !important;
                border: 1px solid #26314a !important;
                border-radius: 20px !important;
                box-sizing: border-box;
                color: #e7edf8 !important;
                font-family: Inter, ui-sans-serif, system-ui, sans-serif;
                margin: 8px auto !important;
                max-width: 860px;
                padding: 16px !important;
            }
            .ltx-studio .ltx-banner {
                background: linear-gradient(125deg, #172340, #111827 65%, #172554);
                border: 1px solid #2b3b5c;
                border-radius: 13px;
                margin-bottom: 12px;
                padding: 15px 18px;
            }
            .ltx-studio .ltx-title {
                color: #f8fafc;
                font-size: 20px;
                font-weight: 750;
                margin: 0 0 6px;
            }
            .ltx-studio .ltx-subtitle,
            .ltx-studio .ltx-hint { color: #9eacc4; font-size: 11px; }
            .ltx-studio .ltx-section {
                background: #111827;
                border: 1px solid #263247;
                border-radius: 11px;
                margin: 7px 0;
                padding: 12px;
            }
            .ltx-studio .ltx-section-title {
                color: #eaf0fb;
                font-size: 13px;
                font-weight: 700;
                margin-bottom: 3px;
            }
            .ltx-studio .ltx-label {
                color: #cbd5e1;
                font-size: 11px;
                font-weight: 650;
                margin: 5px 0;
            }
            .ltx-studio .widget-label { color: #d7dfed !important; }
            .ltx-studio input,
            .ltx-studio textarea,
            .ltx-studio select {
                background: #0c1322 !important;
                border: 1px solid #34425c !important;
                border-radius: 7px !important;
                color: #e7edf8 !important;
                font-size: 12px !important;
                padding: 6px !important;
            }
            .ltx-studio textarea { line-height: 1.5; }
            .ltx-studio .widget-slider .noUi-target {
                background: #25334b !important;
                border-color: #34425c !important;
            }
            .ltx-studio .widget-slider .noUi-connect { background: #38bdf8 !important; }
            .ltx-studio .widget-slider .noUi-handle {
                background: #e0f2fe !important;
                border-color: #38bdf8 !important;
                box-shadow: none !important;
            }
            .ltx-studio .widget-button {
                border-radius: 7px !important;
                font-size: 12px !important;
                font-weight: 650 !important;
            }
            .ltx-studio .widget-button .fa { font-size: 11px !important; }
            .ltx-studio .ltx-generate-button button {
                background: linear-gradient(90deg, #0284c7, #2563eb) !important;
                border: 0 !important;
                color: white !important;
                font-size: 13px !important;
                min-height: 40px;
            }
            .ltx-studio .ltx-generate-button button:disabled { opacity: .55; }
            .ltx-studio .ltx-timing {
                background: #0c1322;
                border: 1px solid #24324a;
                border-radius: 9px;
                color: #93c5fd;
                font-size: 12px;
                padding: 8px 10px;
            }
            .ltx-studio .ltx-status {
                border-radius: 9px;
                color: #cbd5e1;
                font-size: 12px;
                padding: 8px 10px;
            }
            .ltx-studio .ltx-status-ready { background: #052e25; color: #a7f3d0; }
            .ltx-studio .ltx-status-error { background: #3b1119; color: #fecaca; }
            .ltx-studio .ltx-preview {
                border: 1px solid #34425c;
                border-radius: 10px;
                max-height: 220px;
                object-fit: contain;
            }
            .ltx-studio .widget-accordion > .p-Accordion-header {
                background: #111827 !important;
                border-color: #263247 !important;
                color: #e7edf8 !important;
            }
            .ltx-studio .widget-accordion .p-Accordion-child {
                background: #111827 !important;
                border-color: #263247 !important;
            }
            </style>
            """
        )
    )

    def field(
        label: str,
        control: Any,
        hint: str | None = None,
        width: str = "100%",
    ) -> Any:
        children = [
            widgets.HTML(value=f'<div class="ltx-label">{label}</div>'),
            control,
        ]
        if hint:
            children.append(widgets.HTML(value=f'<div class="ltx-hint">{hint}</div>'))
        return widgets.VBox(
            children,
            layout=widgets.Layout(width=width, margin="0 0 8px 0"),
        )

    def section(title: str, *children: Any) -> Any:
        box = widgets.VBox(
            [widgets.HTML(value=f'<div class="ltx-section-title">{title}</div>'), *children],
            layout=widgets.Layout(width="100%"),
        )
        box.add_class("ltx-section")
        return box

    uploader = widgets.FileUpload(
        accept=".jpg,.jpeg,.png,.webp",
        multiple=False,
        description="اختيار صورة",
        button_style="info",
        layout=widgets.Layout(width="100%"),
    )
    preview = widgets.Image(
        format="png",
        layout=widgets.Layout(max_width="100%", max_height="260px"),
    )
    preview.add_class("ltx-preview")
    preview_box = widgets.VBox()
    image_bytes: bytes | None = None
    default_image_path = Path(__file__).resolve().parent / "imgs" / "page_test.png"

    prompt = widgets.Textarea(
        value="The subject moves slowly and naturally, cinematic camera motion",
        placeholder="اكتب وصف الحركة والكاميرا والإضاءة...",
        layout=widgets.Layout(width="100%", height="100px"),
    )
    negative_prompt = widgets.Textarea(
        value=DEFAULT_NEGATIVE_PROMPT,
        placeholder="العناصر التي تريد تجنبها في الفيديو",
        layout=widgets.Layout(width="100%", height="70px"),
    )

    aspect = widgets.Dropdown(
        options=[
            ("سينمائي 3:2", "cinema"),
            ("عريض 16:10", "wide"),
            ("مربع 1:1", "square"),
            ("عمودي 2:3", "portrait"),
        ],
        value="cinema",
        layout=widgets.Layout(width="100%"),
    )
    quality = widgets.Dropdown(
        options=[
            ("اقتصادي - أسرع", "low"),
            ("متوازن", "balanced"),
            ("تفاصيل أعلى - أبطأ", "high"),
        ],
        value="low",
        layout=widgets.Layout(width="100%"),
    )
    duration = widgets.FloatSlider(
        value=1.0,
        min=1.0,
        max=5.0,
        step=0.5,
        readout_format=".1f",
        disabled=not supports_prompt,
        layout=widgets.Layout(width="100%"),
    )
    fps = widgets.Dropdown(
        options=(
            [("7 FPS - مناسب لـ SVD-XT", 7), ("12 FPS", 12), ("16 FPS", 16), ("24 FPS", 24)]
            if not supports_prompt
            else [("12 FPS", 12), ("16 FPS", 16), ("24 FPS", 24)]
        ),
        value=7 if not supports_prompt else 24,
        layout=widgets.Layout(width="100%"),
    )
    timing_summary = widgets.HTML()
    timing_summary.add_class("ltx-timing")

    steps = widgets.IntSlider(
        value=LTX_DISTILLED_STEPS if supports_prompt else 25,
        min=10,
        max=40,
        step=1,
        layout=widgets.Layout(width="100%"),
    )
    seed = widgets.IntText(value=42, layout=widgets.Layout(width="100%"))
    random_seed = widgets.Button(
        description="عشوائي",
        tooltip="إنشاء رقم Seed جديد",
        layout=widgets.Layout(width="100px"),
    )
    seed_field = field("Seed", seed)
    seed_field.layout.flex = "1 1 auto"
    random_seed.layout.flex = "0 0 100px"
    seed_row = widgets.HBox(
        [seed_field, random_seed],
        layout=widgets.Layout(align_items="flex-end", width="100%"),
    )
    save_drive = widgets.Checkbox(
        value=save_to_drive,
        description="حفظ نسخة في Google Drive",
        indent=False,
        layout=widgets.Layout(width="100%"),
    )
    model_selector = widgets.Dropdown(
        options=[(model["label"], key) for key, model in MODEL_OPTIONS.items()],
        value=active_model_key,
        description="النموذج",
        layout=widgets.Layout(width="100%"),
    )
    model_info = widgets.HTML()
    model_load_button = widgets.Button(
        description="تحميل النموذج المختار",
        button_style="info",
        layout=widgets.Layout(width="100%"),
    )
    model_switch_status = widgets.HTML()
    model_field = field(
        "نموذج التوليد",
        model_selector,
        "تغيير النموذج يحمّله عند الضغط على الزر؛ قد يستغرق ذلك عدة دقائق.",
    )
    negative_prompt_field = field(
        "الوصف السلبي",
        negative_prompt,
        "الوصفة الرسمية لـLTX-Video 2B distilled لا تستخدم الوصف السلبي.",
    )
    duration_field = field("المدة المطلوبة بالثواني", duration, width="50%")
    fps_field = field("معدل الإطارات", fps, width="50%")
    pipeline: Any | None = None
    is_busy = False
    advanced_fields = [
        model_field,
        model_info,
        model_load_button,
        model_switch_status,
        field("عدد خطوات التوليد", steps, "خطوات أكثر قد تحسن التفاصيل لكنها تزيد الوقت."),
        seed_row,
        negative_prompt_field,
        save_drive,
    ]
    advanced = widgets.Accordion(
        children=[widgets.VBox(advanced_fields, layout=widgets.Layout(width="100%"))],
        layout=widgets.Layout(width="100%"),
    )
    advanced.set_title(0, "إعدادات متقدمة")
    advanced.add_class("ltx-accordion")

    generate_button = widgets.Button(
        description="إنشاء الفيديو",
        button_style="primary",
        disabled=True,
        layout=widgets.Layout(width="100%"),
    )
    generate_button.add_class("ltx-generate-button")
    status = widgets.HTML(
        value='<div class="ltx-status">جارٍ تجهيز الواجهة...</div>'
    )
    output = widgets.Output()

    def update_model_selection(_: Any = None) -> None:
        selected_key = model_selector.value
        if selected_key == "svd_xt":
            model_info.value = (
                '<div class="ltx-hint">SVD-XT أخف للذاكرة، بدقة ثابتة '
                "1024 × 576 و25 إطارًا، ولا يدعم Prompt.</div>"
            )
        else:
            model_info.value = (
                '<div class="ltx-hint">LTX-Video يدعم Prompt والإعدادات '
                "المتغيرة، لكنه يحتاج ذاكرة High-RAM.</div>"
            )

        if selected_key == active_model_key and pipeline is not None:
            model_switch_status.value = (
                '<div class="ltx-status ltx-status-ready">هذا هو النموذج المحمّل حاليًا.</div>'
            )
            model_load_button.description = "النموذج الحالي محمّل"
            model_load_button.disabled = True
        elif selected_key == active_model_key:
            model_switch_status.value = (
                '<div class="ltx-status">لم يكتمل تحميل هذا النموذج؛ يمكنك إعادة المحاولة.</div>'
            )
            model_load_button.description = "إعادة تحميل النموذج"
            model_load_button.disabled = is_busy
        else:
            model_switch_status.value = (
                '<div class="ltx-status">سيتم استبدال النموذج الحالي بعد التحميل.</div>'
            )
            model_load_button.description = "تطبيق وتحميل النموذج"
            model_load_button.disabled = is_busy

    def update_timing(_: Any = None) -> None:
        if supports_prompt:
            width, height = OUTPUT_DIMENSIONS[aspect.value][quality.value]
            frame_count, actual_duration = _resolve_video_timing(
                duration.value, fps.value
            )
        else:
            width, height = SVD_WIDTH, SVD_HEIGHT
            frame_count = SVD_FRAMES
            actual_duration = frame_count / fps.value
        timing_summary.value = (
            f'<div>الدقة: <b>{width} × {height}</b>'
            f' &nbsp;·&nbsp; الإطارات: <b>{frame_count}</b>'
            f' &nbsp;·&nbsp; المدة الفعلية: <b>{actual_duration:.2f} ثانية</b></div>'
        )

    def set_image_preview(content: bytes, description: str) -> bool:
        nonlocal image_bytes
        try:
            with Image.open(BytesIO(content)) as source_image:
                thumbnail = source_image.convert("RGB")
                thumbnail.thumbnail((520, 360))
                preview_buffer = BytesIO()
                thumbnail.save(preview_buffer, format="PNG")
            image_bytes = content
            preview.value = preview_buffer.getvalue()
            preview_box.children = [
                preview,
                widgets.HTML(
                    value=(
                        f'<div class="ltx-hint">{escape(description)} · '
                        f"{len(image_bytes) / 1024:.0f} KB</div>"
                    )
                ),
            ]
            LOGGER.info("Image preview is ready: %s.", description)
            return True
        except Exception as error:
            image_bytes = None
            preview_box.children = ()
            LOGGER.exception("Could not prepare image preview: %s.", description)
            status.value = (
                f'<div class="ltx-status ltx-status-error">'
                f"تعذرت قراءة الصورة: {escape(str(error))}</div>"
            )
            return False

    def load_default_image() -> bool:
        if not default_image_path.is_file():
            LOGGER.warning("Default test image is missing: %s.", default_image_path)
            return False
        try:
            content = default_image_path.read_bytes()
        except OSError:
            LOGGER.exception("Could not read default test image: %s.", default_image_path)
            return False
        return set_image_preview(content, f"صورة التجربة الافتراضية: {default_image_path.name}")

    def on_upload_change(change: dict[str, Any]) -> None:
        uploaded = change["new"]
        if not uploaded:
            load_default_image()
            return
        item = next(iter(uploaded.values())) if isinstance(uploaded, dict) else uploaded[0]
        content = item["content"] if isinstance(item, dict) else item.content
        name = item.get("name", "الصورة المختارة") if isinstance(item, dict) else item.name
        set_image_preview(bytes(content), f"تم تحميل {name}")

    def on_random_seed(_: Any) -> None:
        seed.value = randbelow(2**31)

    def on_generate(_: Any) -> None:
        nonlocal is_busy
        if is_busy:
            return
        is_busy = True
        model_selector.disabled = True
        model_load_button.disabled = True
        with output:
            clear_output()
            generate_button.disabled = True
            try:
                if pipeline is None:
                    raise RuntimeError("النموذج لم يكتمل تحميله بعد.")
                if image_bytes is None:
                    raise ValueError("ارفع صورة صالحة أولًا.")
                image_path = Path("/content/input_image.png")
                with Image.open(BytesIO(image_bytes)) as source_image:
                    source_image.convert("RGB").save(image_path, format="PNG")

                if supports_prompt:
                    width, height = OUTPUT_DIMENSIONS[aspect.value][quality.value]
                    frame_count, actual_duration = _resolve_video_timing(
                        duration.value, fps.value
                    )
                else:
                    width, height = SVD_WIDTH, SVD_HEIGHT
                    frame_count = SVD_FRAMES
                    actual_duration = frame_count / fps.value
                LOGGER.info(
                    "UI request: model=%s, aspect=%s, quality=%s, duration=%.1fs, frames=%s, fps=%s, steps=%s.",
                    active_model_key,
                    aspect.value,
                    quality.value,
                    duration.value,
                    frame_count,
                    fps.value,
                    steps.value,
                )
                status.value = (
                    '<div class="ltx-status">⏳ جارٍ إنشاء الفيديو، '
                    "قد تستغرق العملية عدة دقائق...</div>"
                )
                video_path = _generate(
                    pipeline,
                    image_path,
                    prompt.value,
                    "" if active_model_key == "ltx_2b_distilled" else negative_prompt.value,
                    width,
                    height,
                    frame_count,
                    steps.value,
                    seed.value,
                    fps.value,
                    model_key=active_model_key,
                )
                clear_output()
                display(Video(str(video_path), embed=True, width=560))
                display(FileLink(str(video_path)))
                if save_drive.value:
                    _save_videos_to_drive(video_path)
                status.value = (
                    '<div class="ltx-status ltx-status-ready">'
                    f"اكتمل الفيديو · {actual_duration:.2f} ثانية · "
                    f"{width} × {height}</div>"
                )
                LOGGER.info("UI workflow completed successfully.")
            except Exception as error:
                LOGGER.exception("UI generation workflow failed.")
                status.value = (
                    '<div class="ltx-status ltx-status-error">'
                    f"{escape(type(error).__name__)}: {escape(str(error))}</div>"
                )
                print(f"حدث خطأ: {type(error).__name__}: {error}")
                print(f"راجع سجل التشغيل: {LOG_PATH}")
                display(FileLink(str(LOG_PATH)))
            finally:
                is_busy = False
                model_selector.disabled = False
                generate_button.disabled = pipeline is None
                update_model_selection()

    uploader.observe(on_upload_change, names="value")
    random_seed.on_click(on_random_seed)
    generate_button.on_click(on_generate)
    for control in (aspect, quality, duration, fps):
        control.observe(update_timing, names="value")
    update_timing()
    default_image_loaded = load_default_image()

    header = widgets.HTML(
        value=(
            '<div class="ltx-banner" dir="rtl">'
            '<div class="ltx-title">استوديو تحويل الصور إلى فيديو</div>'
            '<div class="ltx-subtitle"></div></div>'
        )
    )
    upload_section = section(
        "١ · الصورة",
        widgets.HTML(
            value=(
                '<div class="ltx-hint">صورة التجربة الافتراضية محمّلة؛ '
                "يمكنك اختيار صورة أخرى لاستبدالها.</div>"
                if default_image_loaded
                else '<div class="ltx-hint">ارفع صورة JPG أو PNG أو WEBP '
                "واضحة، وستظهر معاينتها هنا.</div>"
            )
        ),
        uploader,
        preview_box,
    )
    prompt_section = section(
        "٢ · وصف الحركة",
        field(
            "الوصف الإيجابي (Prompt)",
            prompt,
            "اكتب الحركة المطلوبة والكاميرا والإضاءة؛ الوصف الإنجليزي غالبًا يعطي نتائج أفضل.",
        ),
    )
    svd_motion_section = section(
        "٢ · التحكم بالحركة",
        widgets.HTML(
            value='<div class="ltx-hint">SVD-XT لا يدعم Prompt؛ يعتمد على الصورة '
            "ويولّد 25 إطارًا بدقة 1024 × 576.</div>"
        ),
    )
    ltx_visual_settings = section(
        "٣ · شكل الفيديو",
        widgets.HBox(
            [
                field("اتجاه الفيديو", aspect, width="50%"),
                field("حجم الإخراج", quality, width="50%"),
            ],
            layout=widgets.Layout(width="100%"),
        ),
        widgets.HTML(
            value='<div class="ltx-hint">الدقات الأعلى والمدة الأطول تحتاج وقتًا وذاكرة GPU أكبر.</div>'
        ),
    )
    svd_visual_settings = section(
        "٣ · دقة الإخراج",
        widgets.HTML(
            value='<div class="ltx-hint">SVD-XT يستخدم دقة ثابتة 1024 × 576.</div>'
        ),
    )
    timing_section = section(
        "٤ · المدة ومعدل الإطارات",
        widgets.HBox(
            [duration_field, fps_field],
            layout=widgets.Layout(width="100%"),
        ),
        timing_summary,
    )
    advanced_section = section("خيارات إضافية", advanced)

    def update_model_layout() -> None:
        is_ltx = supports_prompt
        steps.disabled = is_ltx
        steps.value = LTX_DISTILLED_STEPS if is_ltx else 25
        prompt_section.layout.display = "flex" if is_ltx else "none"
        svd_motion_section.layout.display = "none" if is_ltx else "flex"
        ltx_visual_settings.layout.display = "flex" if is_ltx else "none"
        svd_visual_settings.layout.display = "none" if is_ltx else "flex"
        duration_field.layout.display = "flex" if is_ltx else "none"
        duration.disabled = not is_ltx
        fps_field.layout.width = "50%" if is_ltx else "100%"
        negative_prompt_field.layout.display = "flex" if is_ltx else "none"
        negative_prompt.disabled = is_ltx
        header.value = (
            '<div class="ltx-banner" dir="rtl">'
            '<div class="ltx-title">استوديو تحويل الصور إلى فيديو</div>'
            '<div class="ltx-subtitle">'
            + (
                "حوّل صورة إلى فيديو مع وصف الحركة والإعدادات التي تختارها."
                if is_ltx
                else "SVD-XT يحوّل الصورة إلى 25 إطارًا دون وصف نصي."
            )
            + "</div></div>"
        )

        fps_options = (
            [("12 FPS", 12), ("16 FPS", 16), ("24 FPS", 24)]
            if is_ltx
            else [
                ("7 FPS - مناسب لـ SVD-XT", 7),
                ("12 FPS", 12),
                ("16 FPS", 16),
                ("24 FPS", 24),
            ]
        )
        fps.options = fps_options
        allowed_fps = [option[1] for option in fps_options]
        if fps.value not in allowed_fps:
            fps.value = 24 if is_ltx else 7
        update_timing()

    def load_model(selected_key: str, raise_on_failure: bool = False) -> bool:
        nonlocal active_model_key, supports_prompt, pipeline, is_busy
        if is_busy:
            return False
        if selected_key == active_model_key and pipeline is not None:
            update_model_selection()
            return True

        is_busy = True
        model_selector.disabled = True
        model_load_button.disabled = True
        generate_button.disabled = True
        status.value = (
            '<div class="ltx-status">جارٍ تحميل النموذج؛ قد يستغرق ذلك عدة دقائق...</div>'
        )
        model_switch_status.value = (
            '<div class="ltx-status">جارٍ تجهيز النموذج المحدد...</div>'
        )
        try:
            if pipeline is not None:
                previous_pipeline = pipeline
                pipeline = None
                try:
                    remove_hooks = getattr(previous_pipeline, "remove_all_hooks", None)
                    if callable(remove_hooks):
                        remove_hooks()
                except Exception:
                    LOGGER.exception("Could not remove all hooks from previous pipeline.")
                del previous_pipeline
                gc.collect()
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            active_model_key = selected_key
            supports_prompt = MODEL_OPTIONS[active_model_key]["supports_prompt"]
            update_model_layout()
            LOGGER.info(
                "Loading selected model from settings: %s.",
                MODEL_OPTIONS[active_model_key]["model_id"],
            )
            pipeline = _load_pipeline(active_model_key)
            status.value = (
                '<div class="ltx-status ltx-status-ready">'
                "النموذج جاهز. ارفع صورة واضبط الإعدادات للبدء.</div>"
            )
            model_switch_status.value = (
                '<div class="ltx-status ltx-status-ready">تم تحميل النموذج بنجاح.</div>'
            )
        except Exception as error:
            pipeline = None
            LOGGER.exception("Could not load selected model: %s.", selected_key)
            error_message = (
                f"{escape(type(error).__name__)}: {escape(str(error))}"
            )
            status.value = (
                '<div class="ltx-status ltx-status-error">'
                f"فشل تحميل النموذج: {error_message}</div>"
            )
            model_switch_status.value = (
                '<div class="ltx-status ltx-status-error">'
                f"تعذر تحميل النموذج: {error_message}</div>"
            )
            print(f"راجع سجل التشغيل: {LOG_PATH}")
            display(FileLink(str(LOG_PATH)))
            if raise_on_failure:
                raise
        finally:
            is_busy = False
            model_selector.disabled = False
            generate_button.disabled = pipeline is None
            update_model_selection()
        return pipeline is not None

    def on_load_model(_: Any) -> None:
        load_model(model_selector.value)

    model_selector.observe(update_model_selection, names="value")
    model_load_button.on_click(on_load_model)
    update_model_selection()
    update_model_layout()

    root = widgets.VBox(
        [
            header,
            upload_section,
            prompt_section,
            svd_motion_section,
            ltx_visual_settings,
            svd_visual_settings,
            timing_section,
            advanced_section,
            status,
            generate_button,
            output,
            widgets.HTML(
                value=f'<div class="ltx-hint" style="text-align:center">سجل التشغيل: {LOG_PATH}</div>'
            ),
        ],
        layout=widgets.Layout(width="100%", max_width="860px"),
    )
    root.add_class("ltx-studio")
    display(root)
    display(FileLink(str(LOG_PATH)))
    status.value = (
        '<div class="ltx-status">الواجهة جاهزة. اضغط «تحميل النموذج المختار» '
        'لبدء تحميل النموذج عند الحاجة.</div>'
    )
    LOGGER.info("Studio UI is ready; model loading is deferred until user action.")


def launch(save_to_drive: bool = False) -> None:
    LOGGER.info("Opening studio directly with default model %s.", DEFAULT_MODEL_KEY)
    _launch_studio(save_to_drive, DEFAULT_MODEL_KEY)
