import contextlib
import importlib.util
import logging
import os
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1] / "src" / "ltx_video_studio.py"
UI_DEPENDENCIES_AVAILABLE = all(
    importlib.util.find_spec(name) is not None
    for name in ("ipywidgets", "IPython", "PIL")
)


@contextlib.contextmanager
def load_studio():
    original_directory = Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        module = runpy.run_path(str(SOURCE))
        try:
            yield module
        finally:
            for handler in list(module["LOGGER"].handlers):
                module["LOGGER"].removeHandler(handler)
                handler.flush()
                handler.close()
            logging.shutdown()
            os.chdir(original_directory)


class ModelBackendTests(unittest.TestCase):
    def test_ram_budget_reserves_headroom_and_rejects_over_limit(self):
        with load_studio() as studio:
            psutil = types.ModuleType("psutil")
            psutil.virtual_memory = lambda: types.SimpleNamespace(
                available=8 * 1024**3,
                total=12 * 1024**3,
            )
            studio["_read_cgroup_memory"] = lambda: None
            with patch.dict(sys.modules, {"psutil": psutil}):
                studio["_check_ram_budget"]("model load", reserve_gib=6)
                psutil.virtual_memory = lambda: types.SimpleNamespace(
                    available=1 * 1024**3,
                    total=12 * 1024**3,
                )
                with self.assertRaisesRegex(MemoryError, "12.00 GiB limit"):
                    studio["_check_ram_budget"]("model load", reserve_gib=2)

    def test_ram_budget_does_not_ignore_host_usage_when_cgroup_is_unlimited(self):
        with load_studio() as studio:
            psutil = types.ModuleType("psutil")
            psutil.virtual_memory = lambda: types.SimpleNamespace(
                available=5 * 1024**3,
                total=12 * 1024**3,
            )
            studio["_read_cgroup_memory"] = lambda: (
                "cgroup v2",
                int(0.35 * 1024**3),
                None,
            )
            with patch.dict(sys.modules, {"psutil": psutil}):
                with self.assertRaisesRegex(MemoryError, "12.00 GiB limit"):
                    studio["_check_ram_budget"]("model load", reserve_gib=6)

    def test_ltx_ram_budget_allows_colab_baseline_without_exceeding_limit(self):
        with load_studio() as studio:
            psutil = types.ModuleType("psutil")
            psutil.virtual_memory = lambda: types.SimpleNamespace(
                available=int(10.19 * 1024**3),
                total=int(12.67 * 1024**3),
            )
            studio["_read_cgroup_memory"] = lambda: (
                "cgroup v2",
                int(0.39 * 1024**3),
                None,
            )
            with patch.dict(sys.modules, {"psutil": psutil}):
                reserve = studio["MODEL_RAM_RESERVE_GIB"]["ltx_2b_distilled"]
                studio["_check_ram_budget"]("LTX model load", reserve_gib=reserve)
                psutil.virtual_memory = lambda: types.SimpleNamespace(
                    available=int(9.5 * 1024**3),
                    total=int(12.67 * 1024**3),
                )
                with self.assertRaisesRegex(MemoryError, "12.00 GiB limit"):
                    studio["_check_ram_budget"](
                        "LTX model load",
                        reserve_gib=reserve,
                    )

    def test_ltx_text_encoder_memory_limits_keep_gpu_headroom(self):
        with load_studio() as studio:
            torch = types.SimpleNamespace(
                cuda=types.SimpleNamespace(
                    mem_get_info=lambda: (
                        int(14.46 * 1024**3),
                        int(14.56 * 1024**3),
                    )
                )
            )

            self.assertEqual(
                studio["_ltx_text_encoder_max_memory"](torch),
                {0: "6GiB", "cpu": "4GiB"},
            )

            torch.cuda.mem_get_info = lambda: (
                int(2.5 * 1024**3),
                int(14.56 * 1024**3),
            )
            with self.assertRaisesRegex(MemoryError, "at least 3 GiB"):
                studio["_ltx_text_encoder_max_memory"](torch)

    def test_ltx_cuda_allocator_is_capped_and_reset_for_svd(self):
        with load_studio() as studio:
            calls = []
            torch = types.SimpleNamespace(
                cuda=types.SimpleNamespace(
                    set_per_process_memory_fraction=lambda fraction, device: (
                        calls.append((fraction, device))
                    )
                )
            )

            studio["_configure_cuda_memory_fraction"](torch, "ltx_2b_distilled")
            studio["_configure_cuda_memory_fraction"](torch, "svd_xt")

            self.assertEqual(calls, [(0.88, 0), (1.0, 0)])

    def test_loaded_model_validation_rejects_meta_weights(self):
        with load_studio() as studio:
            component = types.SimpleNamespace(
                parameters=lambda: iter(
                    [
                        types.SimpleNamespace(
                            is_meta=False,
                            device=types.SimpleNamespace(type="cuda"),
                        ),
                        types.SimpleNamespace(
                            is_meta=True,
                            device=types.SimpleNamespace(type="meta"),
                        )
                    ]
                )
            )
            with self.assertRaisesRegex(RuntimeError, "unloaded meta parameters"):
                studio["_validate_loaded_components"](
                    types.SimpleNamespace(unet=component),
                    ("unet",),
                    expected_device="cuda",
                )

    def test_ltx_2b_distilled_is_default_and_supports_prompts(self):
        with load_studio() as studio:
            self.assertEqual(studio["DEFAULT_MODEL_KEY"], "ltx_2b_distilled")
            self.assertFalse(studio["MODEL_OPTIONS"]["svd_xt"]["supports_prompt"])
            self.assertTrue(
                studio["MODEL_OPTIONS"]["ltx_2b_distilled"]["supports_prompt"]
            )

    def test_launch_opens_studio_directly_with_default_model(self):
        with load_studio() as studio:
            calls = []
            studio["launch"].__globals__["_launch_studio"] = (
                lambda save_to_drive, model_key: calls.append(
                    (save_to_drive, model_key)
                )
            )

            studio["launch"](save_to_drive=True)

            self.assertEqual(calls, [(True, "ltx_2b_distilled")])

    def test_ltx_loader_builds_official_multiscale_pipeline(self):
        with load_studio() as studio:
            calls = {}
            modules = {}

            def register_module(name, package=False):
                module = types.ModuleType(name)
                if package:
                    module.__path__ = []
                modules[name] = module
                parent_name, _, child_name = name.rpartition(".")
                if parent_name in modules:
                    setattr(modules[parent_name], child_name, module)
                return module

            for name in (
                "ltx_video",
                "ltx_video.models",
                "ltx_video.models.autoencoders",
                "ltx_video.models.transformers",
                "ltx_video.pipelines",
                "ltx_video.schedulers",
            ):
                register_module(name, package=True)

            hub = register_module("huggingface_hub")
            safetensors = register_module("safetensors")
            transformers = register_module("transformers")
            register_module("ltx_video.models.autoencoders.causal_video_autoencoder")
            register_module("ltx_video.models.autoencoders.latent_upsampler")
            register_module("ltx_video.models.transformers.symmetric_patchifier")
            register_module("ltx_video.models.transformers.transformer3d")
            register_module("ltx_video.pipelines.pipeline_ltx_video")
            register_module("ltx_video.schedulers.rf")

            hub.hf_hub_download = lambda repo_id, filename, token: (
                calls.setdefault("downloads", []).append((repo_id, filename, token))
                or f"/cache/{filename}"
            )

            class SafeFile:
                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    return False

                def metadata(self):
                    return {
                        "config": '{"allowed_inference_steps": [1.0, 0.5]}'
                    }

            safetensors.safe_open = lambda *_args, **_kwargs: SafeFile()

            class FakeDevice:
                def __init__(self, value):
                    if hasattr(value, "type"):
                        self.type = value.type
                    else:
                        self.type = "cuda" if "cuda" in str(value) else "cpu"

            class FakeTorchModule:
                def __init__(self):
                    pass

                def __getattr__(self, name):
                    raise AttributeError(name)

                def parameters(self):
                    model = self.__dict__.get("model")
                    return model.parameters() if model else iter(())

            class Component:
                def __init__(self, name):
                    self.name = name

                def parameters(self):
                    return iter(
                        [
                            types.SimpleNamespace(
                                is_meta=False,
                                device=types.SimpleNamespace(type="cuda"),
                            )
                        ]
                    )

                def to(self, device):
                    calls.setdefault("component_devices", {})[self.name] = (
                        device.type
                    )
                    return self

            class FakeTorch:
                float16 = "fp16"
                nn = types.SimpleNamespace(Module=FakeTorchModule)
                device = FakeDevice
                cuda = types.SimpleNamespace(
                    mem_get_info=lambda: (
                        int(14.46 * 1024**3),
                        int(14.56 * 1024**3),
                    ),
                    empty_cache=lambda: None,
                )

            torch = FakeTorch()

            def component_factory(name):
                class Factory:
                    @staticmethod
                    def from_pretrained(*args, **kwargs):
                        calls[name] = (args, kwargs)
                        return Component(name)

                return Factory

            transformers.BitsAndBytesConfig = lambda **kwargs: (
                calls.setdefault("quantization_config", kwargs) or kwargs
            )
            transformers.T5EncoderModel = component_factory("text_encoder")
            def load_tokenizer(*args, **kwargs):
                calls["tokenizer"] = (args, kwargs)
                return "tokenizer"

            transformers.T5Tokenizer = types.SimpleNamespace(
                from_pretrained=load_tokenizer
            )
            modules[
                "ltx_video.models.autoencoders.causal_video_autoencoder"
            ].CausalVideoAutoencoder = component_factory("vae")
            modules[
                "ltx_video.models.autoencoders.latent_upsampler"
            ].LatentUpsampler = component_factory("latent_upsampler")
            class Patchifier:
                def __init__(self, patch_size):
                    calls["patch_size"] = patch_size

            modules[
                "ltx_video.models.transformers.symmetric_patchifier"
            ].SymmetricPatchifier = Patchifier
            modules[
                "ltx_video.models.transformers.transformer3d"
            ].Transformer3DModel = component_factory("transformer")
            modules["ltx_video.schedulers.rf"].RectifiedFlowScheduler = (
                component_factory("scheduler")
            )

            class VideoPipeline:
                def __init__(self, **kwargs):
                    calls["pipeline_components"] = kwargs
                    self.__dict__.update(kwargs)

                def remove_all_hooks(self):
                    calls["hooks_removed"] = True

                def enable_model_cpu_offload(self):
                    calls["cpu_offload"] = (
                        self.model_cpu_offload_seq,
                        self._exclude_from_cpu_offload,
                    )

            class MultiScalePipeline:
                def __init__(self, video_pipeline, latent_upsampler):
                    self.video_pipeline = video_pipeline
                    self.latent_upsampler = latent_upsampler

            pipeline_module = modules[
                "ltx_video.pipelines.pipeline_ltx_video"
            ]
            pipeline_module.LTXVideoPipeline = VideoPipeline
            pipeline_module.LTXMultiScalePipeline = MultiScalePipeline

            studio["_load_ltx_2b_distilled_pipeline"].__globals__[
                "_use_safetensors_pread"
            ] = contextlib.nullcontext
            loader_globals = studio["_load_ltx_2b_distilled_pipeline"].__globals__
            loader_globals["_check_ram_budget"] = (
                lambda stage, reserve_gib=0: calls.setdefault(
                    "ram_checks", []
                ).append((stage, reserve_gib))
            )
            loader_globals["_log_memory_usage"] = lambda *_args: None

            with patch.dict(sys.modules, modules):
                pipeline = studio["_load_ltx_2b_distilled_pipeline"](
                    "Lightricks/LTX-Video",
                    "hf-token",
                    torch,
                )

            self.assertEqual(
                [filename for _, filename, _ in calls["downloads"]],
                [
                    "ltxv-2b-0.9.8-distilled.safetensors",
                    "ltxv-spatial-upscaler-0.9.8.safetensors",
                ],
            )
            self.assertEqual(
                calls["text_encoder"][1]["device_map"],
                "auto",
            )
            self.assertEqual(
                calls["text_encoder"][1]["max_memory"],
                {0: "6GiB", "cpu": "4GiB"},
            )
            self.assertTrue(calls["quantization_config"]["load_in_4bit"])
            self.assertEqual(
                calls["cpu_offload"],
                ("transformer", ["text_encoder", "vae"]),
            )
            self.assertEqual(
                calls["pipeline_components"]["allowed_inference_steps"],
                [1.0, 0.5],
            )
            self.assertEqual(
                pipeline.pipeline.video_pipeline.text_encoder.to(
                    FakeDevice("cuda")
                ).__class__.__name__,
                "ResidentQuantizedTextEncoder",
            )
            self.assertIs(
                pipeline.pipeline.video_pipeline.text_encoder.to(
                    FakeDevice("cpu")
                ),
                pipeline.pipeline.video_pipeline.text_encoder,
            )
            self.assertIs(
                pipeline.pipeline.video_pipeline.text_encoder.cpu(),
                pipeline.pipeline.video_pipeline.text_encoder,
            )
            self.assertIn(
                ("after LTX text encoder loading", 5),
                calls["ram_checks"],
            )
            pipeline.remove_all_hooks()
            self.assertTrue(calls["hooks_removed"])

    def test_ltx_pipeline_prepares_conditioning_and_exports_rgb_frames(self):
        import numpy as np

        with load_studio() as studio:
            calls = {}
            modules = {}

            def register_module(name, package=False):
                module = types.ModuleType(name)
                if package:
                    module.__path__ = []
                modules[name] = module
                parent_name, _, child_name = name.rpartition(".")
                if parent_name in modules:
                    setattr(modules[parent_name], child_name, module)
                return module

            torch = register_module("torch", package=True)
            torch_nn = register_module("torch.nn", package=True)
            torch_functional = register_module("torch.nn.functional")
            torch.nn = torch_nn
            torch_nn.functional = torch_functional
            torch_functional.pad = lambda tensor, padding: (
                calls.setdefault("padding", padding) or tensor
            )
            ltx_video = register_module("ltx_video", package=True)
            ltx_pipelines = register_module("ltx_video.pipelines", package=True)
            pipeline_module = register_module(
                "ltx_video.pipelines.pipeline_ltx_video"
            )
            ltx_utils = register_module("ltx_video.utils", package=True)
            strategy_module = register_module(
                "ltx_video.utils.skip_layer_strategy"
            )
            inference = register_module("ltx_video.inference")

            class ConditioningItem:
                def __init__(self, **kwargs):
                    self.__dict__.update(kwargs)

            class VideoTensor:
                shape = (1, 3, 25, 256, 320)

                def __getitem__(self, _key):
                    return self

                def permute(self, *_dimensions):
                    return self

                def float(self):
                    return self

                def cpu(self):
                    return self

                def numpy(self):
                    return np.zeros((25, 256, 320, 3), dtype=np.float32)

            class Pipeline:
                def __call__(self, **kwargs):
                    calls["pipeline_kwargs"] = kwargs
                    return types.SimpleNamespace(images=VideoTensor())

            pipeline_module.ConditioningItem = ConditioningItem
            strategy_module.SkipLayerStrategy = types.SimpleNamespace(
                AttentionValues="attention_values"
            )
            inference.calculate_padding = (
                lambda source_height, source_width, target_height, target_width: (
                    (target_width - source_width) // 2,
                    (target_width - source_width) // 2,
                    (target_height - source_height) // 2,
                    (target_height - source_height) // 2,
                )
            )

            def prepare_image(image, target_height, target_width):
                calls["prepared_image"] = (image, target_height, target_width)
                return "conditioning tensor"

            inference.load_image_to_tensor_with_resize_and_crop = prepare_image
            torch.__path__ = []
            modules["ltx_video"] = ltx_video
            modules["ltx_video.pipelines"] = ltx_pipelines
            modules["ltx_video.utils"] = ltx_utils
            wrapper = studio["_LTX2BDistilledPipeline"](
                Pipeline(),
                types.SimpleNamespace(type="cuda"),
            )

            with patch.dict(sys.modules, modules):
                output = wrapper(
                    image="input image",
                    prompt="slow camera pan",
                    negative_prompt="unused",
                    width=320,
                    height=256,
                    num_frames=25,
                    num_inference_steps=10,
                    generator="generator",
                    frame_rate=12,
                )

            self.assertEqual(len(output.frames[0]), 25)
            self.assertEqual(output.frames[0][0].size, (320, 256))
            self.assertEqual(
                calls["prepared_image"],
                ("input image", 256, 320),
            )
            self.assertEqual(calls["padding"], (0, 0, 0, 0))
            self.assertEqual(calls["pipeline_kwargs"]["frame_rate"], 12)
            self.assertEqual(calls["pipeline_kwargs"]["num_frames"], 25)
            self.assertEqual(
                calls["pipeline_kwargs"]["skip_layer_strategy"],
                "attention_values",
            )
            self.assertTrue(calls["pipeline_kwargs"]["offload_to_cpu"])

    @unittest.skipUnless(UI_DEPENDENCIES_AVAILABLE, "UI dependencies are unavailable")
    def test_studio_preloads_image_and_switches_model_from_settings(self):
        import IPython.display
        import ipywidgets

        with load_studio() as studio:
            calls = []

            class Pipeline:
                def remove_all_hooks(self):
                    calls.append("released")

            studio["_launch_studio"].__globals__["_load_pipeline"] = (
                lambda key: (calls.append(key) or Pipeline())
            )
            fake_torch = types.ModuleType("torch")
            fake_torch.cuda = types.SimpleNamespace(
                is_available=lambda: False,
                empty_cache=lambda: None,
            )
            rendered = []

            with patch.dict(sys.modules, {"torch": fake_torch}), patch.object(
                IPython.display, "display", side_effect=rendered.append
            ):
                studio["_launch_studio"](False, "svd_xt")

                root = next(
                    item
                    for item in rendered
                    if isinstance(item, ipywidgets.VBox)
                    and "ltx-studio" in item._dom_classes
                )
                preview_box = root.children[1].children[3]
                self.assertIn("page_test.png", preview_box.children[1].value)

                advanced = root.children[7].children[1]
                settings = advanced.children[0]
                model_selector = settings.children[0].children[1]
                load_button = settings.children[2]
                self.assertEqual(model_selector.value, "svd_xt")

                model_selector.value = "ltx_2b_distilled"
                load_button.click()

            self.assertEqual(
                calls,
                ["svd_xt", "released", "ltx_2b_distilled"],
            )
            self.assertEqual(root.children[2].layout.display, "flex")
            self.assertEqual(root.children[3].layout.display, "none")

    def test_svd_loader_uses_fp16_and_cpu_offload(self):
        with load_studio() as studio:
            calls = {}

            class ModelComponent:
                def parameters(self):
                    return iter(
                        [
                            types.SimpleNamespace(
                                is_meta=False,
                                device=types.SimpleNamespace(type="cuda"),
                            )
                        ]
                    )

                def enable_forward_chunking(self):
                    calls["forward_chunking"] = True

            class Pipeline:
                image_encoder = ModelComponent()
                unet = ModelComponent()
                vae = ModelComponent()

                def reset_device_map(self):
                    calls["device_map_reset"] = True
                    calls.setdefault("device_setup_order", []).append("reset")

                def enable_model_cpu_offload(self):
                    calls["cpu_offload"] = True
                    calls.setdefault("device_setup_order", []).append("offload")

            class PipelineFactory:
                @staticmethod
                def from_pretrained(model_id, **kwargs):
                    calls["model_id"] = model_id
                    calls["load_options"] = kwargs
                    calls["use_tf"] = os.environ.get("USE_TF")
                    modeling_utils.safe_open(
                        "image_encoder.safetensors",
                        framework="pt",
                        device="cpu",
                        backend="mmap",
                    )
                    safetensors_torch.safe_open(
                        "unet.safetensors",
                        framework="pt",
                        device="cpu",
                        backend="mmap",
                    )
                    calls["state_dict"] = safetensors_torch.load_file(
                        "unet.safetensors",
                        device="cpu",
                    )
                    calls["diffusers_state_dict"] = (
                        diffusers_modeling_utils.load_state_dict(
                            "unet.safetensors",
                            disable_mmap=False,
                        )
                    )
                    return Pipeline()

            torch = types.ModuleType("torch")
            torch.float16 = "float16"
            torch.cuda = types.SimpleNamespace(
                is_available=lambda: True,
                get_device_properties=lambda _: types.SimpleNamespace(
                    name="Test GPU",
                    total_memory=16 * 1024**3,
                    major=8,
                    minor=0,
                ),
                mem_get_info=lambda: (12 * 1024**3, 16 * 1024**3),
                memory_allocated=lambda: 0,
                memory_reserved=lambda: 0,
                max_memory_allocated=lambda: 0,
                max_memory_reserved=lambda: 0,
                set_per_process_memory_fraction=lambda *_args, **_kwargs: None,
                reset_peak_memory_stats=lambda: None,
                empty_cache=lambda: None,
            )
            torch.__version__ = "test"
            torch.version = types.SimpleNamespace(cuda="test")
            psutil = types.ModuleType("psutil")
            psutil.virtual_memory = lambda: types.SimpleNamespace(
                available=8 * 1024**3, total=12 * 1024**3
            )
            psutil.Process = lambda: types.SimpleNamespace(
                memory_info=lambda: types.SimpleNamespace(
                    rss=1024**3,
                    vms=2 * 1024**3,
                )
            )
            modeling_utils = types.ModuleType("transformers.modeling_utils")
            safe_open_calls = []

            class SafeFile:
                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    return False

                def keys(self):
                    return ["weight"]

                def get_tensor(self, key):
                    return key

            def original_safe_open(*args, **kwargs):
                safe_open_calls.append(kwargs["backend"])
                return SafeFile()

            def original_load_file(*args, **kwargs):
                calls["original_load_file_called"] = True
                return {}

            def original_diffusers_load_state_dict(*args, **kwargs):
                calls["original_diffusers_load_state_dict_called"] = True
                return {}

            modeling_utils.safe_open = original_safe_open
            safetensors = types.ModuleType("safetensors")
            safetensors.__path__ = []
            safetensors.safe_open = original_safe_open
            safetensors_torch = types.ModuleType("safetensors.torch")
            original_torch_safe_open = original_safe_open
            safetensors_torch.safe_open = original_torch_safe_open
            safetensors_torch.load_file = original_load_file
            safetensors.torch = safetensors_torch
            transformers = types.ModuleType("transformers")
            transformers.__path__ = []
            transformers.modeling_utils = modeling_utils
            diffusers = types.ModuleType("diffusers")
            diffusers.__path__ = []
            diffusers.StableVideoDiffusionPipeline = PipelineFactory
            diffusers_models = types.ModuleType("diffusers.models")
            diffusers_models.__path__ = []
            diffusers_model_loading_utils = types.ModuleType(
                "diffusers.models.model_loading_utils"
            )
            diffusers_modeling_utils = types.ModuleType(
                "diffusers.models.modeling_utils"
            )
            diffusers_model_loading_utils.load_state_dict = (
                original_diffusers_load_state_dict
            )
            diffusers_modeling_utils.load_state_dict = (
                original_diffusers_load_state_dict
            )
            diffusers.models = diffusers_models
            diffusers_models.model_loading_utils = diffusers_model_loading_utils
            diffusers_models.modeling_utils = diffusers_modeling_utils
            studio["_load_pipeline"].__globals__["_get_hf_token"] = lambda: None

            with patch.dict(os.environ):
                os.environ.pop("PYTORCH_ALLOC_CONF", None)
                os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
                with patch.dict(
                    sys.modules,
                    {
                        "torch": torch,
                        "diffusers": diffusers,
                        "diffusers.models": diffusers_models,
                        "diffusers.models.model_loading_utils": (
                            diffusers_model_loading_utils
                        ),
                        "diffusers.models.modeling_utils": diffusers_modeling_utils,
                        "psutil": psutil,
                        "transformers": transformers,
                        "transformers.modeling_utils": modeling_utils,
                        "safetensors": safetensors,
                        "safetensors.torch": safetensors_torch,
                    },
                ):
                    pipeline = studio["_load_pipeline"]("svd_xt")
                self.assertEqual(
                    os.environ["PYTORCH_CUDA_ALLOC_CONF"],
                    "max_split_size_mb:128,expandable_segments:True",
                )

            self.assertIsInstance(pipeline, Pipeline)
            self.assertEqual(
                calls["model_id"],
                "stabilityai/stable-video-diffusion-img2vid-xt",
            )
            self.assertEqual(calls["use_tf"], "0")
            self.assertEqual(calls["load_options"]["variant"], "fp16")
            self.assertTrue(calls["load_options"]["use_safetensors"])
            self.assertEqual(calls["load_options"]["device_map"], "cuda")
            self.assertNotIn("max_memory", calls["load_options"])
            self.assertEqual(
                safe_open_calls,
                ["pread", "pread", "pread", "pread"],
            )
            self.assertEqual(calls["state_dict"], {"weight": "weight"})
            self.assertEqual(
                calls["diffusers_state_dict"],
                {"weight": "weight"},
            )
            self.assertNotIn("original_load_file_called", calls)
            self.assertNotIn(
                "original_diffusers_load_state_dict_called",
                calls,
            )
            self.assertIs(safetensors.safe_open, original_safe_open)
            self.assertIs(modeling_utils.safe_open, original_safe_open)
            self.assertIs(safetensors_torch.safe_open, original_torch_safe_open)
            self.assertIs(safetensors_torch.load_file, original_load_file)
            self.assertIs(
                diffusers_model_loading_utils.load_state_dict,
                original_diffusers_load_state_dict,
            )
            self.assertIs(
                diffusers_modeling_utils.load_state_dict,
                original_diffusers_load_state_dict,
            )
            self.assertTrue(calls["forward_chunking"])
            self.assertNotIn("tiling", calls)
            self.assertNotIn("slicing", calls)
            self.assertTrue(calls["device_map_reset"])
            self.assertEqual(calls["device_setup_order"], ["reset", "offload"])
            self.assertTrue(calls["cpu_offload"])

    def test_ltx_distilled_generation_passes_prompt_and_frame_rate(self):
        with load_studio() as studio:
            calls = {}

            class ImageFile:
                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    return False

            class Pipeline:
                def __call__(self, **kwargs):
                    calls.update(kwargs)
                    return types.SimpleNamespace(frames=[["frame"]])

            class Generator:
                def __init__(self, device):
                    self.device = device

                def manual_seed(self, seed):
                    self.seed = seed
                    return self

            torch = types.ModuleType("torch")
            torch.Generator = Generator
            torch.cuda = types.SimpleNamespace(
                OutOfMemoryError=RuntimeError,
                is_available=lambda: False,
                empty_cache=lambda: None,
            )
            pil = types.ModuleType("PIL")
            pil.__path__ = []
            pil_image = types.ModuleType("PIL.Image")
            pil_image.open = lambda _: ImageFile()
            diffusers = types.ModuleType("diffusers")
            diffusers.__path__ = []
            diffusers_utils = types.ModuleType("diffusers.utils")

            def export_to_video(frames, path, fps):
                Path(path).write_bytes(b"video")
                calls["export"] = (frames, fps)

            diffusers_utils.export_to_video = export_to_video
            psutil = types.ModuleType("psutil")
            psutil.virtual_memory = lambda: types.SimpleNamespace(
                available=8 * 1024**3,
                total=12 * 1024**3,
            )
            studio["_read_cgroup_memory"] = lambda: None
            studio["_generate"].__globals__["_fit_image"] = (
                lambda _image, width, height: types.SimpleNamespace(
                    width=width,
                    height=height,
                )
            )

            with patch.dict(
                sys.modules,
                {
                    "torch": torch,
                    "PIL": pil,
                    "PIL.Image": pil_image,
                    "diffusers": diffusers,
                    "diffusers.utils": diffusers_utils,
                    "psutil": psutil,
                },
            ):
                with self.assertRaisesRegex(ValueError, "10 fixed steps"):
                    studio["_generate"](
                        None,
                        "input.png",
                        "unused",
                        steps=25,
                        model_key="ltx_2b_distilled",
                    )
                video_path = studio["_generate"](
                    Pipeline(),
                    "input.png",
                    "camera pans across the scene",
                    negative_prompt="blurry",
                    width=320,
                    height=320,
                    frames=25,
                    steps=10,
                    fps=16,
                    model_key="ltx_2b_distilled",
                )

            self.assertEqual(calls["prompt"], "camera pans across the scene")
            self.assertEqual(calls["negative_prompt"], "blurry")
            self.assertEqual(calls["num_inference_steps"], 10)
            self.assertEqual(calls["frame_rate"], 16)
            self.assertEqual(calls["export"], (["frame"], 16))
            self.assertTrue(video_path.is_file())

    def test_svd_generation_uses_fixed_frames_without_prompt(self):
        with load_studio() as studio:
            calls = {}

            class ImageFile:
                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    return False

            class Pipeline:
                def __call__(self, **kwargs):
                    calls.update(kwargs)
                    return types.SimpleNamespace(frames=[["frame"]])

            class Generator:
                def __init__(self, device):
                    self.device = device

                def manual_seed(self, seed):
                    self.seed = seed
                    return self

            torch = types.ModuleType("torch")
            torch.Generator = Generator
            torch.cuda = types.SimpleNamespace(
                OutOfMemoryError=RuntimeError,
                is_available=lambda: False,
                empty_cache=lambda: None,
            )
            pil = types.ModuleType("PIL")
            pil.__path__ = []
            pil_image = types.ModuleType("PIL.Image")
            pil_image.open = lambda _: ImageFile()
            diffusers = types.ModuleType("diffusers")
            diffusers.__path__ = []
            diffusers_utils = types.ModuleType("diffusers.utils")

            def export_to_video(frames, path, fps):
                Path(path).write_bytes(b"video")
                calls["export"] = (frames, fps)

            diffusers_utils.export_to_video = export_to_video
            psutil = types.ModuleType("psutil")
            psutil.virtual_memory = lambda: types.SimpleNamespace(
                available=8 * 1024**3,
                total=12 * 1024**3,
            )
            studio["_read_cgroup_memory"] = lambda: None
            studio["_generate"].__globals__["_fit_image"] = (
                lambda _image, width, height: types.SimpleNamespace(
                    width=width,
                    height=height,
                )
            )

            with patch.dict(
                sys.modules,
                {
                    "torch": torch,
                    "PIL": pil,
                    "PIL.Image": pil_image,
                    "diffusers": diffusers,
                    "diffusers.utils": diffusers_utils,
                    "psutil": psutil,
                },
            ):
                video_path = studio["_generate"](
                    Pipeline(),
                    "input.png",
                    "unused prompt",
                    width=384,
                    height=256,
                    frames=17,
                    fps=7,
                    model_key="svd_xt",
                )

            self.assertEqual(
                (calls["image"].width, calls["image"].height),
                (1024, 576),
            )
            self.assertEqual(calls["width"], 1024)
            self.assertEqual(calls["height"], 576)
            self.assertEqual(calls["num_frames"], 25)
            self.assertEqual(calls["decode_chunk_size"], 2)
            self.assertNotIn("prompt", calls)
            self.assertNotIn("negative_prompt", calls)
            self.assertEqual(calls["export"], (["frame"], 7))
            self.assertTrue(video_path.is_file())


if __name__ == "__main__":
    unittest.main()
