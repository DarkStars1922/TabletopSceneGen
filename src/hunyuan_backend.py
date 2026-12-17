"""Hunyuan3D-2 shape inference with staged GPU memory use."""

from pathlib import Path
import gc

import numpy as np
from PIL import Image


def load_shape_pipeline(model_path="tencent/Hunyuan3D-2"):
    import torch
    import yaml
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline, instantiate_from_config
    from hy3dgen.shapegen.utils import smart_load_model

    local = Path(model_path) / "hunyuan3d-dit-v2-0"
    if local.is_dir():
        config_path = local / "config.yaml"
        weights_path = local / "model.fp16.safetensors"
    else:
        config_path, weights_path = smart_load_model(
            model_path, "hunyuan3d-dit-v2-0", True, "fp16",
        )
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    components = {}
    # Assign checkpoint tensors directly to avoid creating a second float32 copy of the model.
    with safe_open(str(weights_path), framework="pt", device="cpu") as checkpoint:
        keys = list(checkpoint.keys())
        for name in ("model", "vae", "conditioner"):
            with init_empty_weights():
                module = instantiate_from_config(config[name])
            state = {key[len(name) + 1:]: checkpoint.get_tensor(key)
                     for key in keys if key.startswith(name + ".")}
            if name == "vae":
                # Image-to-mesh uses the decoder. The checkpoint omits the optional point-cloud encoder.
                module.encoder = torch.nn.Identity()
                module.pre_kl = torch.nn.Identity()
                state = {key: value for key, value in state.items() if not key.startswith(("encoder.", "pre_kl."))}
            module.load_state_dict(state, strict=True, assign=True)
            components[name] = module.eval()
            del state
            gc.collect()
    pipeline = Hunyuan3DDiTFlowMatchingPipeline(
        **components, image_processor=instantiate_from_config(config["image_processor"]),
        scheduler=instantiate_from_config(config["scheduler"]), device="cpu", dtype=torch.float16,
    )
    if torch.cuda.is_available():
        # Upstream's offload method expects the Diffusers component dictionary.
        pipeline.components = {
            "conditioner": pipeline.conditioner, "model": pipeline.model, "vae": pipeline.vae,
        }
        pipeline._exclude_from_cpu_offload = []
        pipeline.enable_model_cpu_offload()
        pipeline.device = torch.device("cuda")
    return pipeline


def prepare_object_image(crop_path, camera=None):
    """Keep the alpha mask and align camera-up with the model's expected image-up."""
    image = Image.open(crop_path).convert("RGBA")
    if camera is not None:
        from .scene_schema import CameraModel
        camera = CameraModel(**camera)
        center = np.asarray(camera.target, dtype=float)
        pixels, _ = camera.project_points(np.array([center, center + [0, 0, .05]]))
        direction = pixels[1] - pixels[0]
        angle = float(np.degrees(np.arctan2(direction[1], direction[0])) + 90)
        image = image.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    bounds = image.getchannel("A").getbbox()
    if bounds is None:
        raise ValueError(f"The object crop is empty: {crop_path}")
    return image.crop(bounds)


def stage_camera(stage_dir, manifest):
    """Use the same reviewed camera for shape and texture input orientation."""
    from .multiview import register_view_camera
    from .scene_schema import TableGeometry
    camera = None
    if manifest.get("multiview"):
        with Image.open(stage_dir / manifest["source_image"]) as photo:
            width, height = photo.size
        registered, _ = register_view_camera(
            manifest["multiview"][0], width, height, TableGeometry(**manifest["table"]),
        )
        from dataclasses import asdict
        camera = asdict(registered)
    return camera


def generate_stage_meshes(pipeline, stage_dir, steps=30):
    """Write conforming Y-up GLB files and record the actual model used."""
    import json
    import torch

    stage_dir = Path(stage_dir)
    manifest_path = stage_dir / "stage_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    camera = stage_camera(stage_dir, manifest)
    for obj in manifest["objects"]:
        crop = prepare_object_image(stage_dir / obj["crop_file"], camera)
        result = pipeline(
            image=crop, num_inference_steps=steps, octree_resolution=256, num_chunks=4000,
            generator=torch.Generator(device=pipeline.device).manual_seed(42),
        )[0]
        if result is None or not len(result.faces):
            raise RuntimeError(f"Hunyuan3D-2 returned an empty mesh for {obj['id']}")
        color = [round(float(c) * 255) for c in obj["color_rgb"]] + [255]
        result.visual.vertex_colors = np.tile(np.array(color, dtype=np.uint8), (len(result.vertices), 1))
        target = stage_dir / obj["mesh_file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.stem + ".tmp.glb")
        result.export(temporary)
        temporary.replace(target)
        print(f"{obj['id']}: {len(result.faces)} triangles", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    manifest["mesh_backend"] = "hunyuan3d_2"
    manifest["mesh_generation"] = {"model": "tencent/Hunyuan3D-2", "steps": steps, "seed": 42}
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(manifest_path)


