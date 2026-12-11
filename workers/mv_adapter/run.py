"""Offline, image-only MV-Adapter I2MV batch inference for Ludium's view comparison."""
import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image
from safetensors.torch import load_file

from app.crm import _anchor_image
from conditioning import studio_anchor
from download import LOCK
from mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl import MVAdapterI2MVSDXLPipeline
from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler
from mvadapter.utils.geometry import get_plucker_embeds_from_cameras_ortho

SOURCE = "4277e0018232bac82bb2c103caf0893cedb711be"
HORIZONTAL = {"front": (0, 0), "right": (90, 0), "back": (180, 0), "left": (270, 0)}
LAYOUTS = {
    "orbit": {"front": (0, 0), "front-right": (45, 0), "right": (90, 0),
              "back": (180, 0), "left": (270, 0), "front-left": (315, 0)},
    "beta": HORIZONTAL,
    # A diagnostic outside the official horizontal camera layout.
    "axes": {**HORIZONTAL, "top": (0, 90), "bottom": (180, -90)},
}
POSITIVE = "high quality"
NEGATIVE = "watermark, ugly, deformed, noisy, blurry, low contrast"


def camera_controls(layout, size, device):
    matrices = []
    for angle, elevation in LAYOUTS[layout].values():
        # Match the author's azimuth-90 convention. The analytic right vector
        # keeps a valid roll at the poles where cross(look, up) is singular.
        a = math.radians(angle - 90)
        e = math.radians(elevation)
        forward = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        right = np.array([-math.sin(a), math.cos(a), 0.0])
        m = np.eye(4, dtype=np.float32)
        m[:3, :3] = np.stack((right, np.cross(forward, right), forward), axis=1)
        m[:3, 3] = forward * 1.8
        matrices.append(m)
    cams = torch.tensor(np.stack(matrices), device=device)
    embeds = get_plucker_embeds_from_cameras_ortho(cams, [1.1] * len(matrices), size)
    return ((embeds + 1.0) / 2.0).clamp(0, 1)


def adapter_name(layout):
    suffix = "_beta" if layout == "beta" else ""
    return "mvadapter_i2mv_sdxl" + suffix + ".safetensors"


def load_model(weights, layout, prompts):
    kwargs = dict(torch_dtype=torch.float16, local_files_only=True, use_safetensors=True)
    vae = AutoencoderKL.from_pretrained(str(weights / "vae"), **kwargs)
    pipe = MVAdapterI2MVSDXLPipeline.from_pretrained(
        str(weights / "sdxl"), vae=vae, variant="fp16", add_watermarker=False, **kwargs
    )
    pipe.scheduler = ShiftSNRScheduler.from_scheduler(
        pipe.scheduler, shift_mode="interpolated", shift_scale=8.0, scheduler_class=None
    )
    pipe.init_custom_adapter(num_views=len(LAYOUTS[layout]), copy_attn_weights=False)
    state = load_file(str(weights / "adapter" / adapter_name(layout)), device="cpu")
    # This inference-only installation has no training or mesh dependencies.
    # Refuse to run if any added layer would retain its initial random weights.
    required = {key for key in pipe.unet.state_dict() if ".processor." in key}
    required.update(pipe.cond_encoder.state_dict().keys())
    missing = required.difference(state)
    if missing:
        raise ValueError(f"Adapter is missing {len(missing)} tensors, including {sorted(missing)[:3]}")
    pipe.load_custom_adapter(state, weight_name=adapter_name(layout))
    del state
    # Accelerate's whole-model offload hook copies the nested reference cache
    # before the UNet fills it. Keep the UNet resident, and release CLIP once
    # the fixed, asset-independent text is encoded.
    pipe.text_encoder.to("cuda")
    pipe.text_encoder_2.to("cuda")
    fields = ("prompt_embeds", "negative_prompt_embeds", "pooled_prompt_embeds",
              "negative_pooled_prompt_embeds")
    pipe.prompt_cache = {}
    with torch.no_grad():
        for prompt in dict.fromkeys(prompts):
            encoded = pipe.encode_prompt(
                prompt=prompt, negative_prompt=NEGATIVE, device="cuda",
                num_images_per_prompt=1, do_classifier_free_guidance=True,
            )
            pipe.prompt_cache[prompt] = dict(zip(fields, encoded, strict=True))
    pipe.register_modules(text_encoder=None, text_encoder_2=None)
    gc.collect()
    torch.cuda.empty_cache()
    pipe.unet.to(device="cuda", dtype=torch.float16)
    pipe.vae.to(device="cuda", dtype=torch.float16)
    pipe.cond_encoder.to(device="cuda", dtype=torch.float16)
    pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(pipe, controls, item, args, folder, recipe):
    file = args.inputs / item["name"] / ("inputs/front-art.png" if args.anchor == "front" else "concept.png")
    if digest(file) != recipe["input_sha256"]:
        raise ValueError(f"Input reference changed for {item['name']}")
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    make_anchor = studio_anchor if args.studio else _anchor_image
    anchor = make_anchor(file.read_bytes(), args.size)
    anchor.save(folder / "condition.png")
    torch.cuda.reset_peak_memory_stats()
    generator = torch.Generator(device="cuda").manual_seed(item["seed"])
    torch.manual_seed(item["seed"])
    def report_progress(_pipe, index, _timestep, tensors):
        if index == 0 or (index + 1) % 10 == 0:
            print(item["name"], index + 1, "/", args.steps,
                  round(time.monotonic() - started, 1), "s",
                  round(torch.cuda.max_memory_allocated() / 2**20), "MiB", flush=True)
        return tensors

    generated = pipe(
        **pipe.prompt_cache[recipe["prompt"]], height=args.size, width=args.size,
        num_inference_steps=args.steps,
        guidance_scale=3.0, num_images_per_prompt=len(controls), control_image=controls,
        control_conditioning_scale=1.0, reference_image=anchor, reference_conditioning_scale=1.0,
        generator=generator, callback_on_step_end=report_progress,
    ).images
    torch.cuda.synchronize()
    images = {}
    for role, frame in zip(LAYOUTS[args.layout], generated, strict=True):
        if frame.size != (args.size, args.size) or np.asarray(frame).std() < 1:
            raise RuntimeError(f"Unusable {role} output for {item['name']}")
        file = folder / (role + ".png")
        frame.save(file)
        images[role] = digest(file)
    result = dict(recipe=recipe, seconds=time.monotonic() - started, images=images,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                  allocator_limit_mib=args.budget_mib,
                  condition_sha256=digest(folder / "condition.png"))
    temp = folder / "result.tmp"
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(folder / "result.json")
    print("ready", item["name"], round(result["seconds"], 2), "s",
          round(result["peak_allocated_mib"]), "MiB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=LAYOUTS, required=True)
    parser.add_argument("--anchor", choices=("front", "concept"), default="front")
    parser.add_argument("--size", type=int, choices=(512, 640, 768), default=512)
    parser.add_argument("--budget-mib", type=int, default=10240,
                        help="Maximum PyTorch allocator reservation, excluding CUDA driver/context")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--studio", action="store_true",
                        help="Test the asset specification, original RGB mask and extra orbit margin together")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--inputs", type=Path, default=Path("/input"))
    parser.add_argument("--output", type=Path, default=Path("/results"))
    parser.add_argument("--weights", type=Path, default=Path("/weights"))
    args = parser.parse_args()
    free, total = torch.cuda.mem_get_info()
    if not 0 < args.budget_mib * 2**20 <= total:
        parser.error("The allocator limit must fit in the GPU")
    if free < (args.budget_mib + 768) * 2**20:
        parser.error("GPU is busy. Keep at least 768 MiB free in addition to the allocator budget.")
    torch.cuda.set_per_process_memory_fraction(args.budget_mib * 2**20 / total)
    print("Allocator limit", args.budget_mib, "MiB, free before inference", free // 2**20, "MiB")
    batch = json.loads((args.inputs / "batch.json").read_bytes())
    if args.cases and not set(args.cases) <= {x["name"] for x in batch}:
        parser.error("Unknown case")
    prefix = ("studio" if args.anchor == "front" else "original") if args.studio else args.anchor
    name = f"{args.layout}-{prefix}-{args.size}-{args.steps}"
    def item_prompt(row):
        if not args.studio:
            return POSITIVE
        if not row.get("description"):
            raise ValueError("Missing specification for " + row["name"])
        return POSITIVE + ", " + row["description"]
    pipe = controls = None
    for item in batch:
        if args.cases and item["name"] not in args.cases:
            continue
        if not item["name"].isascii() or not item["name"].replace("-", "").isalnum():
            raise ValueError("Invalid asset name")
        folder = args.output / name / item["name"]
        recipe = dict(source=SOURCE, adapter=adapter_name(args.layout),
                      adapter_sha256=LOCK["adapter"]["files"][adapter_name(args.layout)]["sha256"],
                      revisions={k: v["revision"] for k, v in LOCK.items()},
                      steps=args.steps, size=args.size, seed=item["seed"], anchor=args.anchor,
                      input_sha256=item[args.anchor + "_sha256"], concept_sha256=item["concept_sha256"],
                      directions={k: list(v) for k, v in LAYOUTS[args.layout].items()},
                      prompt=item_prompt(item), negative=NEGATIVE, guidance=3.0)
        if args.studio:
            recipe["preparation"] = "studio-original-rgb-70pct"
        path = folder / "result.json"
        if path.exists():
            old = json.loads(path.read_bytes())
            if old["recipe"] != recipe or set(old["images"]) != set(LAYOUTS[args.layout]):
                raise ValueError(f"Incompatible earlier result for {folder}")
            if all(digest(folder / (k + ".png")) == v for k, v in old["images"].items()):
                continue
            raise ValueError(f"Changed image in {folder}")
        if pipe is None:
            print("Loading", name, "on", torch.cuda.get_device_name(), flush=True)
            started = time.monotonic()
            pipe = load_model(args.weights, args.layout, (item_prompt(r) for r in batch))
            controls = camera_controls(args.layout, args.size, "cuda")
            print("Loaded in", round(time.monotonic() - started, 2), "seconds", flush=True)
        print("Generating", item["name"], item["seed"], flush=True)
        generate(pipe, controls, item, args, folder, recipe)
        gc.collect()


if __name__ == "__main__":
    main()
