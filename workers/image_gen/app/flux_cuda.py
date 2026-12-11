"""Run FLUX text encoding and image generation as separate CUDA stages."""

import gc
import time


def load_staged_flux(
    pipeline_type,
    model_dir,
    prompts,
    guidance_scale,
    request_started,
    report_timing,
    *,
    text_pipeline_type=None,
    cache_fixed_prompt=False,
):
    import torch

    options = {"torch_dtype": torch.bfloat16, "use_safetensors": True, "local_files_only": True}
    started = time.perf_counter()
    text_pipeline_type = text_pipeline_type or pipeline_type
    cache = None
    cached = None
    if cache_fixed_prompt and len(prompts) == 1 and guidance_scale == 1:
        from .fixed_prompt import FixedPromptCache
        cache = FixedPromptCache.for_model(model_dir, prompts[0], torch.cuda.get_device_capability())
        cached = cache.read() if cache is not None else None
    if cached is not None:
        embeddings, negative = {prompts[0]: cached.to("cuda")}, None
        report_timing("white_clay_prompt_cache_hit", started)
    else:
        embeddings, negative = _encode(text_pipeline_type, model_dir, options, prompts, guidance_scale,
                                       request_started, report_timing)
        if cache is not None:
            started = time.perf_counter()
            if cache.write(embeddings[prompts[0]]):
                report_timing("white_clay_prompt_cache_write", started)

    started = time.perf_counter()
    image = pipeline_type.from_pretrained(model_dir, text_encoder=None, tokenizer=None, **options)
    report_timing("weights_load", started)
    started = time.perf_counter()
    image.to("cuda")
    torch.cuda.synchronize()
    report_timing("weights_cuda", started)
    return image, embeddings, negative


def _encode(text_pipeline_type, model_dir, options, prompts, guidance_scale, request_started, report_timing):
    import torch

    started = time.perf_counter()
    text = text_pipeline_type.from_pretrained(model_dir, transformer=None, vae=None, scheduler=None, **options)
    report_timing("text_encoder_load", started)

    started = time.perf_counter()
    text.to("cuda")
    torch.cuda.synchronize()
    report_timing("text_encoder_cuda", started)

    report_timing("request_to_text_encode", request_started)
    started = time.perf_counter()
    with torch.inference_mode():
        embeddings = {
            prompt: text.encode_prompt(prompt=prompt, device=torch.device("cuda"))[0]
            for prompt in dict.fromkeys(prompts)
        }
        negative = (
            text.encode_prompt(prompt="", device=torch.device("cuda"))[0]
            if guidance_scale > 1 and not text.config.is_distilled
            else None
        )
    torch.cuda.synchronize()
    report_timing("text_encode", started)

    # Keep only the prompt embeddings. The text encoder is dropped in place on CUDA.
    started = time.perf_counter()
    del text
    gc.collect()
    torch.cuda.empty_cache()
    report_timing("text_encoder_release", started)

    return embeddings, negative
