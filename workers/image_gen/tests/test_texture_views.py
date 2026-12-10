from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from app import main
from app.config import config
from app.texture_views import (
    MAX_TEXTURE_UPLOAD_BYTES,
    read_texture_view_inputs,
    run_texture_view_pipeline,
)


def _png(image):
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _valid_payloads(size=512):
    image = Image.new("RGB", (size, size), (30, 40, 50))
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rectangle((20, 20, 80, 80), fill=255)
    reference = Image.new("RGB", (96, 64), (140, 90, 45))
    return _png(image), _png(mask), _png(reference)


def test_texture_inputs_decode_images_and_paint_mask():
    image_data, mask_data, reference_data = _valid_payloads()

    image, mask, reference = read_texture_view_inputs(image_data, mask_data, reference_data)

    assert image.size == (512, 512)
    assert image.mode == "RGB"
    assert mask.size == image.size
    assert mask.mode == "L"
    assert mask.getbbox() == (20, 20, 81, 81)
    assert reference.size == (96, 64)
    assert reference.mode == "RGB"


@pytest.mark.parametrize("size", [512, 768])
def test_texture_inputs_accept_supported_square_sizes(size):
    image_data, mask_data, reference_data = _valid_payloads(size)

    image, mask, _reference = read_texture_view_inputs(image_data, mask_data, reference_data)

    assert image.size == mask.size == (size, size)


@pytest.mark.parametrize(
    ("image_data", "mask_data", "reference_data", "message"),
    [
        (b"", b"mask", b"reference", "Image must be between"),
        (b"x" * (MAX_TEXTURE_UPLOAD_BYTES + 1), b"mask", b"reference", "Image must be between"),
        (*_valid_payloads(256), "Image must be a square 512 px or 768 px image"),
        (
            _png(Image.new("RGB", (512, 768))),
            _png(Image.new("L", (512, 768), 255)),
            _png(Image.new("RGB", (8, 8))),
            "Image must be a square 512 px or 768 px image",
        ),
        (
            _png(Image.new("RGB", (512, 512))),
            _png(Image.new("L", (256, 256), 255)),
            _png(Image.new("RGB", (8, 8))),
            "Mask must have the same dimensions",
        ),
        (
            _png(Image.new("RGB", (512, 512))),
            _png(Image.new("L", (512, 512), 0)),
            _png(Image.new("RGB", (8, 8))),
            "Mask must contain at least one white",
        ),
        (
            _png(Image.new("RGB", (512, 512))),
            _png(Image.new("L", (512, 512), 255)),
            b"not an image",
            "Reference must be a valid image",
        ),
        (
            _png(Image.new("RGB", (512, 512))),
            _png(Image.new("L", (512, 512), 255)),
            _png(Image.new("RGB", (8193, 1))),
            "Reference image dimensions are not supported",
        ),
    ],
)
def test_texture_inputs_reject_invalid_payloads(image_data, mask_data, reference_data, message):
    with pytest.raises(ValueError, match=message):
        read_texture_view_inputs(image_data, mask_data, reference_data)


def test_mock_pipe_receives_inpaint_and_reference_args_and_preserves_unmasked_pixels():
    source = Image.new("RGB", (512, 512), (20, 40, 60))
    mask = Image.new("L", source.size, 0)
    ImageDraw.Draw(mask).rectangle((100, 100, 199, 199), fill=255)
    reference = Image.new("RGB", (256, 256), (80, 100, 120))
    generated = Image.new("RGB", source.size, (240, 10, 20))
    seen = {}
    generator = object()
    callback = object()

    class MockPipe:
        def __call__(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(images=[generated])

    result = run_texture_view_pipeline(
        MockPipe(),
        prompt_inputs={"prompt": "Apply blue ceramic glaze"},
        image=source,
        mask_image=mask,
        image_reference=reference,
        generator=generator,
        num_inference_steps=4,
        guidance_scale=1.0,
        callback_on_step_end=callback,
    )

    assert seen == {
        "prompt": "Apply blue ceramic glaze",
        "image": source,
        "mask_image": mask,
        "image_reference": reference,
        "width": source.width,
        "height": source.height,
        "strength": 1.0,
        "num_inference_steps": 4,
        "guidance_scale": 1.0,
        "generator": generator,
        "callback_on_step_end": callback,
    }
    assert result.getpixel((0, 0)) == source.getpixel((0, 0))
    assert result.getpixel((100, 100)) == generated.getpixel((100, 100))


def test_texture_result_preserves_unmasked_alpha():
    source = Image.new("RGBA", (512, 512), (20, 40, 60, 120))
    mask = Image.new("L", source.size, 0)
    ImageDraw.Draw(mask).rectangle((100, 100, 199, 199), fill=255)

    class MockPipe:
        def __call__(self, **kwargs):
            assert kwargs["image"].mode == "RGB"
            return SimpleNamespace(images=[Image.new("RGB", source.size, (240, 10, 20))])

    result = run_texture_view_pipeline(
        MockPipe(),
        prompt_inputs={"prompt": "Apply blue ceramic glaze"},
        image=source,
        mask_image=mask,
        image_reference=Image.new("RGB", (32, 32)),
        generator=object(),
    )

    assert result.mode == "RGBA"
    assert result.getpixel((0, 0)) == source.getpixel((0, 0))


def test_staged_texture_loader_uses_base_pipeline_for_text_and_inpaint_for_weights(monkeypatch):
    from app.flux_cuda import load_staged_flux

    calls = []

    class Pipeline:
        @classmethod
        def from_pretrained(cls, model_dir, **kwargs):
            calls.append((cls.__name__, model_dir, kwargs))
            return cls()

        def to(self, device):
            assert device == "cuda"
            return self

        def encode_prompt(self, prompt, device):
            return (f"embedded:{prompt}:{device}", None)

    class BasePipeline(Pipeline):
        pass

    class InpaintPipeline(Pipeline):
        pass

    fake_torch = SimpleNamespace(
        bfloat16="bf16",
        device=lambda value: value,
        inference_mode=nullcontext,
        cuda=SimpleNamespace(synchronize=lambda: None, empty_cache=lambda: None),
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    timings = []

    pipe, embeddings, negative = load_staged_flux(
        InpaintPipeline,
        "/cached/model",
        ["blue glaze"],
        1.0,
        0.0,
        lambda phase, started: timings.append(phase),
        text_pipeline_type=BasePipeline,
    )

    assert isinstance(pipe, InpaintPipeline)
    assert calls[0][0:2] == ("BasePipeline", "/cached/model")
    assert calls[0][2]["vae"] is None
    assert calls[1][0:2] == ("InpaintPipeline", "/cached/model")
    assert calls[1][2]["text_encoder"] is None
    assert embeddings == {"blue glaze": "embedded:blue glaze:cuda"}
    assert negative is None


def test_distilled_inpaint_accepts_staged_embeddings_on_cpu():
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    # Real scheduler/transformer/VAE with tiny random weights. No model download or GPU.
    transformer = diffusers.Flux2Transformer2DModel(
        in_channels=4, patch_size=1, joint_attention_dim=16, num_layers=1,
        num_single_layers=1, num_attention_heads=2, attention_head_dim=16,
        axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False,
    )
    vae = diffusers.AutoencoderKLFlux2(
        block_out_channels=(4,), down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",), latent_channels=1, norm_num_groups=1,
        layers_per_block=1, use_quant_conv=False, use_post_quant_conv=False,
    )
    pipe = diffusers.Flux2KleinInpaintPipeline(
        scheduler=diffusers.FlowMatchEulerDiscreteScheduler(), vae=vae, transformer=transformer,
        text_encoder=None, tokenizer=None, is_distilled=True,
    )
    source = Image.new("RGB", (32, 32), (140, 110, 30))
    mask = Image.new("L", source.size, 0)
    ImageDraw.Draw(mask).rectangle((8, 8, 23, 23), fill=255)
    result = run_texture_view_pipeline(
        pipe, image=source, mask_image=mask, image_reference=source,
        prompt_inputs={"prompt_embeds": torch.zeros(1, 8, 16), "negative_prompt_embeds": None},
        generator=torch.Generator(device="cpu").manual_seed(7),
    )
    assert result.size == source.size
    assert result.getpixel((0, 0)) == source.getpixel((0, 0))


@pytest.fixture
def client(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setattr(config, "MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(
        main.generator,
        "get_gpu_info",
        lambda: {
            "gpu_available": False,
            "vram_total_mb": 0,
            "vram_used_mb": 0,
            "free_vram_mb": 0,
        },
    )
    main.jobs.clear()
    main.results.clear()
    with TestClient(main.app) as test_client:
        yield test_client
    main.jobs.clear()
    main.results.clear()


def test_status_gates_texture_views_on_flux2_klein(client, monkeypatch):
    monkeypatch.setattr(config, "FLUX2_KLEIN_ENABLED", True)
    assert client.get("/status").json()["supports_texture_views"] is True

    monkeypatch.setattr(config, "FLUX2_KLEIN_ENABLED", False)
    assert client.get("/status").json()["supports_texture_views"] is False


def test_texture_endpoint_uses_job_response_and_existing_png_result(client, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "FLUX2_KLEIN_ENABLED", True)
    monkeypatch.setattr(config, "CRM_ENABLED", False)
    image_data, mask_data, reference_data = _valid_payloads()
    captured = {}
    result_path = tmp_path / "texture.png"
    result_path.write_bytes(b"mock-png")

    def fake_run_job(job_id, params):
        captured.update(params)
        job = main.jobs[job_id]
        job.status = "completed"
        job.progress = 1.0
        job.result_count = 1
        main.results[job_id] = [str(result_path)]

    monkeypatch.setattr(main, "_run_job", fake_run_job)
    response = client.post(
        "/generate/texture-view",
        data={"prompt": "  cobalt ceramic glaze  ", "seed": "12"},
        files={
            "image": ("surface.png", image_data, "image/png"),
            "mask": ("mask.png", mask_data, "image/png"),
            "reference": ("art.png", reference_data, "image/png"),
        },
    )

    assert response.status_code == 200, response.text
    job = response.json()
    assert job["seed"] == 12
    assert job["seeds"] == [12]
    assert job["generation_parameters"] == {"texture_view": True, "strength": 1.0}
    assert client.get(f"/jobs/{job['job_id']}").json()["status"] == "completed"
    result = client.get(f"/jobs/{job['job_id']}/result/0")
    assert result.status_code == 200
    assert result.headers["content-type"] == "image/png"
    assert result.content == b"mock-png"

    assert captured["texture_view"] == {
        "image": image_data,
        "mask": mask_data,
        "reference": reference_data,
    }
    assert "cobalt ceramic glaze" in captured["prompt"]
    assert captured["seeds"] == [12]
    assert captured["width"] == captured["height"] == 512
    assert captured["num_steps"] == 4
    assert captured["guidance_scale"] == 1.0


def test_texture_endpoint_returns_501_when_worker_is_not_flux2_klein(client, monkeypatch):
    monkeypatch.setattr(config, "FLUX2_KLEIN_ENABLED", False)
    image_data, mask_data, reference_data = _valid_payloads()

    response = client.post(
        "/generate/texture-view",
        data={"prompt": "blue glaze"},
        files={
            "image": ("surface.png", image_data, "image/png"),
            "mask": ("mask.png", mask_data, "image/png"),
            "reference": ("art.png", reference_data, "image/png"),
        },
    )

    assert response.status_code == 501


def test_texture_endpoint_rejects_bad_image_mask_and_prompt(client, monkeypatch):
    monkeypatch.setattr(config, "FLUX2_KLEIN_ENABLED", True)
    image_data, mask_data, reference_data = _valid_payloads()
    response = client.post(
        "/generate/texture-view",
        data={"prompt": "  "},
        files={
            "image": ("surface.png", image_data, "image/png"),
            "mask": ("mask.png", _png(Image.new("L", (512, 512), 0)), "image/png"),
            "reference": ("art.png", reference_data, "image/png"),
        },
    )
    assert response.status_code == 422

    response = client.post(
        "/generate/texture-view",
        data={"prompt": "blue glaze"},
        files={
            "image": ("surface.png", image_data, "image/png"),
            "mask": ("mask.png", mask_data, "image/png"),
            "reference": ("art.png", b"not an image", "image/png"),
        },
    )
    assert response.status_code == 422
