"""Private queue adapter. The web tier owns jobs, consent, budgets and assets."""
import base64
import binascii
import io
import math
import os

import fal_client
import httpx
from fal_client.client import FalClientHTTPError
from fastapi import APIRouter, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

router = APIRouter(prefix="/mesh")
MODEL = "fal-ai/hunyuan3d-v3/text-to-3d"
IMAGE_MODEL = "fal-ai/hunyuan3d-v3/image-to-3d"
PARAMETERS = {"enable_pbr": True, "face_count": 40000, "generate_type": "LowPoly", "polygon_type": "triangle"}
MESHY_MODEL = "meshy/v2/text-to-3d"
MESHY_IMAGE_MODEL = "meshy/v2/image-to-3d"
MESHY_API_BASE = "https://api.meshy.ai/openapi/v2"
MESHY_USER_AGENT = "openflipbook/0.1.0"
MESHY_PROMPT_MAX_LENGTH = 800
MESHY_PARAMETERS: dict[str, object] = {
    "ai_model": "latest",
    "should_texture": True,
    "texture_model": "meshy-7",
    "enable_pbr": True,
    "should_remesh": True,
    "topology": "triangle",
    "target_polycount": 40000,
    "target_formats": ["glb"],
}


def _mesh_provider() -> str:
    return (os.environ.get("MESH_PROVIDER") or "fal").strip().lower()


def _provider_spec(provider: str, image: bool) -> tuple[str, dict[str, object], str] | None:
    if provider == "fal":
        return (IMAGE_MODEL if image else MODEL, PARAMETERS, "FAL_KEY")
    if provider == "meshy":
        return (MESHY_IMAGE_MODEL if image else MESHY_MODEL, MESHY_PARAMETERS, "MESHY_API_KEY")
    return None


def configuration(image: bool = False) -> dict[str, object]:
    prefix = "MESH_IMAGE" if image else "MESH"
    spec = _provider_spec(_mesh_provider(), image)
    try:
        reservation = float(os.environ.get(f"{prefix}_RESERVATION_USD", "0"))
    except ValueError:
        reservation = 0
    if spec is None:
        return {"enabled": False, "model": IMAGE_MODEL if image else MODEL, "reservation": 0,
                "parameters": PARAMETERS, "reason": "Unsupported MESH_PROVIDER. Use 'fal' or 'meshy'."}
    model, parameters, key_env = spec
    enabled = (os.environ.get(f"{prefix}_GENERATION_ENABLED") == "1"
               and bool(os.environ.get("SHARED_TOKEN"))
               and bool(os.environ.get(key_env))
               and math.isfinite(reservation) and 0 < reservation <= 10)
    return {"enabled": enabled, "model": model, "reservation": reservation if enabled else 0,
            "parameters": parameters, "reason": None if enabled else "3D generation needs a provider key, shared token and an operator-set cost reservation."}


@router.get("/capabilities")
async def capabilities() -> dict[str, object]:
    return configuration()


@router.get("/image-capabilities")
async def image_capabilities() -> dict[str, object]:
    return configuration(image=True)


class MeshInput(BaseModel):
    prompt: str = Field(min_length=3, max_length=1024)
    model: str | None = None
    reservation: float | None = None
    parameters: dict[str, object] | None = None
    input_image_url: str | None = Field(default=None, max_length=16_777_300)


def checked_image(value: str | None) -> str:
    if not value or not value.startswith("data:image/png;base64,"):
        raise HTTPException(400, "A private PNG image input is required")
    try:
        raw = base64.b64decode(value.split(",", 1)[1], validate=True)
        if not raw or len(raw) > 12 * 1024 * 1024:
            raise ValueError("Invalid input size")
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != "PNG" or not (32 <= image.width <= 2048 and 32 <= image.height <= 2048) or getattr(image, "n_frames", 1) != 1:
                raise ValueError("Invalid image")
            image.verify()
    except (ValueError, OSError, binascii.Error, Image.DecompressionBombError) as error:
        raise HTTPException(400, "Invalid private image input") from error
    return value


def _validate_submit(
    body: MeshInput, config: dict[str, object], model: str, parameters: dict[str, object], image: bool,
) -> str:
    if ((body.model is not None and body.model != model)
            or (body.reservation is not None and body.reservation != config["reservation"])
            or (body.parameters is not None and body.parameters != parameters)):
        raise HTTPException(409, "3D generation configuration changed")
    prompt = body.prompt.strip()
    if not prompt:
        raise HTTPException(400, "A prompt is required")
    if not image and body.input_image_url is not None:
        raise HTTPException(400, "Image input requires the image model")
    return prompt


async def _submit_fal(model: str, inputs: dict[str, object]) -> dict[str, object]:
    # fal_client.submit_async itself retries POSTs on transport/HTTP failures.
    # Use one HTTP request and also opt out of the provider's queue retries.
    async with httpx.AsyncClient(timeout=60, follow_redirects=False,
                                 transport=httpx.AsyncHTTPTransport(retries=0)) as client:
        response = await client.post(
            f"https://queue.fal.run/{model}",
            headers={"Authorization": f"Key {os.environ['FAL_KEY']}", "X-Fal-No-Retry": "1"},
            json={**inputs, **PARAMETERS},
        )
        response.raise_for_status()
    return {"request_id": response.json()["request_id"], "model": model}


async def _submit_meshy(model: str, inputs: dict[str, object]) -> dict[str, object]:
    endpoint = "image-to-3d" if model == MESHY_IMAGE_MODEL else "text-to-3d"
    # Use one HTTP request with transport retries and redirect following disabled.
    async with httpx.AsyncClient(timeout=60, follow_redirects=False,
                                 transport=httpx.AsyncHTTPTransport(retries=0)) as client:
        response = await client.post(
            f"{MESHY_API_BASE}/{endpoint}",
            headers={"Authorization": f"Bearer {os.environ['MESHY_API_KEY']}", "User-Agent": MESHY_USER_AGENT},
            json={**inputs, **MESHY_PARAMETERS},
        )
        response.raise_for_status()
    data = response.json()
    task_id = data.get("id") or data.get("result")
    if not isinstance(task_id, str) or not task_id:
        raise HTTPException(502, "Missing provider task id")
    return {"request_id": task_id, "model": model}


@router.post("/submit")
async def submit(body: MeshInput) -> dict[str, object]:
    provider = _mesh_provider()
    image = body.model in (IMAGE_MODEL, MESHY_IMAGE_MODEL)
    spec = _provider_spec(provider, image)
    config = configuration(image=True) if image else configuration()
    if not config["enabled"] or spec is None:
        raise HTTPException(503, "3D generation is not configured")
    model, parameters, _ = spec
    prompt = _validate_submit(body, config, model, parameters, image)
    if provider == "meshy":
        if not image and len(prompt) > MESHY_PROMPT_MAX_LENGTH:
            raise HTTPException(400, f"Meshy prompt must be at most {MESHY_PROMPT_MAX_LENGTH} characters")
        meshy_inputs: dict[str, object] = {"image_url": checked_image(body.input_image_url)} if image else {"prompt": prompt}
        return await _submit_meshy(model, meshy_inputs)
    # The image endpoint has no prompt field. The web label is provenance only.
    fal_inputs: dict[str, object] = {"input_image_url": checked_image(body.input_image_url)} if image else {"prompt": prompt}
    return await _submit_fal(model, fal_inputs)


async def _status_fal(request_id: str, model: str) -> dict[str, object]:
    if not os.environ.get("SHARED_TOKEN") or not os.environ.get("FAL_KEY"):
        raise HTTPException(503, "3D provider unavailable")
    state = await fal_client.status_async(model, request_id)
    if isinstance(state, fal_client.Queued):
        return {"status": "queued"}
    if isinstance(state, fal_client.InProgress):
        return {"status": "running"}
    if not isinstance(state, fal_client.Completed):
        raise HTTPException(502, "Unknown provider status")
    if state.error:
        return {"status": "failed", "error": "The provider failed this generation. No automatic retry was submitted."}
    try:
        result = await fal_client.result_async(model, request_id)
    except FalClientHTTPError as error:
        # A completed request with rejected input is terminal. Auth, rate limits
        # and transport/server failures remain retryable reads, never new jobs.
        if error.status_code == 422:
            return {"status": "failed", "error": "The provider rejected this generation. No automatic retry was submitted."}
        raise
    return {"status": "ready", "model_glb": result.get("model_glb"), "seed": result.get("seed")}


async def _status_meshy(request_id: str) -> dict[str, object]:
    if not os.environ.get("SHARED_TOKEN") or not os.environ.get("MESHY_API_KEY"):
        raise HTTPException(503, "3D provider unavailable")
    async with httpx.AsyncClient(timeout=60, follow_redirects=False) as client:
        response = await client.get(
            f"{MESHY_API_BASE}/tasks/{request_id}",
            headers={"Authorization": f"Bearer {os.environ['MESHY_API_KEY']}", "User-Agent": MESHY_USER_AGENT},
        )
        response.raise_for_status()
    data = response.json()
    state = data.get("status")
    if state == "PENDING":
        return {"status": "queued"}
    if state == "IN_PROGRESS":
        return {"status": "running"}
    if state in ("FAILED", "CANCELED", "EXPIRED"):
        return {"status": "failed", "error": "The provider failed this generation. No automatic retry was submitted."}
    if state != "SUCCEEDED":
        raise HTTPException(502, "Unknown provider status")
    output = data.get("output") if isinstance(data.get("output"), dict) else {}
    model_urls = output.get("model_urls") if isinstance(output.get("model_urls"), dict) else data.get("model_urls")
    glb_url = model_urls.get("glb") if isinstance(model_urls, dict) else None
    return {"status": "ready", "model_glb": {"url": glb_url} if isinstance(glb_url, str) else None, "seed": None}


@router.get("/requests/{request_id}")
async def status(request_id: str, model: str = MODEL) -> dict[str, object]:
    if len(request_id) > 100 or not all(c.isalnum() or c in "_-" for c in request_id):
        raise HTTPException(400, "Invalid request id")
    if model in (MESHY_MODEL, MESHY_IMAGE_MODEL):
        return await _status_meshy(request_id)
    if model in (MODEL, IMAGE_MODEL):
        return await _status_fal(request_id, model)
    raise HTTPException(400, "Unsupported mesh model")
