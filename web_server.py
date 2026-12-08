from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
import re
import shutil
import socket
import stat
import threading
import uuid
import webbrowser
import zipfile
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import keyring
import numpy as np
import requests
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageCms, ImageOps
import uvicorn

from model_providers import (
    PROVIDER_OPTIONS,
    format_api_error,
    generate_image,
    model_catalog_url,
)
from workbench_core import (
    APP_NAME,
    APP_ROOT,
    ASSET_PSD,
    EXPORT_DIR,
    CUSTOMER_IMAGE_BUDGET_RMB,
    KEYRING_SERVICE,
    PRINT_DPI,
    PRINT_HEIGHT,
    PRINT_WIDTH,
    COMPOSITION_WIDTH,
    COMPOSITION_HEIGHT,
    PROJECT_DIR,
    SCENE_NAMES,
    SETTINGS_PATH,
    USER_DIR,
    Artwork,
    ModelProfile,
    RepairProfile,
    RENDERER_VERSION,
    build_image_prompt,
    build_template_overlay,
    compose_customer_subject,
    ensure_scenes,
    fit_print_canvas,
    fit_mockup_canvas,
    fit_without_cropping,
    load_calibrations,
    load_json,
    model_profile_from_data,
    render_scene,
    safe_name,
    save_json,
    segment_customer_subject,
    validate_customer_image,
)
from model_providers import edit_image, probe_image_edit_endpoint


WEB_DIR = APP_ROOT / "web"
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
MAX_GENERATION_WORKERS = 5
GENERATION_EXECUTOR = ThreadPoolExecutor(
    max_workers=MAX_GENERATION_WORKERS,
    thread_name_prefix="imprint-generation",
)
PRINT_PREVIEW_LOCKS: dict[str, threading.Lock] = {}
PRINT_PREVIEW_LOCKS_GUARD = threading.Lock()
IMAGE_CACHE_CONTROL = "private, max-age=31536000, immutable"
TEMPLATE_OVERLAY: Image.Image | None = None
PROVIDER_LABELS = {
    "tokenhub_seedream": "TokenHub · Seedream v5 Pro",
    "tokenhub_hy": "TokenHub · Hy Image 3.5",
    "tokenhub_wand": "TokenHub · WAND Vega Image",
    "tokenhub_kling": "TokenHub · Kling Image v3 Omni",
    "openai_images": "OpenAI 兼容图片接口",
}
STYLE_OPTIONS = ["细腻纹理", "平面插画", "几何图形", "字体排版", "写实摄影", "水彩绘画"]
PLACEMENT_OPTIONS = ["满版", "局部构图"]

app = FastAPI(title=APP_NAME, docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


API_KEYS_PATH = USER_DIR / "api_keys.json"
API_KEYS_LOCK = threading.Lock()
CUSTOMER_IMAGE_MAX_BYTES = 20 * 1024 * 1024
CUSTOMER_IMAGE_MAX_PIXELS = 30_000_000
CUSTOMER_IMAGE_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "TIFF": ".tif"}


def _ensure_local_request(request: Request) -> None:
    hostname = request.url.hostname
    allowed_hosts = {"127.0.0.1", "localhost", "testserver"}
    if os.environ.get("IMPRINT_ALLOW_REMOTE", "").lower() in {"1", "true", "yes"}:
        allowed_hosts.update(
            host.strip().lower()
            for host in os.environ.get("IMPRINT_ALLOWED_HOSTS", "").split(",")
            if host.strip()
        )
    if hostname not in allowed_hosts:
        raise HTTPException(status_code=403, detail="工作台只允许本机访问。")
    origin = request.headers.get("origin")
    if origin:
        parsed_origin = urlparse(origin)
        if parsed_origin.hostname not in allowed_hosts:
            raise HTTPException(status_code=403, detail="请求来源不属于本机工作台。")
        if parsed_origin.netloc.lower() != request.headers.get("host", "").lower():
            raise HTTPException(status_code=403, detail="网页来源与工作台地址不一致。")


def _read_api_keys() -> dict[str, str]:
    try:
        data = json.loads(API_KEYS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_api_keys(data: dict[str, str]) -> None:
    API_KEYS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = API_KEYS_PATH.with_suffix(".json.tmp")
    file_descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(file_descriptor, "w", encoding="utf-8") as destination:
        json.dump(data, destination, ensure_ascii=False, indent=2)
        destination.flush()
        os.fsync(destination.fileno())
    temporary.replace(API_KEYS_PATH)
    if os.name != "nt":
        os.chmod(API_KEYS_PATH, stat.S_IRUSR | stat.S_IWUSR)


def _get_api_key(profile_id: str) -> str | None:
    try:
        api_key = keyring.get_password(KEYRING_SERVICE, profile_id)
    except keyring.errors.KeyringError:
        api_key = None
    if api_key:
        return api_key
    with API_KEYS_LOCK:
        return _read_api_keys().get(profile_id)


def _set_api_key(profile_id: str, api_key: str) -> None:
    try:
        keyring.set_password(KEYRING_SERVICE, profile_id, api_key)
    except keyring.errors.KeyringError:
        with API_KEYS_LOCK:
            credentials = _read_api_keys()
            credentials[profile_id] = api_key
            _write_api_keys(credentials)
        return
    with API_KEYS_LOCK:
        credentials = _read_api_keys()
        if profile_id in credentials:
            del credentials[profile_id]
            _write_api_keys(credentials)


def _delete_api_key(profile_id: str) -> None:
    try:
        keyring.delete_password(KEYRING_SERVICE, profile_id)
    except (keyring.errors.KeyringError, keyring.errors.PasswordDeleteError):
        pass
    with API_KEYS_LOCK:
        credentials = _read_api_keys()
        if profile_id in credentials:
            del credentials[profile_id]
            _write_api_keys(credentials)


@app.middleware("http")
async def local_only(request: Request, call_next):
    try:
        _ensure_local_request(request)
    except HTTPException as exc:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
    return await call_next(request)


def _settings() -> dict[str, Any]:
    data = load_json(SETTINGS_PATH, {"profiles": [], "active_profile": ""})
    profiles = []
    for item in data.get("profiles", []):
        legacy_key = str(item.pop("api_key", "")).strip()
        profile = model_profile_from_data(item)
        if legacy_key:
            _set_api_key(profile.profile_id, legacy_key)
        profiles.append(asdict(profile))
    if profiles != data.get("profiles", []):
        data["profiles"] = profiles
        save_json(SETTINGS_PATH, data)
    return data


def _profiles_public(settings: dict[str, Any]) -> list[dict[str, Any]]:
    results = []
    for item in settings.get("profiles", []):
        profile = dict(item)
        profile["has_api_key"] = bool(_get_api_key(profile["profile_id"]))
        results.append(profile)
    return results


def _profile(profile_id: str) -> ModelProfile:
    settings = _settings()
    item = next((value for value in settings.get("profiles", []) if value.get("profile_id") == profile_id), None)
    if item is None:
        raise HTTPException(status_code=404, detail="模型配置不存在。")
    return model_profile_from_data(item)


def _repair_key_id(profile_id: str) -> str:
    return f"customer-image-repair:{profile_id}"


def _repair_profile(settings: dict[str, Any] | None = None) -> RepairProfile | None:
    settings = settings or _settings()
    raw = settings.get("repair_profile")
    if not isinstance(raw, dict):
        return None
    return RepairProfile(**raw)


def _public_repair_profile(profile: RepairProfile | None) -> dict[str, Any] | None:
    if profile is None:
        return None
    value = asdict(profile)
    value["has_api_key"] = bool(_get_api_key(_repair_key_id(profile.profile_id)))
    return value


def _customer_intake_folder(intake_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", intake_id):
        raise HTTPException(status_code=400, detail="来图编号格式无效。")
    folder = (PROJECT_DIR / f"intake_{intake_id}").resolve()
    if folder.parent != PROJECT_DIR.resolve():
        raise HTTPException(status_code=400, detail="来图路径无效。")
    return folder


def _save_customer_intake(intake_id: str, value: dict[str, Any]) -> None:
    save_json(_customer_intake_folder(intake_id) / "processing.json", value)


def _normalize_customer_image(image: Image.Image) -> Image.Image:
    oriented = ImageOps.exif_transpose(image)
    normalized = oriented.convert("RGBA")
    icc_profile = oriented.info.get("icc_profile")
    if not icc_profile:
        return normalized
    try:
        converted_rgb = ImageCms.profileToProfile(
            normalized.convert("RGB"),
            ImageCms.ImageCmsProfile(io.BytesIO(icc_profile)),
            ImageCms.createProfile("sRGB"),
            outputMode="RGB",
        )
    except Exception as exc:
        raise ValueError(f"无法将图片色彩配置转换为 sRGB：{exc}") from exc
    converted = converted_rgb.convert("RGBA")
    converted.putalpha(normalized.getchannel("A"))
    return converted


def _fetch_model_catalog(profile: ModelProfile, api_key: str) -> requests.Response:
    return requests.get(
        model_catalog_url(profile.base_url),
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=15,
    )


def _template_overlay() -> Image.Image:
    global TEMPLATE_OVERLAY
    if TEMPLATE_OVERLAY is not None:
        return TEMPLATE_OVERLAY
    try:
        TEMPLATE_OVERLAY = build_template_overlay()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return TEMPLATE_OVERLAY


def _artwork_folder(artwork_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", artwork_id):
        raise HTTPException(status_code=400, detail="作品编号格式无效。")
    folder = (PROJECT_DIR / artwork_id).resolve()
    if folder.parent != PROJECT_DIR.resolve():
        raise HTTPException(status_code=400, detail="作品路径无效。")
    return folder


def _load_artwork(artwork_id: str) -> Artwork:
    folder = _artwork_folder(artwork_id)
    data = load_json(folder / "artwork.json", None)
    if not isinstance(data, dict):
        raise HTTPException(status_code=404, detail="作品不存在。")
    artwork = Artwork(**data)
    image_path = Path(artwork.image_path)
    if not image_path.is_absolute():
        image_path = (APP_ROOT / image_path).resolve()
    if image_path.parent != folder.resolve() or not image_path.is_file():
        raise HTTPException(status_code=404, detail="作品图案文件不存在。")
    artwork.image_path = str(image_path)
    return artwork


def _preview_renderer_version_path(artwork_id: str) -> Path:
    return _artwork_folder(artwork_id) / "previews" / "renderer_version.txt"


def _read_preview_renderer_version(artwork_id: str) -> str:
    try:
        return _preview_renderer_version_path(artwork_id).read_text(encoding="ascii").strip()
    except OSError:
        return ""


def _write_preview_renderer_version(artwork_id: str) -> None:
    path = _preview_renderer_version_path(artwork_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".txt.tmp")
    temporary.write_text(RENDERER_VERSION, encoding="ascii")
    temporary.replace(path)


def _public_artwork(artwork: Artwork) -> dict[str, Any]:
    value = asdict(artwork)
    image_stat = Path(artwork.image_path).stat()
    image_version = f"{image_stat.st_mtime_ns:x}-{image_stat.st_size:x}"
    value["image_url"] = f"/api/artworks/{artwork.artwork_id}/image?v={image_version}"
    value["print_preview_version"] = _print_preview_version(artwork)
    value["preview_renderer_version"] = _read_preview_renderer_version(artwork.artwork_id)
    value.pop("image_path", None)
    preview_dir = _artwork_folder(artwork.artwork_id) / "previews"
    previews = []
    for index in range(1, 9):
        image_path = preview_dir / f"scene_{index:02d}.png"
        ready = image_path.is_file()
        version = ""
        if ready:
            preview_stat = image_path.stat()
            version = f"{preview_stat.st_mtime_ns:x}-{preview_stat.st_size:x}"
        previews.append({
            "index": index,
            "name": SCENE_NAMES[index - 1],
            "url": f"/api/artworks/{artwork.artwork_id}/previews/{index}.png?v={version}" if ready else f"/api/artworks/{artwork.artwork_id}/previews/{index}.png",
            "version": version,
            "ready": ready,
        })
    value["previews"] = previews
    return value


def _print_preview_version(artwork: Artwork) -> str:
    source_stat = Path(artwork.image_path).stat()
    signature = (
        RENDERER_VERSION,
        source_stat.st_mtime_ns,
        source_stat.st_size,
        artwork.scale,
        artwork.rotation,
        artwork.opacity,
        artwork.x_offset,
        artwork.y_offset,
        artwork.visible,
    )
    return hashlib.sha256(repr(signature).encode("ascii")).hexdigest()[:24]


def _print_preview_lock(artwork_id: str) -> threading.Lock:
    with PRINT_PREVIEW_LOCKS_GUARD:
        return PRINT_PREVIEW_LOCKS.setdefault(artwork_id, threading.Lock())


def _ensure_print_preview(artwork: Artwork, version: str, overlay: bool = False) -> Path:
    folder = _artwork_folder(artwork.artwork_id) / "previews"
    folder.mkdir(parents=True, exist_ok=True)
    suffix = "_overlay" if overlay else ""
    output_path = folder / f"print_{version}{suffix}.png"
    if output_path.is_file():
        return output_path
    with _print_preview_lock(artwork.artwork_id):
        if output_path.is_file():
            return output_path
        with Image.open(artwork.image_path) as source:
            canvas = fit_print_canvas(source, artwork)
        if overlay:
            canvas.alpha_composite(_template_overlay())
        temporary = output_path.with_suffix(".png.tmp")
        canvas.save(temporary, format="PNG", optimize=True)
        temporary.replace(output_path)

        cached_versions = sorted(
            folder.glob("print_*.png"),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
        for stale_path in cached_versions[4:]:
            stale_path.unlink(missing_ok=True)
    return output_path


def _scene_file_version(path: Path) -> str:
    file_stat = path.stat()
    return f"{file_stat.st_mtime_ns:x}-{file_stat.st_size:x}"


def _ensure_artwork_previews_current(artwork: Artwork, force: bool = False) -> list[Path]:
    with _print_preview_lock(artwork.artwork_id):
        preview_dir = _artwork_folder(artwork.artwork_id) / "previews"
        preview_paths = [preview_dir / f"scene_{index:02d}.png" for index in range(1, 9)]
        previews_are_current = (
            _read_preview_renderer_version(artwork.artwork_id) == RENDERER_VERSION
            and all(path.is_file() for path in preview_paths)
        )
        if not force and previews_are_current:
            return preview_paths
        rendered = [
            _render_artwork_scene_unlocked(artwork, index)
            for index in range(1, 9)
        ]
        _write_preview_renderer_version(artwork.artwork_id)
        return rendered


def _all_artworks() -> list[Artwork]:
    artworks = []
    for folder in PROJECT_DIR.iterdir():
        if not folder.is_dir():
            continue
        data = load_json(folder / "artwork.json", None)
        if not isinstance(data, dict):
            continue
        try:
            artwork = Artwork(**data)
            if Path(artwork.image_path).is_file():
                artworks.append(artwork)
        except (TypeError, OSError):
            continue
    return sorted(artworks, key=lambda item: item.created_at, reverse=True)


def _save_artwork(artwork: Artwork) -> None:
    folder = _artwork_folder(artwork.artwork_id)
    folder.mkdir(parents=True, exist_ok=True)
    image_path = folder / "artwork.png"
    if Path(artwork.image_path).is_absolute() and Path(artwork.image_path) != image_path:
        artwork.image_path = str(image_path)
    save_json(folder / "artwork.json", asdict(artwork))


def _render_artwork_scene(artwork: Artwork, index: int) -> Path:
    with _print_preview_lock(artwork.artwork_id):
        return _render_artwork_scene_unlocked(artwork, index)


def _render_artwork_scene_unlocked(artwork: Artwork, index: int) -> Path:
    scenes = ensure_scenes()
    calibrations = load_calibrations()
    if len(scenes) != 8 or len(calibrations) != 8:
        raise ValueError("PSD 场景或透视标定未完整配置，无法生成成品预览。")
    if index < 1 or index > 8:
        raise ValueError("场景编号必须为 1 到 8。")
    with Image.open(artwork.image_path) as source:
        mockup_art = fit_mockup_canvas(fit_print_canvas(source, artwork))
    result = render_scene(scenes[index - 1], mockup_art, calibrations[index - 1])
    preview_dir = _artwork_folder(artwork.artwork_id) / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    output_path = preview_dir / f"scene_{index:02d}.png"
    result.save(output_path, format="PNG")
    return output_path


def _render_missing_previews(artwork: Artwork) -> list[Path]:
    return _ensure_artwork_previews_current(artwork, force=True)


def _update_job(job_id: str, **values: Any) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(values)


def _run_generation(job_id: str, body: dict[str, Any], profile: ModelProfile, api_key: str) -> None:
    _update_job(job_id, status="running", stage="generating", progress=2, message="正在调用图像模型。")
    prompt = body["prompt"].strip()
    style = body["style"]
    placement = body["placement"]
    enriched = build_image_prompt(prompt, style, placement, profile.model)
    try:
        image = generate_image(profile.provider_type, profile.base_url, profile.model, api_key, enriched)
        artwork_id = uuid.uuid4().hex
        folder = PROJECT_DIR / artwork_id
        folder.mkdir(parents=True, exist_ok=True)
        image_path = folder / "artwork.png"
        image.save(image_path, format="PNG")
        artwork = Artwork(
            artwork_id=artwork_id,
            title=prompt[:36].replace("\n", " ") or "未命名作品",
            prompt=prompt,
            profile_id=profile.profile_id,
            model=profile.model,
            provider_type=profile.provider_type,
            template="UV Apple iPhone 17 Pro Max · 天眼阶梯",
            style=style,
            palette=[],
            placement=placement,
            created_at=datetime.now().isoformat(timespec="seconds"),
            image_path=str(image_path),
        )
        _save_artwork(artwork)
        _update_job(job_id, stage="rendering_previews", progress=10, artwork_id=artwork_id, message="图案已保存，正在合成 8 张场景预览。")
        preview_errors = []
        for index in range(1, 9):
            try:
                _render_artwork_scene(artwork, index)
            except Exception as exc:
                preview_errors.append({"index": index, "message": str(exc)})
            _update_job(
                job_id,
                progress=10 + index * 11,
                message=f"场景预览 {index}/8 已处理。",
                preview_errors=preview_errors,
            )
        if not preview_errors:
            with _print_preview_lock(artwork_id):
                _write_preview_renderer_version(artwork_id)
        _update_job(
            job_id,
            status="succeeded",
            stage="complete",
            progress=100,
            message="作品已保存。" if not preview_errors else "作品已保存，部分场景预览失败，可逐张重试。",
            artwork_id=artwork_id,
            preview_errors=preview_errors,
            completed_at=datetime.now().isoformat(timespec="seconds"),
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            stage="failed",
            message=str(exc),
            completed_at=datetime.now().isoformat(timespec="seconds"),
        )


def _customer_intake_state(intake_id: str, job: dict[str, Any]) -> None:
    folder = _customer_intake_folder(intake_id)
    save_json(folder / "processing.json", {
        "intake_id": intake_id,
        "source_type": "customer_upload",
        "original_name": job.get("original_name", ""),
        "description": job.get("description", ""),
        "status": job.get("status", ""),
        "stage": job.get("stage", ""),
        "progress": job.get("progress", 0),
        "message": job.get("message", ""),
        "attempt": job.get("attempt", 0),
        "spent_rmb": round(float(job.get("spent_rmb", 0)), 4),
        "budget_rmb": CUSTOMER_IMAGE_BUDGET_RMB,
        "actual_artwork_id": job.get("artwork_id", ""),
        "validation": job.get("validation", {}),
        "attempt_log": job.get("attempt_log", []),
        "created_at": job.get("created_at", ""),
        "completed_at": job.get("completed_at", ""),
    })


def _customer_job_update(job_id: str, **values: Any) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise ValueError("客户来图任务状态已丢失。")
        job.update(values)
        snapshot = dict(job)
        snapshot.setdefault("spent_rmb", 0.0)
        snapshot.setdefault("budget_rmb", CUSTOMER_IMAGE_BUDGET_RMB)
    _customer_intake_state(snapshot["intake_id"], snapshot)
    return snapshot


def _redact_customer_secret(message: str, api_key: str) -> str:
    return message.replace(api_key, "[redacted]") if api_key else message


def _create_customer_artwork(
    job: dict[str, Any],
    processed_image: Image.Image,
    repair_profile: RepairProfile,
    validation: dict[str, Any],
) -> Artwork:
    artwork_id = uuid.uuid4().hex
    folder = PROJECT_DIR / artwork_id
    folder.mkdir(parents=True, exist_ok=True)
    image_path = folder / "artwork.png"
    processed_image.convert("RGBA").save(image_path, format="PNG")
    source_folder = folder / "customer_source"
    source_folder.mkdir(parents=True, exist_ok=True)
    intake_folder = _customer_intake_folder(job["intake_id"])
    source_path = intake_folder / "original_upload"
    source_extension = Path(job.get("original_name", "")).suffix.lower()
    allowed_extensions = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
    if source_extension not in allowed_extensions:
        source_extension = ".img"
    shutil.copyfile(source_path, source_folder / f"original{source_extension}")
    metadata = {
        "intake_id": job["intake_id"],
        "original_name": job.get("original_name", ""),
        "repair_model": repair_profile.model,
        "repair_profile_id": repair_profile.profile_id,
        "estimated_cost_per_call_rmb": repair_profile.estimated_cost_rmb,
        "spent_rmb": round(float(job.get("spent_rmb", 0)), 4),
        "budget_rmb": CUSTOMER_IMAGE_BUDGET_RMB,
        "attempt": job.get("attempt", 0),
        "validation": validation,
        "attempt_log": job.get("attempt_log", []),
        "mask_source": "local-rembg",
        "safe_area_source": "vendor-reference-estimate",
    }
    save_json(source_folder / "processing.json", metadata)
    artwork = Artwork(
        artwork_id=artwork_id,
        title=(Path(job.get("original_name", "")).stem or "客户来图")[:36],
        prompt=job.get("description", "") or "客户来图自动适配与背景修整",
        profile_id=repair_profile.profile_id,
        model=repair_profile.model,
        template="UV Apple iPhone 17 Pro Max · 天眼阶梯",
        style="客户来图修整",
        palette=[],
        placement="满版",
        created_at=datetime.now().isoformat(timespec="seconds"),
        image_path=str(image_path),
        source_type="customer_upload",
        validation_status="passed",
        customer_intake_id=job["intake_id"],
        repair_cost_rmb=float(job.get("spent_rmb", 0)),
    )
    _save_artwork(artwork)
    return artwork


def _customer_repair_prompt(description: str, attempt: int, validation: dict[str, Any] | None) -> str:
    prompt = (
        "Edit the supplied phone-case artwork canvas. Preserve the customer's main subject identity and recognizable details. "
        "Keep the complete subject inside the protected opaque mask and inside the yellow safe area. "
        "The subject must remain no wider than 70% and no taller than 35% of the 1132x2264 portrait canvas. "
        "Keep the top 35% free of important subject details for the camera cutout. "
        "Extend or harmonize only the editable background to every canvas edge. Do not add a phone case, camera holes, logos, text, or watermark."
    )
    if description:
        prompt += f" Customer direction: {description[:1200]}"
    if attempt > 1 and validation:
        prompt += (
            " The previous result failed automatic safe-area validation. "
            f"Measured subject bounds: {validation.get('subject_bounds')}; "
            f"subject pixels outside safe area: {validation.get('outside_safe_ratio', 0):.3%}; "
            f"size limit passed: {validation.get('within_size_cap')}. "
            "Make the complete subject smaller and keep it centered in the lower safe zone."
        )
    return prompt


def _run_customer_image_job(
    job_id: str,
    repair_profile: RepairProfile,
    api_key: str,
) -> None:
    with JOBS_LOCK:
        initial_job = dict(JOBS[job_id])
    intake_id = initial_job["intake_id"]
    intake_folder = _customer_intake_folder(intake_id)
    spent = 0.0
    attempt_log: list[dict[str, Any]] = []
    current_validation: dict[str, Any] = {}
    try:
        source_path = intake_folder / "original_normalized.png"
        with Image.open(source_path) as source_image:
            source = ImageOps.exif_transpose(source_image).convert("RGBA")
        _customer_job_update(
            job_id,
            status="running",
            stage="segmenting",
            progress=5,
            message="正在识别并分割主体。",
        )
        subject_mask, subject_bounds, confidence = segment_customer_subject(source)
        prepared, keep_mask = compose_customer_subject(source, subject_mask, subject_bounds)
        prepared.save(intake_folder / "prepared.png", format="PNG")
        keep_mask.save(intake_folder / "keep_subject_mask.png", format="PNG")

        current_image = prepared
        estimated_cost = float(repair_profile.estimated_cost_rmb)
        attempt = 0
        passed = False
        final_validation: dict[str, Any] = {
            "initial_subject_bounds": list(subject_bounds),
            "initial_subject_coverage": confidence,
        }
        while spent + estimated_cost <= CUSTOMER_IMAGE_BUDGET_RMB + 1e-9:
            attempt += 1
            _customer_job_update(
                job_id,
                status="running",
                stage="editing",
                attempt=attempt,
                progress=min(15 + attempt * 12, 75),
                spent_rmb=spent,
                attempt_log=attempt_log,
                message=f"正在修整背景并验证主体安全区，第 {attempt} 轮。",
            )
            round_prompt = _customer_repair_prompt(
                initial_job.get("description", ""),
                attempt,
                current_validation,
            )
            try:
                candidate, actual_cost = edit_image(
                    repair_profile.base_url,
                    repair_profile.model,
                    api_key,
                    round_prompt,
                    current_image,
                    keep_mask,
                )
            except Exception as exc:
                spent = round(spent + estimated_cost, 6)
                attempt_log.append({
                    "attempt": attempt,
                    "status": "request_failed",
                    "message": _redact_customer_secret(str(exc), api_key)[:800],
                    "charged_cost_rmb": estimated_cost,
                })
                raise

            charged_cost = estimated_cost if actual_cost is None else actual_cost
            spent = round(spent + charged_cost, 6)
            candidate = fit_without_cropping(candidate, (COMPOSITION_WIDTH, COMPOSITION_HEIGHT))
            candidate.save(intake_folder / f"candidate_{attempt:02d}.png", format="PNG")
            try:
                passed, current_validation, candidate_subject_mask = validate_customer_image(candidate)
            except Exception as exc:
                passed = False
                current_validation = {"validation_error": str(exc)[:500]}
                candidate_subject_mask = keep_mask
            final_validation = {
                **current_validation,
                "initial_subject_bounds": list(subject_bounds),
                "initial_subject_coverage": confidence,
            }
            attempt_log.append({
                "attempt": attempt,
                "status": "passed" if passed else "validation_failed",
                "actual_cost_rmb": actual_cost,
                "charged_cost_rmb": charged_cost,
                "validation": current_validation,
            })
            _customer_job_update(
                job_id,
                attempt=attempt,
                spent_rmb=spent,
                attempt_log=attempt_log,
                validation=final_validation,
                progress=min(20 + attempt * 14, 82),
                stage="validating",
                message=(
                    "主体安全区检查通过，正在生成作品与 8 张场景图。"
                    if passed else "主体尚未完全进入安全区，将在预算内自动修整重试。"
                ),
            )
            if passed:
                break
            if spent + estimated_cost > CUSTOMER_IMAGE_BUDGET_RMB + 1e-9:
                break
            current_image = candidate
            keep_mask = candidate_subject_mask

        if not passed:
            if spent >= CUSTOMER_IMAGE_BUDGET_RMB:
                reason = f"已达到每张 ¥{CUSTOMER_IMAGE_BUDGET_RMB:.2f} 修整预算，主体仍未通过安全区校验。"
            else:
                reason = "剩余预算不足以再完成一轮修整，主体未通过安全区校验。"
            _customer_job_update(
                job_id,
                status="failed",
                stage="failed",
                progress=100,
                spent_rmb=spent,
                attempt_log=attempt_log,
                validation=final_validation,
                message=reason,
                completed_at=datetime.now().isoformat(timespec="seconds"),
            )
            return

        if spent > CUSTOMER_IMAGE_BUDGET_RMB + 1e-9:
            raise ValueError(
                f"修图接口报告费用 ¥{spent:.2f}，超过每张 ¥{CUSTOMER_IMAGE_BUDGET_RMB:.2f} 上限；结果保留但不允许导出。"
            )
        _customer_job_update(
            job_id,
            stage="rendering_previews",
            progress=85,
            spent_rmb=spent,
            attempt_log=attempt_log,
            validation=final_validation,
            message="安全区检查通过，正在生成印刷稿与 8 张样品图。",
        )
        output_art = fit_without_cropping(current_image, (COMPOSITION_WIDTH, COMPOSITION_HEIGHT))
        artwork = _create_customer_artwork(
            {**initial_job, "intake_id": intake_id, "spent_rmb": spent, "attempt": attempt, "attempt_log": attempt_log},
            output_art,
            repair_profile,
            final_validation,
        )
        preview_errors = []
        for index in range(1, 9):
            try:
                _render_artwork_scene(artwork, index)
            except Exception as exc:
                preview_errors.append({"index": index, "message": str(exc)})
        if not preview_errors:
            with _print_preview_lock(artwork.artwork_id):
                _write_preview_renderer_version(artwork.artwork_id)
        _customer_job_update(
            job_id,
            status="succeeded",
            stage="complete",
            progress=100,
            artwork_id=artwork.artwork_id,
            preview_errors=preview_errors,
            spent_rmb=spent,
            attempt=attempt,
            validation=final_validation,
            attempt_log=attempt_log,
            message=(
                "来图修整与安全区校验完成，作品可导出。"
                if not preview_errors else "来图修整通过，但部分场景预览失败。"
            ),
            completed_at=datetime.now().isoformat(timespec="seconds"),
        )
    except Exception as exc:
        _customer_job_update(
            job_id,
            status="failed",
            stage="failed",
            progress=100,
            spent_rmb=spent,
            attempt_log=attempt_log,
            validation=current_validation,
            message=_redact_customer_secret(str(exc), api_key),
            completed_at=datetime.now().isoformat(timespec="seconds"),
        )


@app.get("/", response_class=HTMLResponse)
def index():
    return (WEB_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {"ok": True, "app": APP_NAME}


@app.get("/api/providers")
def providers():
    return [
        {"id": provider_id, "label": PROVIDER_LABELS.get(provider_id, provider_id), **option}
        for provider_id, option in PROVIDER_OPTIONS.items()
    ]


@app.get("/api/models")
def list_models():
    settings = _settings()
    return {"profiles": _profiles_public(settings), "active_profile": settings.get("active_profile", "")}


@app.put("/api/models")
def save_models(body: dict[str, Any]):
    raw_profiles = body.get("profiles")
    if not isinstance(raw_profiles, list):
        raise HTTPException(status_code=400, detail="配置列表格式无效。")
    previous = _settings()
    previous_ids = {item["profile_id"] for item in previous.get("profiles", [])}
    saved_profiles = []
    seen_ids = set()
    for raw in raw_profiles:
        provider_type = raw.get("provider_type")
        if provider_type not in PROVIDER_OPTIONS:
            raise HTTPException(status_code=400, detail="请选择支持的接口类型。")
        profile_id = str(raw.get("profile_id") or uuid.uuid4().hex)
        if profile_id in seen_ids:
            raise HTTPException(status_code=400, detail="配置编号重复。")
        seen_ids.add(profile_id)
        name = str(raw.get("name", "")).strip()
        base_url = str(raw.get("base_url", "")).strip().rstrip("/")
        model = str(raw.get("model", "")).strip()
        if not name or not base_url or not model:
            raise HTTPException(status_code=400, detail="每套配置都需要名称、API 地址和模型 ID。")
        if urlparse(base_url).scheme not in {"http", "https"} or not urlparse(base_url).netloc:
            raise HTTPException(status_code=400, detail=f"配置“{name}”的 API 地址无效。")
        api_key = str(raw.get("api_key", "")).strip()
        if api_key:
            _set_api_key(profile_id, api_key)
        profile = ModelProfile(profile_id, name, base_url, model, provider_type)
        saved_profiles.append(asdict(profile))
    active_profile = str(body.get("active_profile", ""))
    if active_profile not in seen_ids:
        active_profile = saved_profiles[0]["profile_id"] if saved_profiles else ""
    data = {**previous, "profiles": saved_profiles, "active_profile": active_profile}
    save_json(SETTINGS_PATH, data)
    for removed_id in previous_ids - seen_ids:
        _delete_api_key(removed_id)
    return {"profiles": _profiles_public(data), "active_profile": active_profile}


@app.put("/api/models/active")
def set_active_model(body: dict[str, Any]):
    profile_id = str(body.get("profile_id", ""))
    settings = _settings()
    if profile_id and not any(item.get("profile_id") == profile_id for item in settings.get("profiles", [])):
        raise HTTPException(status_code=404, detail="模型配置不存在。")
    settings["active_profile"] = profile_id
    save_json(SETTINGS_PATH, settings)
    return {"active_profile": profile_id}


@app.post("/api/models/test")
def test_model_connection(body: dict[str, Any]):
    profile = _profile(str(body.get("profile_id", "")))
    api_key = _get_api_key(profile.profile_id)
    if not api_key:
        raise HTTPException(status_code=400, detail="请先保存 API Key。")
    try:
        response = _fetch_model_catalog(profile, api_key)
    except requests.RequestException as exc:
        return {"ok": False, "message": f"无法访问模型目录：{exc}"}
    if not response.ok:
        if response.status_code in {404, 405, 501}:
            return {"ok": False, "message": f"服务可访问，但未提供兼容的模型列表接口（HTTP {response.status_code}）。"}
        return {"ok": False, "message": format_api_error(response)}
    try:
        payload = response.json()
    except ValueError:
        return {"ok": False, "message": "服务可访问，但模型列表返回格式不是 JSON。"}
    models = payload.get("data", []) if isinstance(payload, dict) else []
    found = any(isinstance(item, dict) and item.get("id") == profile.model for item in models)
    if not found:
        return {"ok": False, "message": f"地址与鉴权可访问，但目录中未找到模型 ID {profile.model}。此测试没有生成图片。"}
    return {"ok": True, "message": "连接成功，当前模型可在目录中找到。此测试没有生成图片。"}


@app.get("/api/repair-model")
def get_repair_model():
    return {"profile": _public_repair_profile(_repair_profile())}


@app.put("/api/repair-model")
def save_repair_model(body: dict[str, Any]):
    previous_settings = _settings()
    previous = _repair_profile(previous_settings)
    if body.get("enabled") is False:
        if previous:
            _delete_api_key(_repair_key_id(previous.profile_id))
        updated = {key: value for key, value in previous_settings.items() if key != "repair_profile"}
        save_json(SETTINGS_PATH, updated)
        return {"profile": None}

    profile_id = str(body.get("profile_id") or (previous.profile_id if previous else uuid.uuid4().hex))
    name = str(body.get("name", "")).strip()
    base_url = str(body.get("base_url", "")).strip().rstrip("/")
    model = str(body.get("model", "")).strip()
    try:
        estimated_cost = float(body.get("estimated_cost_rmb", 0))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="请填写有效的单次修图估价。") from exc
    if not name or not base_url or not model:
        raise HTTPException(status_code=400, detail="修图模型需要名称、API 地址和模型 ID。")
    parsed_url = urlparse(base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise HTTPException(status_code=400, detail="修图模型 API 地址无效。")
    if not 0 < estimated_cost <= CUSTOMER_IMAGE_BUDGET_RMB:
        raise HTTPException(
            status_code=400,
            detail=f"单次修图估价必须大于 ¥0 且不高于每张 ¥{CUSTOMER_IMAGE_BUDGET_RMB:.2f} 预算。",
        )
    api_key = str(body.get("api_key", "")).strip()
    if api_key:
        _set_api_key(_repair_key_id(profile_id), api_key)
    elif previous is None and not _get_api_key(_repair_key_id(profile_id)):
        raise HTTPException(status_code=400, detail="请填写修图模型 API Key。")
    profile = RepairProfile(profile_id, name, base_url, model, estimated_cost)
    updated = {**previous_settings, "repair_profile": asdict(profile)}
    save_json(SETTINGS_PATH, updated)
    if previous and previous.profile_id != profile_id:
        _delete_api_key(_repair_key_id(previous.profile_id))
    return {"profile": _public_repair_profile(profile)}


@app.post("/api/repair-model/test")
def test_repair_model():
    profile = _repair_profile()
    if profile is None:
        raise HTTPException(status_code=400, detail="请先保存修图模型配置。")
    api_key = _get_api_key(_repair_key_id(profile.profile_id))
    if not api_key:
        raise HTTPException(status_code=400, detail="请先保存修图模型 API Key。")
    model_profile = ModelProfile(
        profile.profile_id,
        profile.name,
        profile.base_url,
        profile.model,
        "openai_images",
    )
    try:
        catalog = _fetch_model_catalog(model_profile, api_key)
    except requests.RequestException as exc:
        return {"ok": False, "message": f"无法访问模型目录：{exc}"}
    if not catalog.ok:
        if catalog.status_code in {404, 405, 501}:
            return {"ok": False, "message": f"服务未提供兼容模型目录（HTTP {catalog.status_code}）。"}
        return {"ok": False, "message": format_api_error(catalog)}
    try:
        payload = catalog.json()
    except ValueError:
        return {"ok": False, "message": "模型目录返回的不是 JSON。"}
    models = payload.get("data", []) if isinstance(payload, dict) else []
    if not any(isinstance(item, dict) and item.get("id") == profile.model for item in models):
        return {"ok": False, "message": f"模型目录中未找到 {profile.model}。未发送图片，也未产生费用。"}
    route_ok, route_message = probe_image_edit_endpoint(profile.base_url, api_key)
    return {
        "ok": route_ok,
        "message": f"模型目录可访问。{route_message} 此测试没有发送图片或产生修图费用。",
    }


@app.post("/api/customer-images")
async def create_customer_image(
    file: UploadFile = File(...),
    description: str = Form(""),
):
    repair_profile = _repair_profile()
    if repair_profile is None:
        raise HTTPException(status_code=400, detail="请先在模型配置中保存独立修图模型。")
    api_key = _get_api_key(_repair_key_id(repair_profile.profile_id))
    if not api_key:
        raise HTTPException(status_code=400, detail="请先保存修图模型 API Key。")
    if repair_profile.estimated_cost_rmb > CUSTOMER_IMAGE_BUDGET_RMB:
        raise HTTPException(
            status_code=400,
            detail=f"修图模型单次估价高于每张 ¥{CUSTOMER_IMAGE_BUDGET_RMB:.2f} 上限，无法启动自动修整。",
        )

    contents = await file.read(CUSTOMER_IMAGE_MAX_BYTES + 1)
    await file.close()
    if len(contents) > CUSTOMER_IMAGE_MAX_BYTES:
        raise HTTPException(status_code=413, detail="来图文件超过 20 MB 上限。")
    try:
        with Image.open(io.BytesIO(contents)) as probe:
            image_format = (probe.format or "").upper()
            width, height = probe.size
            if image_format not in CUSTOMER_IMAGE_FORMATS:
                raise HTTPException(status_code=415, detail="仅支持 JPEG、PNG、WebP 或 TIFF 图片。")
            if width < 64 or height < 64 or width * height > CUSTOMER_IMAGE_MAX_PIXELS:
                raise HTTPException(status_code=413, detail="图片尺寸须至少为 64 × 64，且不超过 3000 万像素。")
            probe.verify()
        with Image.open(io.BytesIO(contents)) as source:
            normalized = _normalize_customer_image(source)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"无法读取客户图片：{exc}") from exc

    intake_id = uuid.uuid4().hex
    folder = _customer_intake_folder(intake_id)
    folder.mkdir(parents=True, exist_ok=False)
    extension = CUSTOMER_IMAGE_FORMATS[image_format]
    original_name = Path(file.filename or f"customer-image{extension}").name[:180]
    (folder / "original_upload").write_bytes(contents)
    normalized.save(folder / "original_normalized.png", format="PNG")
    prompt = str(description).strip()[:1200]
    job_id = uuid.uuid4().hex
    job = {
        "job_id": job_id,
        "job_type": "customer_image",
        "intake_id": intake_id,
        "title": f"客户来图 · {Path(original_name).stem[:28]}",
        "status": "queued",
        "stage": "queued",
        "progress": 0,
        "message": "来图已保存，等待主体识别。",
        "artwork_id": "",
        "preview_errors": [],
        "attempt": 0,
        "spent_rmb": 0.0,
        "budget_rmb": CUSTOMER_IMAGE_BUDGET_RMB,
        "attempt_log": [],
        "validation": {},
        "original_name": original_name,
        "description": prompt,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    _customer_intake_state(intake_id, job)
    GENERATION_EXECUTOR.submit(_run_customer_image_job, job_id, repair_profile, api_key)
    return {"job_id": job_id, "intake_id": intake_id, "status": "queued"}


@app.get("/api/customer-images/{intake_id}")
def get_customer_image_processing(intake_id: str):
    path = _customer_intake_folder(intake_id) / "processing.json"
    data = load_json(path, None)
    if not isinstance(data, dict):
        raise HTTPException(status_code=404, detail="来图处理记录不存在。")
    return data


@app.get("/api/templates")
def templates():
    scenes = ensure_scenes()
    return {
        "template": "UV Apple iPhone 17 Pro Max · 天眼阶梯",
        "width_px": PRINT_WIDTH,
        "height_px": PRINT_HEIGHT,
        "dpi": PRINT_DPI,
        "composition_canvas": {"width_px": 1132, "height_px": 2264, "aspect_ratio": "1:2"},
        "printable_area": {"source": "vendor-reference-estimate", "mask_available": True},
        "renderer_version": RENDERER_VERSION,
        "source_psd": ASSET_PSD.name,
        "scenes": [
            {
                "index": index,
                "name": SCENE_NAMES[index - 1],
                "available": len(scenes) == 8 and len(load_calibrations()) == 8,
                "url": f"/api/scenes/{index}.png?v={_scene_file_version(scenes[index - 1])}",
            }
            for index in range(1, 9)
        ],
        "styles": STYLE_OPTIONS,
        "placements": PLACEMENT_OPTIONS,
    }


@app.post("/api/prompt-preview")
def prompt_preview(body: dict[str, Any]):
    prompt = str(body.get("prompt", "")).strip()
    style = body.get("style")
    placement = body.get("placement")
    if not prompt:
        raise HTTPException(status_code=400, detail="请先填写图案描述。")
    if style not in STYLE_OPTIONS or placement not in PLACEMENT_OPTIONS:
        raise HTTPException(status_code=400, detail="绘画方式或构图区域不受支持。")
    model = str(body.get("model", "")).strip()[:200]
    return {"prompt": build_image_prompt(prompt[:8000], style, placement, model)}


@app.get("/api/scenes/{index}.png")
def scene_image(index: int):
    scenes = ensure_scenes()
    if index < 1 or index > len(scenes):
        raise HTTPException(status_code=404, detail="场景不存在。")
    return FileResponse(
        scenes[index - 1],
        media_type="image/png",
        headers={"Cache-Control": IMAGE_CACHE_CONTROL},
    )


@app.get("/api/template/overlay.png")
def template_overlay():
    output = io.BytesIO()
    _template_overlay().save(output, format="PNG")
    return Response(output.getvalue(), media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})


@app.get("/api/draft")
def get_draft():
    return load_json(USER_DIR / "current_draft.json", {})


@app.put("/api/draft")
def save_draft(body: dict[str, Any]):
    allowed_styles = set(STYLE_OPTIONS)
    allowed_placements = set(PLACEMENT_OPTIONS)
    value = {
        "prompt": str(body.get("prompt", ""))[:8000],
        "style": body.get("style") if body.get("style") in allowed_styles else STYLE_OPTIONS[0],
        "placement": body.get("placement") if body.get("placement") in allowed_placements else PLACEMENT_OPTIONS[0],
        "artwork_id": str(body.get("artwork_id", ""))[:100],
    }
    save_json(USER_DIR / "current_draft.json", value)
    return value


@app.get("/api/artworks")
def list_artworks():
    return [_public_artwork(artwork) for artwork in _all_artworks()]


@app.get("/api/artworks/{artwork_id}")
def get_artwork(artwork_id: str):
    artwork = _load_artwork(artwork_id)
    try:
        _ensure_artwork_previews_current(artwork)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _public_artwork(artwork)


@app.get("/api/artworks/{artwork_id}/image")
def artwork_image(artwork_id: str):
    artwork = _load_artwork(artwork_id)
    return FileResponse(
        artwork.image_path,
        media_type="image/png",
        headers={"Cache-Control": IMAGE_CACHE_CONTROL},
    )


@app.get("/api/artworks/{artwork_id}/print-preview.png")
def print_preview(artwork_id: str, overlay: bool = False):
    artwork = _load_artwork(artwork_id)
    version = _print_preview_version(artwork)
    preview_path = _ensure_print_preview(artwork, version, overlay)
    return FileResponse(
        preview_path,
        media_type="image/png",
        headers={"Cache-Control": IMAGE_CACHE_CONTROL},
    )


@app.put("/api/artworks/{artwork_id}")
def update_artwork(artwork_id: str, body: dict[str, Any]):
    artwork = _load_artwork(artwork_id)
    limits = {
        "scale": (10, 200),
        "rotation": (-180, 180),
        "opacity": (0, 100),
        "x_offset": (-PRINT_WIDTH, PRINT_WIDTH),
        "y_offset": (-PRINT_HEIGHT, PRINT_HEIGHT),
    }
    for field, (minimum, maximum) in limits.items():
        if field in body:
            try:
                value = int(body[field])
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=f"{field} 必须是整数。") from exc
            if value < minimum or value > maximum:
                raise HTTPException(status_code=400, detail=f"{field} 超出允许范围。")
            setattr(artwork, field, value)
    if "visible" in body:
        artwork.visible = bool(body["visible"])
    _save_artwork(artwork)
    return _public_artwork(artwork)


@app.post("/api/generations")
def create_generation(body: dict[str, Any]):
    prompt = str(body.get("prompt", "")).strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="请填写图案提示词。")
    profile_id = str(body.get("profile_id", ""))
    profile = _profile(profile_id)
    api_key = _get_api_key(profile.profile_id)
    if not api_key:
        raise HTTPException(status_code=400, detail="此模型配置尚未保存 API Key。")
    style = body.get("style")
    placement = body.get("placement")
    if style not in STYLE_OPTIONS or placement not in PLACEMENT_OPTIONS:
        raise HTTPException(status_code=400, detail="绘画方式或构图区域不受支持。")
    clean_body = {"prompt": prompt, "style": style, "placement": placement}
    with JOBS_LOCK:
        job_id = uuid.uuid4().hex
        JOBS[job_id] = {
            "job_id": job_id,
            "title": prompt[:36].replace("\n", " ") or "未命名作品",
            "status": "queued",
            "stage": "queued",
            "progress": 0,
            "message": "已进入本机生成任务。",
            "artwork_id": "",
            "preview_errors": [],
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
    GENERATION_EXECUTOR.submit(_run_generation, job_id, clean_body, profile, api_key)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/generations")
def list_generations():
    with JOBS_LOCK:
        active_jobs = [
            dict(job)
            for job in JOBS.values()
            if job.get("status") in {"queued", "running"}
        ]
    return sorted(active_jobs, key=lambda job: job.get("created_at", ""))


@app.get("/api/generations/{job_id}")
def get_generation(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="生成任务不存在或本机服务已重启。")
        return dict(job)


@app.post("/api/artworks/{artwork_id}/previews")
def render_all_previews(artwork_id: str):
    artwork = _load_artwork(artwork_id)
    try:
        _render_missing_previews(artwork)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _public_artwork(artwork)


@app.post("/api/artworks/{artwork_id}/previews/{index}")
def render_one_preview(artwork_id: str, index: int):
    artwork = _load_artwork(artwork_id)
    try:
        _ensure_artwork_previews_current(artwork)
        output_path = _render_artwork_scene(artwork, index)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    value = _public_artwork(artwork)
    value["rendered_scene"] = {"index": index, "file": output_path.name}
    return value


@app.get("/api/artworks/{artwork_id}/previews/{index}.png")
def preview_image(artwork_id: str, index: int):
    artwork = _load_artwork(artwork_id)
    if index < 1 or index > 8:
        raise HTTPException(status_code=404, detail="场景不存在。")
    try:
        _ensure_artwork_previews_current(artwork)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    image_path = _artwork_folder(artwork_id) / "previews" / f"scene_{index:02d}.png"
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="这张场景预览尚未生成。")
    return FileResponse(
        image_path,
        media_type="image/png",
        headers={"Cache-Control": IMAGE_CACHE_CONTROL},
    )


def _create_delivery(artwork: Artwork, product_id_value: str) -> Path:
    if artwork.source_type == "customer_upload" and artwork.validation_status != "passed":
        raise ValueError("客户来图未通过黄色安全区校验，禁止导出生产文件。")
    with Image.open(artwork.image_path) as source:
        production = fit_print_canvas(source, artwork)
    if artwork.source_type == "customer_upload":
        validation_canvas = fit_without_cropping(production, (COMPOSITION_WIDTH, COMPOSITION_HEIGHT))
        passed, details, _ = validate_customer_image(validation_canvas)
        if not passed:
            raise ValueError(f"当前图案变换后未通过黄色安全区复检，禁止导出。检查结果：{details}")
    product_id = safe_name(product_id_value)
    export_folder = EXPORT_DIR / product_id
    export_folder.mkdir(parents=True, exist_ok=True)
    _ensure_artwork_previews_current(artwork)
    preview_dir = _artwork_folder(artwork.artwork_id) / "previews"
    production_path = export_folder / f"{product_id}_print.tif"
    production.save(production_path, format="TIFF", dpi=(PRINT_DPI, PRINT_DPI), compression="tiff_lzw")
    production.save(export_folder / f"{product_id}_print_check.png", format="PNG")
    scene_entries = []
    calibrations = load_calibrations()
    for index in range(1, 9):
        image_path = preview_dir / f"scene_{index:02d}.png"
        with Image.open(image_path) as scene_image:
            scene_image.convert("RGB").save(export_folder / f"{product_id}_scene_{index:02d}.jpg", format="JPEG", quality=95)
        scene_entries.append({"index": index, "name": SCENE_NAMES[index - 1], "calibration": calibrations[index - 1]})
    settings = _settings()
    profile_data = next((item for item in settings.get("profiles", []) if item["profile_id"] == artwork.profile_id), {})
    repair_model_data = settings.get("repair_profile", {}) if artwork.source_type == "customer_upload" else {}
    manifest = {
        "product_id": product_id,
        "artwork_id": artwork.artwork_id,
        "prompt": artwork.prompt,
        "model": artwork.model,
        "profile_id": artwork.profile_id,
        "model_config": profile_data,
        "source_type": artwork.source_type,
        "validation_status": artwork.validation_status,
        "customer_intake_id": artwork.customer_intake_id,
        "repair_cost_rmb": artwork.repair_cost_rmb,
        "repair_model_config": repair_model_data,
        "template": artwork.template,
        "production_canvas": {"width_px": PRINT_WIDTH, "height_px": PRINT_HEIGHT, "dpi": PRINT_DPI},
        "scene_source": ASSET_PSD.name,
        "scenes": scene_entries,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    save_json(export_folder / "delivery_manifest.json", manifest)
    zip_path = EXPORT_DIR / f"{product_id}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(export_folder.iterdir()):
            if path.is_file():
                archive.write(path, arcname=f"{product_id}/{path.name}")
    return zip_path


@app.post("/api/artworks/{artwork_id}/export")
def export_artwork(artwork_id: str, body: dict[str, Any]):
    artwork = _load_artwork(artwork_id)
    product_id = str(body.get("product_id", "")).strip()
    if not product_id:
        raise HTTPException(status_code=400, detail="请填写商品 ID。")
    try:
        zip_path = _create_delivery(artwork, product_id)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"product_id": safe_name(product_id), "download_url": f"/api/exports/{zip_path.name}"}


@app.get("/api/exports/{filename}")
def download_export(filename: str):
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,180}\.zip", filename):
        raise HTTPException(status_code=400, detail="导出文件名无效。")
    path = (EXPORT_DIR / filename).resolve()
    if path.parent != EXPORT_DIR.resolve() or not path.is_file():
        raise HTTPException(status_code=404, detail="导出文件不存在。")
    return FileResponse(path, media_type="application/zip", filename=filename)


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


def _open_web_workbench() -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(("127.0.0.1", 8088))
    except OSError:
        listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    listener.setblocking(False)
    port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}/"
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)

    def serve() -> None:
        asyncio.run(server.serve(sockets=[listener]))

    thread = threading.Thread(target=serve, name="imprint-web-server", daemon=True)
    thread.start()
    import time

    deadline = time.monotonic() + 20
    while thread.is_alive() and time.monotonic() < deadline:
        try:
            if requests.get(f"http://127.0.0.1:{port}/api/health", timeout=0.5).ok:
                print(f"{APP_NAME} 网页工作台已启动：{url}")
                webbrowser.open(url)
                thread.join()
                return
        except requests.RequestException:
            time.sleep(0.2)
    server.should_exit = True
    thread.join(timeout=3)
    raise RuntimeError("本机网页服务启动失败。")


if __name__ == "__main__":
    try:
        _open_web_workbench()
    except KeyboardInterrupt:
        pass
