from __future__ import annotations

import json
import io
import logging
import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps
from psd_tools import PSDImage

from model_providers import PROVIDER_OPTIONS, SEEDREAM_PROMPT_MAX_CHARS, infer_provider_type


APP_ROOT = Path(__file__).resolve().parent
ASSET_PSD = APP_ROOT / "assets" / "source" / "第二版天眼阶梯样机-带标志(2).psd"
SCENE_DIR = APP_ROOT / "assets" / "scenes"
PROJECT_DIR = APP_ROOT / "projects"
USER_DIR = APP_ROOT / "user_data"
EXPORT_DIR = APP_ROOT / "exports"
SETTINGS_PATH = USER_DIR / "settings.json"
APP_NAME = "印物工作台"
KEYRING_SERVICE = "印物工作台模型配置"
PRINT_WIDTH = 1618
PRINT_HEIGHT = 3289
PRINT_DPI = 500
COMPOSITION_WIDTH = 1132
COMPOSITION_HEIGHT = 2264
ARTWORK_AUTOFIT_SCALE = 0.8
RENDERER_VERSION = "background-only-extend-2"
MOCKUP_WIDTH = 1575
MOCKUP_HEIGHT = 3150
DIRECT_ASPECT_TOLERANCE = 0.02
TEMPLATE_REFERENCE = APP_ROOT / "assets" / "templates" / "uv_17promax_reference.tif"
PRINTABLE_AREA_MASK = APP_ROOT / "assets" / "templates" / "printable_area_1132x2264.png"
SUBJECT_SAFE_AREA_MASK = APP_ROOT / "assets" / "templates" / "subject_safe_area_1132x2264.png"
# Reference-derived geometry; production remains blocked until vendor dimensions are confirmed.
CAMERA_EXCLUSION_MASK = APP_ROOT / "assets" / "templates" / "camera_exclusion_area_1132x2264.json"
CUSTOMER_IMAGE_BUDGET_RMB = 2.0
AUTO_PALETTE_GUIDANCE = (
    "遵循指定颜色；未指定时按主体、风格和氛围自动配色，区分背景、主体与点缀，保持适合手机壳印花的层次。"
)
CAMERA_SAFE_COMPOSITION_GUIDANCE = (
    "参考画布 1132 × 2264 px（1:2），整张可打印区域均可自由构图，顶部不设固定禁区。"
    "Logo、文字、人物、汽车和装饰均可出现在顶部；仅避开左上角整个黄色圆角矩形摄像头模组避让区。"
    "所有关键图案须位于实际打印区内，不得进入摄像头模组黄色外框及其内部区域。"
    "背景可自然铺满画布；不要把摄像头避让区画进最终图案，也不要自行改变其位置或尺寸。"
)
DIRECT_COMPOSITION_GUIDANCE = (
    f"按 {COMPOSITION_WIDTH} × {COMPOSITION_HEIGHT} px、比例 1:2 的纵向参考画布构图。"
    "整张画布均可用于设计，顶部允许出现汽车、人物、Logo、文字、图案和装饰，不设置固定高度的顶部禁区。"
    "主图及所有关联物体的完整轮廓必须位于实际可打印区域内；仅避开真实摄像头孔及厂家确认的安全余量。"
    "不要自行推测摄像头位置或绘制镜头孔。允许上方、中央、下方及不对称构图，不强制主体集中在下方。"
    "背景自然连续铺满四边，延续边缘纹理与细节。只生成平面图案，不画参考线、遮罩颜色、手机壳或镜头。"
)
SCENE_NAMES = [
    "正面酒红手持", "花瓶侧握", "黑壳斜握", "象牙白平铺",
    "酒红斜握", "咖色正面手持", "白壳多指手持", "黑壳近景手持",
]

for folder in (SCENE_DIR, PROJECT_DIR, USER_DIR, EXPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelProfile:
    profile_id: str
    name: str
    base_url: str
    model: str
    provider_type: str = "openai_images"
    estimated_cost_rmb: float | None = None
    max_cost_rmb: float | None = None


@dataclass
class RepairProfile:
    profile_id: str
    name: str
    base_url: str
    model: str
    estimated_cost_rmb: float
    max_cost_rmb: float | None = None


_SUBJECT_SEGMENTER = None
_SUBJECT_SEGMENTER_LOCK = threading.Lock()


def model_profile_from_data(value: dict[str, Any]) -> ModelProfile:
    data = dict(value)
    if not data.get("provider_type"):
        data["provider_type"] = infer_provider_type(data.get("model", ""), data.get("base_url", ""))
    return ModelProfile(**data)


@dataclass
class Artwork:
    artwork_id: str
    title: str
    prompt: str
    profile_id: str
    model: str
    template: str
    style: str
    palette: list[str]
    placement: str
    created_at: str
    image_path: str
    opacity: int = 100
    visible: bool = True
    scale: int = 100
    rotation: int = 0
    x_offset: int = 0
    y_offset: int = 0
    provider_type: str = "openai_images"
    source_type: str = "generated"
    validation_status: str = "not_required"
    customer_intake_id: str = ""
    repair_cost_rmb: float = 0.0
    render_mode: str = "legacy"
    composition_check: dict[str, Any] = field(default_factory=dict)


def load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("._-") or "case"


def build_image_prompt(prompt: str, style: str, placement: str, model: str = "", *, direct: bool = False) -> str:
    if direct:
        instructions = (
            "产品模板：UV Apple iPhone 17 Pro Max 天眼阶梯",
            f"绘画方式：{style}。构图：{placement}。{AUTO_PALETTE_GUIDANCE}",
            DIRECT_COMPOSITION_GUIDANCE,
            "上述主体与边界规则适用于所有构图，优先于特写或上方构图要求。",
        )
        enriched = "\n".join((prompt.strip(), *instructions))
        if model.strip().lower() == PROVIDER_OPTIONS["tokenhub_seedream"]["model"] and len(enriched) > SEEDREAM_PROMPT_MAX_CHARS:
            available = SEEDREAM_PROMPT_MAX_CHARS - len("\n".join(("", *instructions)))
            raise ValueError(f"含构图规则的 Seedream v5 Pro 提示词最多 {SEEDREAM_PROMPT_MAX_CHARS} 字符，请将自定义描述缩短至 {available} 字符以内。")
        return enriched

    parts = [
        prompt.strip(),
        "产品模板：UV Apple iPhone 17 Pro Max 天眼阶梯",
        f"构图参考画布：{COMPOSITION_WIDTH} × {COMPOSITION_HEIGHT} px，比例 1:2",
        f"目标印刷画布：{PRINT_WIDTH} × {PRINT_HEIGHT} px，{PRINT_DPI} DPI，纵向比例约 0.492",
        f"绘画方式：{style}",
        f"配色策略：{AUTO_PALETTE_GUIDANCE}",
        f"构图：{placement}",
        f"构图与摄像头裁切保护：{CAMERA_SAFE_COMPOSITION_GUIDANCE}",
        "请生成用于手机壳印花的完整独立图案，不要生成手机壳模型、镜头孔、文字水印或展示 mockup。最终图片会按厂家画布比例适配。",
    ]
    if model:
        parts.append(f"当前模型：{model}")
    return "\n".join(parts)


def fit_without_cropping(source: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Fit all source content, extending its edge background to fill the target."""
    source = ImageOps.exif_transpose(source).convert("RGBA")
    fitted = ImageOps.contain(source, size, method=Image.Resampling.LANCZOS)
    pad_left = (size[0] - fitted.width) // 2
    pad_right = size[0] - fitted.width - pad_left
    pad_top = (size[1] - fitted.height) // 2
    pad_bottom = size[1] - fitted.height - pad_top
    if not any((pad_left, pad_right, pad_top, pad_bottom)):
        return fitted
    pixels = np.asarray(fitted)
    border_mode = cv2.BORDER_REFLECT_101 if min(fitted.size) > 1 else cv2.BORDER_REPLICATE
    extended = cv2.copyMakeBorder(
        pixels,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        border_mode,
    )
    return Image.fromarray(extended, "RGBA")


def mirror_extend_to_canvas(
    source: Image.Image,
    size: tuple[int, int],
    x_offset: int = 0,
    y_offset: int = 0,
) -> Image.Image:
    source = source.convert("RGBA")
    left = (size[0] - source.width) // 2 + x_offset
    top = (size[1] - source.height) // 2 + y_offset
    crop_left = max(0, -left)
    crop_top = max(0, -top)
    crop_right = min(source.width, size[0] - left)
    crop_bottom = min(source.height, size[1] - top)
    if crop_right <= crop_left or crop_bottom <= crop_top:
        return Image.new("RGBA", size, (0, 0, 0, 0))

    visible = source.crop((crop_left, crop_top, crop_right, crop_bottom))
    target_left = max(0, left)
    target_top = max(0, top)
    target_right = size[0] - target_left - visible.width
    target_bottom = size[1] - target_top - visible.height
    pixels = np.asarray(visible)
    border_mode = cv2.BORDER_REFLECT_101 if min(visible.size) > 1 else cv2.BORDER_REPLICATE
    extended = cv2.copyMakeBorder(
        pixels,
        target_top,
        target_bottom,
        target_left,
        target_right,
        border_mode,
    )
    return Image.fromarray(extended, "RGBA")


def _fallback_background_plate(source: Image.Image, size: tuple[int, int] | None = None) -> Image.Image:
    """Create a low-detail colour background when local segmentation is unavailable."""
    size = size or source.size
    if source.getchannel("A").getextrema()[1] < 250:
        return Image.new("RGBA", size, (0, 0, 0, 0))
    pixels = np.asarray(source.convert("RGB"), dtype=np.float32)
    height, width = pixels.shape[:2]
    strip_x = max(2, round(width * 0.08))
    strip_y = max(2, round(height * 0.05))
    top_left = np.median(pixels[:strip_y, :strip_x], axis=(0, 1))
    top_right = np.median(pixels[:strip_y, -strip_x:], axis=(0, 1))
    bottom_left = np.median(pixels[-strip_y:, :strip_x], axis=(0, 1))
    bottom_right = np.median(pixels[-strip_y:, -strip_x:], axis=(0, 1))
    vertical = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
    left = top_left[None, :] * (1.0 - vertical[:, 0]) + bottom_left[None, :] * vertical[:, 0]
    right = top_right[None, :] * (1.0 - vertical[:, 0]) + bottom_right[None, :] * vertical[:, 0]
    across = np.linspace(0, 1, width, dtype=np.float32)[None, :, None]
    gradient = left[:, None, :] * (1.0 - across) + right[:, None, :] * across
    sigma = max(2.0, min(size) * 0.02)
    gradient = cv2.GaussianBlur(gradient, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return Image.fromarray(np.clip(gradient, 0, 255).astype(np.uint8), "RGB").resize(
        size, Image.Resampling.BICUBIC
    ).convert("RGBA")


def _edge_feather(size: tuple[int, int], width: int = 64) -> Image.Image:
    feather = min(width, max(1, min(size) // 3))
    x = np.minimum(np.arange(size[0]) + 1, np.arange(size[0], 0, -1))
    y = np.minimum(np.arange(size[1]) + 1, np.arange(size[1], 0, -1))
    ramp_x = np.clip(x / feather, 0, 1)
    ramp_y = np.clip(y / feather, 0, 1)
    alpha = np.minimum(ramp_y[:, None], ramp_x[None, :])
    return Image.fromarray(np.round(alpha * 255).astype(np.uint8), "L")


def segment_customer_subject(image: Image.Image) -> tuple[Image.Image, tuple[int, int, int, int], float]:
    global _SUBJECT_SEGMENTER
    source = ImageOps.exif_transpose(image).convert("RGBA")
    source_alpha = source.getchannel("A")
    alpha_min, alpha_max = source_alpha.getextrema()
    if alpha_min < 250 and alpha_max > 0:
        subject_mask = source_alpha
    else:
        try:
            from rembg import new_session, remove
        except ImportError as exc:
            raise RuntimeError("客户来图主体分割组件未安装，请安装 requirements-web.txt 中的 rembg 依赖。") from exc
        with _SUBJECT_SEGMENTER_LOCK:
            if _SUBJECT_SEGMENTER is None:
                _SUBJECT_SEGMENTER = new_session("u2net")
            session = _SUBJECT_SEGMENTER
            mask_result = remove(source, session=session, only_mask=True)
        if isinstance(mask_result, Image.Image):
            subject_mask = mask_result.convert("L")
        else:
            subject_mask = Image.open(io.BytesIO(mask_result)).convert("L")
        if subject_mask.size != source.size:
            subject_mask = subject_mask.resize(source.size, Image.Resampling.BILINEAR)

    mask_pixels = np.asarray(subject_mask.convert("L"))
    binary = (mask_pixels >= 64).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    minimum_component = max(16, round(source.width * source.height * 0.00015))
    kept = np.zeros_like(binary)
    for component in range(1, count):
        if stats[component, cv2.CC_STAT_AREA] >= minimum_component:
            kept[labels == component] = 1
    ys, xs = np.where(kept > 0)
    if not len(xs):
        raise ValueError("无法从客户图片中识别主体，请更换主体清晰、背景对比明显的图片。")
    coverage = float(np.count_nonzero(kept)) / float(source.width * source.height)
    if coverage < 0.001 or coverage > 0.92:
        raise ValueError("主体分割置信范围异常，未生成可交付作品。请更换主体与背景区分更清楚的图片。")
    bounds = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    mask = Image.fromarray((kept * 255).astype(np.uint8), "L")
    return mask, bounds, coverage


@lru_cache(maxsize=4)
def _cached_artwork_subject_mask(path: str, modified_ns: int, file_size: int) -> bytes:
    """Avoid re-running the local segmenter for each of the eight scene renders."""
    del modified_ns, file_size
    with Image.open(path) as source:
        mask, _, _ = segment_customer_subject(source)
    return mask.tobytes()


def _artwork_subject_mask(source: Image.Image, artwork: Artwork) -> Image.Image | None:
    path = Path(artwork.image_path)
    try:
        if not path.is_file():
            return segment_customer_subject(source)[0]
        stat = path.stat()
        return Image.frombytes(
            "L",
            source.size,
            _cached_artwork_subject_mask(str(path.resolve()), stat.st_mtime_ns, stat.st_size),
        )
    except Exception:
        logging.getLogger(__name__).debug("Artwork segmentation failed; using low-detail background fill.", exc_info=True)
        return None


@lru_cache(maxsize=4)
def _cached_artwork_background(path: str, modified_ns: int, file_size: int) -> bytes:
    stat = Path(path).stat()
    if stat.st_mtime_ns != modified_ns or stat.st_size != file_size:
        raise OSError("Artwork changed while building a cached background.")
    with Image.open(path) as opened:
        source = ImageOps.exif_transpose(opened).convert("RGBA")
    mask_data = _cached_artwork_subject_mask(path, modified_ns, file_size)
    mask = Image.frombytes("L", source.size, mask_data) if mask_data else None
    background = _make_background_plate(source, mask)
    buffer = io.BytesIO()
    background.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _artwork_background(source: Image.Image, artwork: Artwork, subject_mask: Image.Image | None) -> Image.Image:
    if subject_mask is None:
        return _make_background_plate(source, None)
    path = Path(artwork.image_path)
    try:
        if not path.is_file():
            raise OSError("Artwork image is not saved to a regular file.")
        stat = path.stat()
        result = _cached_artwork_background(
            str(path.resolve()), stat.st_mtime_ns, stat.st_size
        )
        with Image.open(io.BytesIO(result)) as cached:
            return cached.convert("RGBA")
    except (OSError, ValueError, RuntimeError):
        return _make_background_plate(source, subject_mask)


def _make_background_plate(
    source: Image.Image,
    subject_mask: Image.Image | None,
) -> Image.Image:
    """Return a source-sized background plate with recognized subjects removed."""
    source = ImageOps.exif_transpose(source).convert("RGBA")
    alpha_min, alpha_max = source.getchannel("A").getextrema()
    if alpha_min < 250:
        # Transparent artwork has no scenery to extend. Keep its empty areas transparent.
        return Image.new("RGBA", source.size, (0, 0, 0, 0))
    if subject_mask is None:
        # Segmentation unavailable. Use a low-frequency gradient instead of reflecting
        # the original image, which could duplicate a person, vehicle, or animal.
        return _fallback_background_plate(source)
    else:
        if subject_mask.size != source.size:
            subject_mask = subject_mask.resize(source.size, Image.Resampling.BILINEAR)
        subject = np.asarray(subject_mask.convert("L")) >= 64
        if not np.any(subject):
            return _fallback_background_plate(source)
        dilation = max(11, round(min(source.size) * 0.004))
        if dilation % 2 == 0:
            dilation += 1
        cleanup = cv2.dilate(subject.astype(np.uint8), np.ones((dilation, dilation), dtype=np.uint8))
        try:
            pixels = np.asarray(source.convert("RGB"))
            clean = cv2.inpaint(pixels, cleanup, 15, cv2.INPAINT_TELEA)
            return Image.fromarray(clean, "RGB").convert("RGBA")
        except cv2.error:
            return _fallback_background_plate(source)


def _extend_background_only(background: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Extend only the cleaned background, then soften its outer seams."""
    extended = mirror_extend_to_canvas(background, size)
    left = (size[0] - background.width) // 2
    top = (size[1] - background.height) // 2
    xs = np.arange(size[0], dtype=np.float32)
    ys = np.arange(size[1], dtype=np.float32)
    right = left + background.width - 1
    bottom = top + background.height - 1
    distance_x = np.maximum(np.maximum(left - xs, xs - right), 0)
    distance_y = np.maximum(np.maximum(top - ys, ys - bottom), 0)
    pixels = np.asarray(extended).copy()
    if pixels[:, :, 3].max() == 0:
        return extended
    softened = cv2.GaussianBlur(pixels[:, :, :3], (0, 0), 12)
    for y_start in range(0, size[1], 128):
        y_end = min(y_start + 128, size[1])
        distance = np.maximum(distance_y[y_start:y_end, None], distance_x[None, :])
        blend = (0.8 * np.clip(distance / 72.0, 0, 1))[:, :, None]
        original_block = pixels[y_start:y_end, :, :3].astype(np.float32)
        smooth_block = softened[y_start:y_end].astype(np.float32)
        pixels[y_start:y_end, :, :3] = np.round(
            original_block * (1.0 - blend) + smooth_block * blend
        ).astype(np.uint8)
    return Image.fromarray(pixels, "RGBA")


def compose_customer_subject(
    source: Image.Image,
    subject_mask: Image.Image,
    subject_bounds: tuple[int, int, int, int],
) -> tuple[Image.Image, Image.Image]:
    source = ImageOps.exif_transpose(source).convert("RGBA")
    if source.getchannel("A").getextrema()[0] < 250:
        opaque_backplate = Image.new("RGBA", source.size, (245, 245, 245, 255))
        opaque_backplate.alpha_composite(source)
        source = opaque_backplate
    work_size = (COMPOSITION_WIDTH, COMPOSITION_HEIGHT)
    background = fit_without_cropping(source, work_size)

    background_pixels = np.asarray(background.convert("RGB"))
    source_mask = subject_mask.convert("L")
    fitted_mask = ImageOps.contain(source_mask, work_size, method=Image.Resampling.NEAREST)
    left = (COMPOSITION_WIDTH - fitted_mask.width) // 2
    top = (COMPOSITION_HEIGHT - fitted_mask.height) // 2
    old_mask = np.zeros((COMPOSITION_HEIGHT, COMPOSITION_WIDTH), dtype=np.uint8)
    old_mask[top:top + fitted_mask.height, left:left + fitted_mask.width] = np.asarray(fitted_mask)
    inpaint_mask = cv2.dilate(old_mask, np.ones((19, 19), dtype=np.uint8))
    clean_background = cv2.inpaint(background_pixels, inpaint_mask, 12, cv2.INPAINT_TELEA)
    background = Image.fromarray(clean_background, "RGB").convert("RGBA")

    left_bound, top_bound, right_bound, bottom_bound = subject_bounds
    subject = source.crop((left_bound, top_bound, right_bound, bottom_bound))
    mask_crop = subject_mask.crop(subject_bounds).convert("L")
    subject.putalpha(mask_crop)

    with Image.open(SUBJECT_SAFE_AREA_MASK) as safe_image:
        safe_mask = np.asarray(
            safe_image.convert("L").resize(work_size, Image.Resampling.NEAREST)
        ) > 0
    safe_y, safe_x = np.where(safe_mask)
    safe_left, safe_right = int(safe_x.min()), int(safe_x.max()) + 1
    safe_top, safe_bottom = int(safe_y.min()), int(safe_y.max()) + 1
    max_width = min(
        safe_right - safe_left,
        round(COMPOSITION_WIDTH * 0.66),
    )
    max_height = min(
        safe_bottom - safe_top,
        round(COMPOSITION_HEIGHT * 0.33),
    )
    fit_scale = min(
        max_width / subject.width,
        max_height / subject.height,
    )
    scaled_size = (max(1, round(subject.width * fit_scale)), max(1, round(subject.height * fit_scale)))
    subject = subject.resize(scaled_size, Image.Resampling.LANCZOS)

    subject_alpha = np.asarray(subject.getchannel("A"))
    subject_binary = (subject_alpha >= 64).astype(np.uint8)
    target_center_x = COMPOSITION_WIDTH // 2
    target_center_y = round(COMPOSITION_HEIGHT * 0.675)
    subject_left = target_center_x - subject.width // 2
    subject_top = target_center_y - subject.height // 2
    for _ in range(40):
        if subject_left < 0 or subject_top < 0 or subject_left + subject.width > COMPOSITION_WIDTH or subject_top + subject.height > COMPOSITION_HEIGHT:
            fit_scale *= 0.96
        else:
            placed = np.zeros_like(safe_mask)
            placed[
                subject_top:subject_top + subject.height,
                subject_left:subject_left + subject.width,
            ] = subject_binary
            if not np.any((placed > 0) & ~safe_mask):
                break
            fit_scale *= 0.96
        scaled_size = (max(1, round(subject.width * 0.96)), max(1, round(subject.height * 0.96)))
        subject = subject.resize(scaled_size, Image.Resampling.LANCZOS)
        subject_binary = (np.asarray(subject.getchannel("A")) >= 64).astype(np.uint8)
        subject_left = target_center_x - subject.width // 2
        subject_top = target_center_y - subject.height // 2
    else:
        raise ValueError("主体无法完整放入黄色安全区域，未继续修整。")

    background.alpha_composite(subject, (subject_left, subject_top))
    keep_mask = Image.new("L", work_size, 0)
    keep_mask.paste(subject.getchannel("A"), (subject_left, subject_top))
    keep_mask = keep_mask.filter(ImageFilter.MaxFilter(15))
    return background, keep_mask


def validate_customer_image(
    image: Image.Image,
    safe_mask_path: Path = SUBJECT_SAFE_AREA_MASK,
    outside_tolerance: float = 0.003,
) -> tuple[bool, dict[str, Any], Image.Image]:
    """Validate uploads against printable area and the camera-module keep-out.

    safe_mask_path remains in the signature for compatibility; the former
    central subject-only safe box no longer imposes a top or size restriction.
    """
    image = fit_without_cropping(
        ImageOps.exif_transpose(image).convert("RGBA"),
        (COMPOSITION_WIDTH, COMPOSITION_HEIGHT),
    )
    subject_mask, bounds, confidence = segment_customer_subject(image)
    subject = np.asarray(subject_mask.convert("L")) >= 128
    total = int(np.count_nonzero(subject))
    if not total:
        return False, {
            "subject_bounds": list(bounds),
            "subject_coverage": confidence,
            "verification_status": "unverified",
            "reason": "未识别到有效主体",
        }, subject_mask
    try:
        with Image.open(PRINTABLE_AREA_MASK) as printable_image:
            printable = np.asarray(
                printable_image.convert("L").resize(
                    (COMPOSITION_WIDTH, COMPOSITION_HEIGHT),
                    Image.Resampling.NEAREST,
                )
            ) >= 128
        camera_image, camera_geometry = load_camera_exclusion_mask(
            (COMPOSITION_WIDTH, COMPOSITION_HEIGHT),
            CAMERA_EXCLUSION_MASK,
            require_vendor_confirmation=True,
        )
        camera = np.asarray(camera_image.convert("L")) >= 128
    except (OSError, ValueError, KeyError, TypeError):
        return False, {
            "subject_bounds": list(bounds),
            "subject_coverage": confidence,
            "verification_status": "unverified",
            "reason": "厂家打印区或摄像头避让模板缺失/未确认，暂停合成与导出",
        }, subject_mask
    outside = int(np.count_nonzero(subject & ~printable))
    camera_overlap = int(np.count_nonzero(subject & camera))
    outside_ratio = outside / total
    camera_ratio = camera_overlap / total
    passed = outside_ratio <= outside_tolerance and camera_overlap == 0
    details = {
        "subject_bounds": list(bounds),
        "subject_coverage": confidence,
        "outside_safe_ratio": outside_ratio,
        "outside_print_pixels": outside,
        "camera_overlap_ratio": camera_ratio,
        "camera_overlap_pixels": camera_overlap,
        "camera_geometry_status": camera_geometry.get("measurement_status"),
        "within_size_cap": True,
        "verification_status": "verified" if passed else "failed",
    }
    return passed, details, subject_mask

def customer_subject_is_safe(
    image: Image.Image,
    safe_mask_path: Path = SUBJECT_SAFE_AREA_MASK,
    outside_tolerance: float = 0.003,
) -> tuple[bool, dict[str, Any]]:
    passed, details, _ = validate_customer_image(image, safe_mask_path, outside_tolerance)
    return passed, details


def _can_fit_directly(size: tuple[int, int]) -> bool:
    if min(size) <= 0:
        return False
    aspect = size[0] / size[1]
    return all(
        abs(aspect / target_aspect - 1) <= DIRECT_ASPECT_TOLERANCE
        for target_aspect in (PRINT_WIDTH / PRINT_HEIGHT, MOCKUP_WIDTH / MOCKUP_HEIGHT)
    )


def load_camera_exclusion_mask(
    size: tuple[int, int] = (COMPOSITION_WIDTH, COMPOSITION_HEIGHT),
    mask_path: Path = CAMERA_EXCLUSION_MASK,
    require_vendor_confirmation: bool = True,
) -> tuple[Image.Image, dict[str, Any]]:
    """Rasterize the rounded-rectangle camera keep-out from its JSON template."""
    with mask_path.open("r", encoding="utf-8") as handle:
        geometry = json.load(handle)
    if geometry.get("shape") != "rounded_rectangle":
        raise ValueError("Unsupported camera exclusion geometry")
    if require_vendor_confirmation and not geometry.get("production_ready", False):
        raise ValueError("Camera exclusion geometry has not been vendor-confirmed")
    canvas_width, canvas_height = geometry.get("canvas_size_px", [])
    left, top, right, bottom = geometry.get("bounds_px", [])
    radius = geometry.get("radius_px")
    if (canvas_width, canvas_height) != (COMPOSITION_WIDTH, COMPOSITION_HEIGHT):
        raise ValueError("Camera exclusion geometry canvas size is invalid")
    if not all(isinstance(value, (int, float)) for value in (left, top, right, bottom, radius)):
        raise ValueError("Camera exclusion geometry coordinates are invalid")
    if not (0 <= left < right <= canvas_width and 0 <= top < bottom <= canvas_height):
        raise ValueError("Camera exclusion geometry is outside the canvas")
    if not (0 <= radius <= min(right - left, bottom - top) / 2):
        raise ValueError("Camera exclusion corner radius is invalid")
    base = Image.new("L", (canvas_width, canvas_height), 0)
    ImageDraw.Draw(base).rounded_rectangle(
        (int(left), int(top), int(right), int(bottom)),
        radius=int(radius),
        fill=255,
    )
    if base.size != size:
        base = base.resize(size, Image.Resampling.NEAREST)
    return base, geometry


def validate_direct_artwork(image: Image.Image) -> dict[str, Any]:
    """Verify printable bounds and manufacturer-defined camera exclusion geometry."""
    source = ImageOps.exif_transpose(image).convert("RGBA")
    result = {"source_size": list(source.size)}
    if not _can_fit_directly(source.size):
        return {
            **result,
            "status": "incompatible",
            "message": f"原图为 {source.width} × {source.height} px，比例不适合整幅直出。请选择支持接近 1:2 的模型。",
        }
    if source.getchannel("A").getextrema()[0] < 255:
        return {**result, "status": "incompatible", "message": "原图有透明区域。请生成背景铺满四边的作品。"}

    try:
        mask, bounds, coverage = segment_customer_subject(source)
        subject = np.asarray(mask.convert("L")) >= 128
        subject_pixels = int(np.count_nonzero(subject))
        if subject.shape != (source.height, source.width) or not subject_pixels:
            raise ValueError("Missing or mismatched subject mask")

        with Image.open(PRINTABLE_AREA_MASK) as template_mask:
            printable = np.asarray(
                template_mask.convert("L").resize(source.size, Image.Resampling.NEAREST)
            ) >= 128

        # Entire yellow rounded rectangle (outer frame + inner camera module) is excluded.
        # Estimated reference geometry is preview-only; production validation fails closed
        # until the vendor confirms the die-line dimensions.
        camera_image, camera_geometry = load_camera_exclusion_mask(
            source.size, CAMERA_EXCLUSION_MASK, require_vendor_confirmation=True
        )
        camera_exclusion = np.asarray(camera_image.convert("L")) >= 128
        if camera_exclusion.shape != subject.shape:
            raise ValueError("Camera exclusion geometry dimensions do not match artwork")
    except Exception:
        logging.getLogger(__name__).exception("Could not verify direct-print composition.")
        return {
            **result,
            "status": "unverified",
            "message": "无法读取经过厂家确认的摄像头避让模板或打印区域，已保留原图并暂停合成与导出。",
        }

    outside_printable = subject & ~printable
    camera_overlap = subject & camera_exclusion
    outside_count = int(np.count_nonzero(outside_printable))
    camera_count = int(np.count_nonzero(camera_overlap))
    violations = []
    if outside_count:
        violations.append("主体超出紫色打印区")
    if camera_count:
        violations.append("主体进入真实摄像头孔或安全余量")

    return {
        **result,
        "status": "out_of_bounds" if violations else "passed",
        "message": "；".join(violations) + "。" if violations else "主体通过打印区域和摄像头避让检查。",
        "subject_bounds": list(bounds),
        "subject_coverage": coverage,
        "outside_print_ratio": outside_count / subject_pixels,
        "camera_overlap_ratio": camera_count / subject_pixels,
        "outside_print_pixels": outside_count,
        "camera_overlap_pixels": camera_count,
        "camera_geometry_status": camera_geometry.get("measurement_status"),
    }

def build_template_overlay() -> Image.Image:
    if not TEMPLATE_REFERENCE.is_file():
        raise FileNotFoundError(f"厂家参考线文件不存在：{TEMPLATE_REFERENCE.name}")
    if not PRINTABLE_AREA_MASK.is_file() or not SUBJECT_SAFE_AREA_MASK.is_file():
        raise FileNotFoundError("厂家打印区参考遮罩文件缺失。")

    with Image.open(TEMPLATE_REFERENCE) as source:
        pixels = np.asarray(source.convert("RGBA")).copy()
    darkness = 255 - pixels[:, :, :3].min(axis=2)
    line_alpha = np.where(darkness > 18, np.minimum(230, darkness.astype(np.uint16) * 2), 0).astype(np.uint8)
    line_art = Image.fromarray(pixels, "RGBA")
    line_art.putalpha(Image.fromarray(line_alpha, "L"))
    overlay = Image.new("RGBA", (PRINT_WIDTH, PRINT_HEIGHT), (0, 0, 0, 0))

    with Image.open(PRINTABLE_AREA_MASK) as source_mask:
        print_mask = source_mask.convert("L").resize((PRINT_WIDTH, PRINT_HEIGHT), Image.Resampling.NEAREST)
    tint = Image.new("RGBA", (PRINT_WIDTH, PRINT_HEIGHT), (246, 0, 255, 34))
    tint.putalpha(print_mask.point(lambda value: round(value * 34 / 255)))
    overlay.alpha_composite(tint)
    overlay.alpha_composite(line_art)

    with Image.open(SUBJECT_SAFE_AREA_MASK) as source_mask:
        safe_mask = source_mask.convert("L").resize((PRINT_WIDTH, PRINT_HEIGHT), Image.Resampling.NEAREST)
    safe_pixels = np.asarray(safe_mask)
    contours, _ = cv2.findContours((safe_pixels > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    draw = ImageDraw.Draw(overlay)
    for contour in contours:
        points = [tuple(map(int, point)) for point in contour.reshape(-1, 2)]
        if len(points) > 2:
            draw.line(points + [points[0]], fill=(255, 190, 0, 230), width=3)

    # Draw the measured camera exclusion shape when the manufacturer mask is available.
    # Do not draw a misleading full-width 35% camera boundary.
    if CAMERA_EXCLUSION_MASK.is_file():
        try:
            camera_image, _ = load_camera_exclusion_mask(
                (PRINT_WIDTH, PRINT_HEIGHT),
                CAMERA_EXCLUSION_MASK,
                require_vendor_confirmation=False,
            )
            camera_pixels = np.asarray(camera_image.convert("L"))
        except (OSError, ValueError, KeyError, TypeError):
            camera_pixels = np.zeros((PRINT_HEIGHT, PRINT_WIDTH), dtype=np.uint8)
        camera_contours, _ = cv2.findContours(
            (camera_pixels >= 128).astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        for contour in camera_contours:
            points = [tuple(map(int, point)) for point in contour.reshape(-1, 2)]
            if len(points) > 2:
                draw.line(
                    points + [points[0]],
                    fill=(255, 50, 50, 240),
                    width=4,
                )
    return overlay


def ensure_scenes() -> list[Path]:
    paths = [SCENE_DIR / f"scene_{index:02d}.png" for index in range(1, 9)]
    if all(path.exists() for path in paths):
        return paths
    if not ASSET_PSD.exists():
        return []
    document = PSDImage.open(ASSET_PSD)
    merged = document.composite()
    if merged is None or merged.width < 1 or merged.height < 8:
        raise ValueError("PSD 没有可读取的合并画面")
    if merged.height % 8 != 0:
        raise ValueError(f"PSD 高度 {merged.height}px 不能均分为 8 个场景")
    scene_height = merged.height // 8
    for index, path in enumerate(paths):
        if path.exists():
            continue
        scene = merged.crop((0, index * scene_height, merged.width, (index + 1) * scene_height))
        scene.save(path, format="PNG")
    return paths


def fit_print_canvas(source: Image.Image, artwork: Artwork) -> Image.Image:
    canvas_size = (PRINT_WIDTH, PRINT_HEIGHT)
    if artwork.render_mode == "direct":
        return _fit_direct_canvas(source, canvas_size)
    if not artwork.visible:
        return Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    source = ImageOps.exif_transpose(source).convert("RGBA")
    subject_mask = _artwork_subject_mask(source, artwork)
    effective_scale = artwork.scale / 100 * ARTWORK_AUTOFIT_SCALE
    width = max(1, round(PRINT_WIDTH * effective_scale))
    height = max(1, round(PRINT_HEIGHT * effective_scale))
    background_art = _artwork_background(source, artwork, subject_mask)
    background_layer = fit_without_cropping(background_art, (width, height))
    # Scale the cleaned background with the source artwork, then extend only that
    # background beyond the protected 80% image region.
    canvas = _extend_background_only(background_layer, canvas_size)
    if artwork.placement == "满版":
        fitted = ImageOps.contain(source, (width, height), method=Image.Resampling.LANCZOS)
    else:
        fitted = source.copy()
        fitted.thumbnail((width, height), Image.Resampling.LANCZOS)
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    layer_x = (width - fitted.width) // 2
    layer_y = (height - fitted.height) // 2
    layer.alpha_composite(fitted, (layer_x, layer_y))

    alpha = _edge_feather((width, height))
    if subject_mask is not None:
        if artwork.placement == "满版":
            fitted_subject = ImageOps.contain(subject_mask, (width, height), method=Image.Resampling.NEAREST)
        else:
            fitted_subject = subject_mask.copy()
            fitted_subject.thumbnail((width, height), Image.Resampling.NEAREST)
        subject_canvas = Image.new("L", (width, height), 0)
        subject_canvas.paste(fitted_subject, (layer_x, layer_y))
        alpha = Image.fromarray(
            np.maximum(np.asarray(alpha), np.asarray(subject_canvas)),
            "L",
        )
    layer.putalpha(ImageChops.multiply(layer.getchannel("A"), alpha))

    if artwork.rotation:
        layer = layer.rotate(-artwork.rotation, resample=Image.Resampling.BICUBIC, expand=True)
    left = (PRINT_WIDTH - layer.width) // 2 + artwork.x_offset
    top = (PRINT_HEIGHT - layer.height) // 2 + artwork.y_offset
    crop_left = max(0, -left)
    crop_top = max(0, -top)
    crop_right = min(layer.width, PRINT_WIDTH - left)
    crop_bottom = min(layer.height, PRINT_HEIGHT - top)
    if crop_right > crop_left and crop_bottom > crop_top:
        visible_layer = layer.crop((crop_left, crop_top, crop_right, crop_bottom))
        canvas.alpha_composite(visible_layer, (max(0, left), max(0, top)))
    if artwork.opacity < 100:
        canvas.putalpha(canvas.getchannel("A").point(lambda value: round(value * artwork.opacity / 100)))
    return canvas


def load_calibrations() -> list[dict[str, Any]]:
    if not ASSET_PSD.exists():
        raise ValueError(f"缺少原始 PSD 模板：{ASSET_PSD.name}")
    return _load_calibrations_cached(ASSET_PSD.stat().st_mtime_ns)


def _save_layer_rgba(layer, group, output_path: Path, source_mtime_ns: int) -> None:
    if output_path.exists() and output_path.stat().st_mtime_ns >= source_mtime_ns:
        return
    layer_image = layer.topil()
    if layer_image is None:
        raise ValueError(f"无法读取 PSD 图层 {layer.name}")
    left, top, _, _ = layer.bbox
    group_left, group_top, _, _ = group.bbox
    local_left = left - group_left
    local_top = top - group_top
    canvas_width = group.bbox[2] - group_left
    canvas_height = group.bbox[3] - group_top
    if local_left < 0 or local_top < 0 or local_left + layer_image.width > canvas_width or local_top + layer_image.height > canvas_height:
        raise ValueError(f"PSD 图层 {layer.name} 超出场景画布")
    image = Image.new("RGBA", (canvas_width, canvas_height), (0, 0, 0, 0))
    image.alpha_composite(layer_image.convert("RGBA"), (local_left, local_top))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    image.save(temporary, format="PNG")
    temporary.replace(output_path)


@lru_cache(maxsize=2)
def _load_calibrations_cached(source_mtime_ns: int) -> list[dict[str, Any]]:
    config = load_json(APP_ROOT / "assets" / "scene_calibration.json", {})
    scene_config = {int(item["index"]): item for item in config.get("scenes", []) if "index" in item}
    if len(scene_config) != 8:
        raise ValueError("场景标定配置必须包含 8 个场景")

    document = PSDImage.open(ASSET_PSD)
    groups = {int(layer.name): layer for layer in document if layer.is_group() and layer.name.isdigit()}
    if set(groups) != set(range(1, 9)):
        raise ValueError("原始 PSD 必须包含编号 1 至 8 的场景组")

    results = []
    for index in range(1, 9):
        group = groups[index]
        options = scene_config[index]
        smart_objects = [layer for layer in group if getattr(layer, "kind", None) == "smartobject"]
        if len(smart_objects) != 1:
            raise ValueError(f"场景 {index:02d} 应包含一个智能对象，实际找到 {len(smart_objects)} 个")
        smart_object = smart_objects[0]
        transform_box = smart_object.smart_object.transform_box
        if len(transform_box) != 8:
            raise ValueError(f"场景 {index:02d} 的智能对象没有有效透视变形")
        group_left, group_top, _, _ = group.bbox
        quad = [
            [float(transform_box[offset] - group_left), float(transform_box[offset + 1] - group_top)]
            for offset in (0, 2, 4, 6)
        ]
        mask_index = int(options.get("print_mask_layer_index", -1))
        if mask_index < 0 or mask_index >= len(group):
            raise ValueError(f"场景 {index:02d} 的 PSD 壳面遮罩图层编号无效")
        mask_layer = group[mask_index]
        if getattr(mask_layer, "kind", None) != "pixel":
            raise ValueError(f"场景 {index:02d} 的指定壳面遮罩不是像素图层")
        mask_path = SCENE_DIR / f"face_mask_{index:02d}.png"
        if not mask_path.exists() or mask_path.stat().st_mtime_ns < source_mtime_ns:
            layer_image = mask_layer.topil()
            if layer_image is None:
                raise ValueError(f"场景 {index:02d} 的 PSD 壳面遮罩图层无法读取")
            left, top, _, _ = mask_layer.bbox
            local_left = left - group_left
            local_top = top - group_top
            canvas_width = group.bbox[2] - group_left
            canvas_height = group.bbox[3] - group_top
            if local_left < 0 or local_top < 0 or local_left + layer_image.width > canvas_width or local_top + layer_image.height > canvas_height:
                raise ValueError(f"场景 {index:02d} 的壳面遮罩超出场景画布")
            mask = Image.new("L", (canvas_width, canvas_height), 0)
            mask.paste(layer_image.convert("RGBA").getchannel("A"), (local_left, local_top))
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = mask_path.with_suffix(mask_path.suffix + ".tmp")
            mask.save(temporary, format="PNG")
            temporary.replace(mask_path)

        foreground_layers = []
        for layer_index in options.get("foreground_layer_indices", []):
            layer_index = int(layer_index)
            if layer_index < 0 or layer_index >= len(group):
                raise ValueError(f"场景 {index:02d} 的前景图层编号无效：{layer_index}")
            foreground_layer = group[layer_index]
            if getattr(foreground_layer, "kind", None) != "pixel" or not foreground_layer.visible:
                raise ValueError(f"场景 {index:02d} 的前景图层 {layer_index} 不是可见像素图层")
            foreground_path = SCENE_DIR / f"foreground_{index:02d}_{layer_index:02d}.png"
            _save_layer_rgba(foreground_layer, group, foreground_path, source_mtime_ns)
            blend_name = getattr(foreground_layer.blend_mode, "name", "NORMAL").lower()
            foreground_layers.append({
                "layer_index": layer_index,
                "path": foreground_path.relative_to(APP_ROOT).as_posix(),
                "opacity": int(foreground_layer.opacity),
                "blend_mode": "multiply" if "multiply" in blend_name else "normal",
            })

        results.append({
            "index": index,
            "name": options.get("name", SCENE_NAMES[index - 1]),
            "smart_object_layer_index": next(
                layer_index for layer_index, layer in enumerate(group) if layer is smart_object
            ),
            "smart_object_source_size": [MOCKUP_WIDTH, MOCKUP_HEIGHT],
            "quad": quad,
            "print_mask": mask_path.relative_to(APP_ROOT).as_posix(),
            "foreground_layers": foreground_layers,
        })
    return results


def _fit_direct_canvas(source: Image.Image, size: tuple[int, int]) -> Image.Image:
    source = ImageOps.exif_transpose(source).convert("RGBA")
    if not _can_fit_directly(source.size):
        raise ValueError("原图比例不适合整幅直出。")
    return source.resize(size, Image.Resampling.LANCZOS)


def fit_mockup_canvas(source: Image.Image, *, direct: bool = False) -> Image.Image:
    size = (MOCKUP_WIDTH, MOCKUP_HEIGHT)
    if direct:
        return _fit_direct_canvas(source, size)
    return fit_without_cropping(source, size)


def render_scene(base_path: Path, art: Image.Image, calibration: dict[str, Any] | None) -> Image.Image:
    try:
        base = np.asarray(Image.open(base_path).convert("RGB"))
    except OSError as exc:
        raise ValueError(f"无法读取场景底图：{base_path.name}") from exc
    height, width = base.shape[:2]
    if not calibration or len(calibration.get("quad", [])) != 4:
        raise ValueError("PSD 智能对象透视范围缺失，无法渲染该场景")
    if art.size != (MOCKUP_WIDTH, MOCKUP_HEIGHT):
        raise ValueError(f"商品预览图必须先适配到 {MOCKUP_WIDTH} × {MOCKUP_HEIGHT} px")
    quad = np.asarray(calibration["quad"], dtype=np.float32)
    source_rgba = np.asarray(art.convert("RGBA"))
    source_rgb = source_rgba[:, :, :3]
    source_alpha = source_rgba[:, :, 3]
    target = np.asarray(
        [[0, 0], [MOCKUP_WIDTH - 1, 0], [MOCKUP_WIDTH - 1, MOCKUP_HEIGHT - 1], [0, MOCKUP_HEIGHT - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(target, quad)
    warped_rgb = cv2.warpPerspective(source_rgb, transform, (width, height), flags=cv2.INTER_CUBIC)
    warped_alpha = cv2.warpPerspective(source_alpha, transform, (width, height), flags=cv2.INTER_LINEAR)
    mask_path = calibration.get("print_mask")
    if not mask_path:
        raise ValueError(f"场景 {calibration.get('index', '?'):02} 缺少 PSD 壳面遮罩")
    try:
        mask = np.asarray(Image.open(APP_ROOT / mask_path).convert("L"))
    except OSError as exc:
        raise ValueError(f"场景 {calibration.get('index', '?'):02} 的 PSD 壳面遮罩无法读取") from exc
    if mask.shape != (height, width):
        raise ValueError(f"场景 {calibration.get('index', '?'):02} 的 PSD 壳面遮罩尺寸不匹配")
    warped_alpha = cv2.min(warped_alpha, mask)
    gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    illumination = cv2.GaussianBlur(gray, (0, 0), 22)
    sample = illumination[warped_alpha > 8]
    baseline = float(np.median(sample)) if sample.size else 128.0
    light_factor = np.clip(illumination.astype(np.float32) / max(1.0, baseline), 0.58, 1.42)
    warped_rgb = (warped_rgb.astype(np.float32) * light_factor[:, :, None]).clip(0, 255).astype(np.uint8)
    alpha = warped_alpha.astype(np.float32) / 255.0
    composed = (warped_rgb.astype(np.float32) * alpha[:, :, None] + base.astype(np.float32) * (1 - alpha[:, :, None])).clip(0, 255).astype(np.uint8)

    scene_index = calibration.get("index", "?")
    for foreground in calibration.get("foreground_layers", []):
        try:
            pixels = np.asarray(Image.open(APP_ROOT / foreground["path"]).convert("RGBA"))
        except OSError as exc:
            raise ValueError(f"场景 {scene_index:02} 的 PSD 前景图层无法读取：{foreground.get('layer_index')}") from exc
        if pixels.shape[:2] != (height, width):
            raise ValueError(f"场景 {scene_index:02} 的 PSD 前景图层尺寸不匹配：{foreground.get('layer_index')}")
        overlay_alpha = pixels[:, :, 3].astype(np.float32) / 255.0
        overlay_alpha *= float(foreground.get("opacity", 255)) / 255.0
        base_float = composed.astype(np.float32)
        overlay_rgb = pixels[:, :, :3].astype(np.float32)
        if foreground.get("blend_mode") == "multiply":
            overlay_rgb = base_float * overlay_rgb / 255.0
        composed = (
            overlay_rgb * overlay_alpha[:, :, None]
            + base_float * (1.0 - overlay_alpha[:, :, None])
        ).clip(0, 255).astype(np.uint8)
    return Image.fromarray(composed)
