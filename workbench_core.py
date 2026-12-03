from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from psd_tools import PSDImage

from model_providers import infer_provider_type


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
RENDERER_VERSION = "subject-fit-2"
MOCKUP_WIDTH = 1575
MOCKUP_HEIGHT = 3150
TEMPLATE_REFERENCE = APP_ROOT / "assets" / "templates" / "uv_17promax_reference.tif"
PRINTABLE_AREA_MASK = APP_ROOT / "assets" / "templates" / "printable_area_1132x2264.png"
SUBJECT_SAFE_AREA_MASK = APP_ROOT / "assets" / "templates" / "subject_safe_area_1132x2264.png"
AUTO_PALETTE_GUIDANCE = (
    "颜色优先遵循图案描述中明确指定的要求。没有指定颜色时，请依据主体元素、绘画方式和整体氛围自动搭配协调配色，"
    "明确区分背景、主体和点缀色，并保持适合手机壳印花的色彩层次。"
)
CAMERA_SAFE_COMPOSITION_GUIDANCE = (
    "构图参考画布 1132 × 2264 px（1:2）。主要主体完整外轮廓必须位于黄色内侧安全线以内，宽度不超过画布 70%，高度不超过画布 35%；"
    "主体中心安排在画布高度约 60%–75% 处，避开摄像头开孔、壳边和圆角。"
    "顶部 35% 只放背景、纹理和非关键装饰。背景与纹理可铺满画布并延伸至边缘，不留白；不得为铺满而裁切主体。"
    "即使原始描述要求大特写或主体位于上方，也必须遵守黄色安全线与主体尺寸上限。"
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


def build_image_prompt(prompt: str, style: str, placement: str, model: str = "") -> str:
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

    camera_safe_line = round(PRINT_HEIGHT * 0.35)
    dash_width = 34
    gap_width = 20
    for x in range(0, PRINT_WIDTH, dash_width + gap_width):
        draw.line(
            (x, camera_safe_line, min(x + dash_width, PRINT_WIDTH - 1), camera_safe_line),
            fill=(255, 190, 0, 230),
            width=3,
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
    canvas = Image.new("RGBA", (PRINT_WIDTH, PRINT_HEIGHT), (0, 0, 0, 0))
    if not artwork.visible:
        return canvas
    source = ImageOps.exif_transpose(source).convert("RGBA")
    effective_scale = artwork.scale / 100 * ARTWORK_AUTOFIT_SCALE
    width = max(1, round(PRINT_WIDTH * effective_scale))
    height = max(1, round(PRINT_HEIGHT * effective_scale))
    if artwork.placement == "满版":
        fitted = fit_without_cropping(source, (width, height))
    else:
        fitted = source.copy()
        fitted.thumbnail((width, height), Image.Resampling.LANCZOS)
    fitted = fitted.rotate(-artwork.rotation, resample=Image.Resampling.BICUBIC, expand=True)
    alpha = fitted.getchannel("A").point(lambda value: round(value * artwork.opacity / 100))
    fitted.putalpha(alpha)
    return mirror_extend_to_canvas(
        fitted,
        (PRINT_WIDTH, PRINT_HEIGHT),
        artwork.x_offset,
        artwork.y_offset,
    )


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


def fit_mockup_canvas(source: Image.Image) -> Image.Image:
    source = ImageOps.exif_transpose(source).convert("RGBA")
    return fit_without_cropping(source, (MOCKUP_WIDTH, MOCKUP_HEIGHT))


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
