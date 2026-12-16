from __future__ import annotations

import base64
import json
import logging
import math
import re
import time
from io import BytesIO
from typing import Any
from urllib.parse import quote, urlparse

import requests
from PIL import Image


TOKENHUB_BASE_URL = "https://tokenhub.tencentmaas.com"
POLL_INTERVAL_SECONDS = 3
POLL_TIMEOUT_SECONDS = 300
SEEDREAM_PROMPT_MAX_CHARS = 600
# Base64 adds roughly one third to the PNG/JPEG size. TokenHub limits the full JSON body to 20 MB.
SEEDREAM_REFERENCE_MAX_BYTES = 14_000_000
_LOGGER = logging.getLogger(__name__)

PROVIDER_OPTIONS = {
    "tokenhub_hy": {
        "label": "TokenHub · Hy Image 3.5",
        "base_url": TOKENHUB_BASE_URL + "/v1",
        "model": "hy-image-v3.5-preview",
    },
    "tokenhub_wand": {
        "label": "TokenHub · WAND Vega Image 1.5 Pro",
        "base_url": TOKENHUB_BASE_URL + "/v1",
        "model": "wand-vega-image-1.5-pro",
    },
    "tokenhub_kling": {
        "label": "TokenHub · Kling Image v3 Omni",
        "base_url": TOKENHUB_BASE_URL + "/v1",
        "model": "kling-image-v3-omni",
    },
    "tokenhub_seedream": {
        "label": "TokenHub · Seedream Image v5 Pro",
        "base_url": TOKENHUB_BASE_URL + "/v1",
        "model": "seedream-image-v5.0-pro",
    },
    "openai_images": {
        "label": "OpenAI 兼容图片接口",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-image-1",
    },
}


def direct_generation_size(provider_type: str, model: str) -> str | None:
    model = model.strip().lower()
    if provider_type == "tokenhub_seedream" and model == PROVIDER_OPTIONS["tokenhub_seedream"]["model"]:
        return "1504x3008"
    if provider_type == "tokenhub_hy" and model == PROVIDER_OPTIONS["tokenhub_hy"]["model"]:
        return "1618x3289"
    return None


def supports_reference_image(provider_type: str, model: str) -> bool:
    return provider_type == "tokenhub_seedream" and model.strip().lower() == PROVIDER_OPTIONS["tokenhub_seedream"]["model"]


def infer_provider_type(model: str, base_url: str = "") -> str:
    model_id = model.strip().lower()
    if model_id.startswith("hy-image"):
        return "tokenhub_hy"
    if model_id.startswith("wand-vega-image"):
        return "tokenhub_wand"
    if model_id.startswith("kling-image"):
        return "tokenhub_kling"
    if model_id.startswith("seedream-image") and "tokenhub" in base_url.lower():
        return "tokenhub_seedream"
    return "openai_images"


def tokenhub_url(base_url: str, route: str) -> str:
    base = base_url.strip().rstrip("/")
    if base.lower().endswith("/v1"):
        base = base[:-3]
    return f"{base}/v1/{route.lstrip('/')}"


def openai_image_url(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if base.endswith("/images/generations"):
        return base
    if not urlparse(base).path.rstrip("/").endswith("/v1"):
        base += "/v1"
    return base + "/images/generations"


def openai_image_edit_url(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if base.endswith("/images/edits"):
        return base
    if not urlparse(base).path.rstrip("/").endswith("/v1"):
        base += "/v1"
    return base + "/images/edits"


def model_catalog_url(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if base.endswith("/models"):
        return base
    if not urlparse(base).path.rstrip("/").endswith("/v1"):
        base += "/v1"
    return base + "/models"


def provider_request_url(provider_type: str, base_url: str) -> str:
    routes = {
        "tokenhub_hy": "wand/hunyuan-image/v35-generation",
        "tokenhub_wand": "wand/vega-images/generations",
        "tokenhub_kling": "wand/kling-image/generation",
        "tokenhub_seedream": "wand/si-image/generation",
    }
    if provider_type == "openai_images":
        return openai_image_url(base_url)
    route = routes.get(provider_type)
    if not route:
        raise ValueError(f"不支持的图片接口类型：{provider_type}")
    return tokenhub_url(base_url, route)


def build_request_payload(
    provider_type: str,
    model: str,
    prompt: str,
    *,
    output_size: str | None = None,
    reference_image: bytes | None = None,
) -> dict[str, Any]:
    if reference_image is not None and not supports_reference_image(provider_type, model):
        raise ValueError("此模型配置暂不支持参考图生图，请选择 Seedream v5 Pro。")
    if output_size is not None and output_size != direct_generation_size(provider_type, model):
        raise ValueError("当前模型未验证支持要求的整幅直出尺寸。")
    if provider_type == "tokenhub_seedream" and len(prompt) > SEEDREAM_PROMPT_MAX_CHARS:
        raise ValueError(f"Seedream v5 Pro 提示词上限为 {SEEDREAM_PROMPT_MAX_CHARS} 个字符，请缩短描述后重试。")
    if provider_type == "tokenhub_hy":
        return {
            "model": model,
            "size": output_size or "1618x3289",
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": prompt}],
            }],
            "stream": True,
        }
    if provider_type == "tokenhub_seedream":
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "size": output_size or "2K",
            "response_format": "url",
            "watermark": False,
        }
        if reference_image is not None:
            if len(reference_image) > SEEDREAM_REFERENCE_MAX_BYTES:
                raise ValueError("编码后的参考图会超出模型请求大小上限。")
            if reference_image.startswith(b"\x89PNG\r\n\x1a\n"):
                media_type = "image/png"
            elif reference_image.startswith(b"\xff\xd8\xff"):
                media_type = "image/jpeg"
            else:
                raise ValueError("参考图需要先转换为 PNG 或 JPEG。")
            encoded = base64.b64encode(reference_image).decode("ascii")
            payload["images"] = [f"data:{media_type};base64,{encoded}"]
        return payload
    if provider_type == "tokenhub_wand":
        return {
            "model": model,
            "prompt": prompt,
            "size": "1024x1536",
        }
    if provider_type == "tokenhub_kling":
        return {
            "model": model,
            "prompt": prompt,
            "aspect_ratio": "2:3",
            "resolution": "2k",
            "n": 1,
            "watermark_info": {"enabled": False},
        }
    if provider_type == "openai_images":
        return {"model": model, "prompt": prompt, "size": "1024x1536"}
    raise ValueError(f"不支持的图片接口类型：{provider_type}")


def format_api_error(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        detail = payload.get("error", payload)
        if isinstance(detail, dict):
            message = detail.get("message_zh") or detail.get("message") or detail.get("detail")
            code = detail.get("code") or detail.get("type")
            request_id = detail.get("request_id") or response.headers.get("x-request-id")
            parts = [f"HTTP {response.status_code}"]
            if code:
                parts.append(str(code))
            if message:
                parts.append(str(message))
            if request_id:
                parts.append(f"请求编号 {request_id}")
            return "：".join(parts)
    return f"HTTP {response.status_code}：{response.text[:600].strip() or response.reason}"


class ProviderConcurrencyLimit(ValueError):
    def __init__(self, message: str, *, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class ProviderConnectTimeout(ValueError):
    phase = "connect"

    def __init__(self, message: str = "连接 Seedream 超时，参考图请求未发出。"):
        super().__init__(message)


class ProviderSubmissionUnconfirmed(ValueError):
    def __init__(
        self,
        message: str = "参考图请求可能已被 Seedream 接收，生成结果未确认。",
        *,
        phase: str = "connection",
    ):
        super().__init__(message)
        self.phase = phase


def _generation_response_error(response: requests.Response, model: str) -> ValueError:
    message = format_api_error(response)
    if response.status_code == 429 and model == PROVIDER_OPTIONS["tokenhub_seedream"]["model"]:
        try:
            payload = response.json()
            detail = payload.get("error", payload) if isinstance(payload, dict) else None
        except ValueError:
            detail = None
        if isinstance(detail, dict) and (
            str(detail.get("code") or detail.get("type")).casefold() == "ratelimitexceeded"
            and "generateimage task reached the maximum concurrency" in str(detail.get("message", "")).casefold()
        ):
            try:
                retry_after = float(response.headers.get("Retry-After", ""))
            except ValueError:
                retry_after = None
            if retry_after is not None and (not math.isfinite(retry_after) or retry_after < 0):
                retry_after = None
            return ProviderConcurrencyLimit(message, retry_after=retry_after)
    return ValueError(message)


def _image_from_url(url: str) -> Image.Image:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return Image.open(BytesIO(response.content)).convert("RGBA")


def _image_from_value(value: Any) -> Image.Image | None:
    if isinstance(value, str):
        if value.startswith("data:image/") and "," in value:
            value = value.split(",", 1)[1]
        if value.startswith("http://") or value.startswith("https://"):
            return _image_from_url(value)
        try:
            return Image.open(BytesIO(base64.b64decode(value))).convert("RGBA")
        except Exception:
            return None
    if not isinstance(value, dict):
        return None
    for key in ("url", "b64_json", "image_url", "image"):
        if key in value:
            image = _image_from_value(value[key])
            if image is not None:
                return image
    return None


def _image_from_response(payload: dict[str, Any]) -> Image.Image | None:
    data = payload.get("data", payload.get("images", []))
    if isinstance(data, list):
        for item in data:
            image = _image_from_value(item)
            if image is not None:
                return image
    choices = payload.get("choices", [])
    if isinstance(choices, list):
        for choice in choices:
            delta = choice.get("delta", {}) if isinstance(choice, dict) else {}
            message = choice.get("message", {}) if isinstance(choice, dict) else {}
            for section in (delta, message):
                image = _image_from_value(section.get("image"))
                if image is not None:
                    return image
                content = section.get("content", [])
                if isinstance(content, list):
                    for item in content:
                        image = _image_from_value(item)
                        if image is not None:
                            return image
    return None


def _check_response(response: requests.Response) -> dict[str, Any]:
    if not response.ok:
        raise ValueError(format_api_error(response))
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError(f"接口返回的不是 JSON：{response.text[:400]}") from exc
    if not isinstance(payload, dict):
        raise ValueError("接口响应格式错误：顶层内容应为 JSON 对象。")
    if payload.get("error"):
        raise ValueError(format_api_error(response))
    code = payload.get("code")
    if isinstance(code, int) and code != 0:
        message = payload.get("message") or f"TokenHub 错误码 {code}"
        request_id = payload.get("request_id")
        if request_id:
            message = f"{message}（请求编号 {request_id}）"
        raise ValueError(message)
    return payload


def _response_request_id(response: requests.Response, *, body_available: bool = True) -> str:
    request_id = response.headers.get("x-request-id")
    if not request_id and body_available:
        try:
            payload = response.json()
        except ValueError:
            return "-"
        if isinstance(payload, dict):
            request_id = payload.get("request_id")
            detail = payload.get("error")
            if not request_id and isinstance(detail, dict):
                request_id = detail.get("request_id")
    if isinstance(request_id, str) and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", request_id):
        return request_id
    return "-"


def _log_seedream_reference_post(
    level: int, body_bytes: int, started_at: float, phase: str, request_id: str = "-"
) -> None:
    _LOGGER.log(
        level, "Seedream reference POST body_bytes=%d elapsed_seconds=%.3f phase=%s request_id=%s",
        body_bytes, time.monotonic() - started_at, phase, request_id,
    )


def _post_seedream_reference(
    endpoint: str, headers: dict[str, str], payload: dict[str, Any]
) -> requests.Response:
    body = json.dumps(payload, allow_nan=False).encode("utf-8")
    started_at = time.monotonic()
    response = None
    try:
        # urllib3 uses the connect timeout while writing the request body.
        with requests.post(
            endpoint, headers=headers, data=body, timeout=(60, 180), stream=True, allow_redirects=False,
        ) as response:
            # Read the body here so a truncated response retains its request ID header.
            _ = response.content
    except (
        requests.exceptions.Timeout,
        requests.exceptions.ConnectionError,
        requests.exceptions.ChunkedEncodingError,
        requests.exceptions.ContentDecodingError,
    ) as exc:
        if response is None and isinstance(exc, requests.exceptions.ConnectTimeout):
            _log_seedream_reference_post(logging.WARNING, len(body), started_at, "connect")
            raise ProviderConnectTimeout() from None
        detail = str(exc).casefold()
        response_error = response is not None or isinstance(exc, (
            requests.exceptions.ReadTimeout, requests.exceptions.ChunkedEncodingError,
            requests.exceptions.ContentDecodingError,
        ))
        if "write operation timed out" in detail:
            phase, message = "send", "发送参考图超时，请求可能已被 Seedream 接收。"
        elif response_error or "read timed out" in detail:
            phase, message = "response", "接收 Seedream 响应失败，生成结果未确认。"
        else:
            phase, message = "connection", "参考图请求连接中断，生成结果未确认。"
        request_id = _response_request_id(response, body_available=False) if response is not None else "-"
        _log_seedream_reference_post(logging.WARNING, len(body), started_at, phase, request_id)
        raise ProviderSubmissionUnconfirmed(message, phase=phase) from None
    if 300 <= response.status_code < 400:
        _log_seedream_reference_post(logging.WARNING, len(body), started_at, "redirect", _response_request_id(response))
        raise ValueError(f"Seedream 返回 HTTP {response.status_code} 重定向，请检查模型 API 地址。")
    _log_seedream_reference_post(
        logging.INFO if response.ok else logging.WARNING, len(body), started_at,
        "response_received" if response.ok else "http_response", _response_request_id(response),
    )
    return response


def _submit_sync(
    endpoint: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    stream: bool = False,
    report_cost=None,
    *,
    reference_request: bool = False,
) -> Image.Image:
    if reference_request:
        response = _post_seedream_reference(endpoint, headers, payload)
    else:
        response = requests.post(endpoint, headers=headers, json=payload, timeout=(15, 180), stream=stream)
    if not response.ok:
        raise _generation_response_error(response, payload["model"])
    if stream and "text/event-stream" in response.headers.get("content-type", "").lower():
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", "replace") if isinstance(raw_line, bytes) else raw_line
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            _report_cost(event, report_cost)
            choices = event.get("choices", [])
            if choices:
                delta = choices[0].get("delta", {})
                image = _image_from_value(delta.get("image"))
                if image is not None:
                    return image
                if delta.get("error"):
                    raise ValueError(str(delta["error"]))
            if event.get("error"):
                raise ValueError(str(event["error"]))
        raise ValueError("模型流已结束，但没有返回最终图片 URL。")
    payload = _check_response(response)
    _report_cost(payload, report_cost)
    image = _image_from_response(payload)
    if image is None:
        raise ValueError("图片接口已响应，但响应中没有可读取的图片 URL 或 Base64 数据。")
    return image


def _poll_task(
    endpoint: str,
    headers: dict[str, str],
    task_id: str,
    provider_type: str,
    timeout_seconds: int = POLL_TIMEOUT_SECONDS,
    poll_interval: float = POLL_INTERVAL_SECONDS,
    report_cost=None,
) -> Image.Image:
    task_url = endpoint.rstrip("/") + "/" + quote(task_id, safe="")
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        response = requests.get(task_url, headers=headers, timeout=30)
        payload = _check_response(response)
        _report_cost(payload, report_cost)
        if provider_type == "tokenhub_wand":
            status = str(payload.get("status", "")).lower()
            if status == "completed":
                image = _image_from_response(payload)
                if image is not None:
                    return image
            elif status in {"failed", "cancelled", "incomplete"}:
                raise ValueError(payload.get("message", f"WAND 任务结束，状态为 {status}。"))
        else:
            data = payload.get("data", {})
            status = str(data.get("task_status", "")).lower() if isinstance(data, dict) else ""
            if status == "succeed":
                result = data.get("task_result", {})
                for key in ("images", "series_images"):
                    for item in result.get(key, []):
                        image = _image_from_value(item)
                        if image is not None:
                            return image
                raise ValueError("Kling 任务成功，但响应没有图片 URL。")
            if status == "failed":
                raise ValueError(data.get("task_status_msg") or "Kling 图片生成任务失败。")
        time.sleep(poll_interval)
    raise TimeoutError("图片生成任务等待超过 5 分钟，请在错误提示中记录任务 ID 后重试。")


def generate_image(
    provider_type: str,
    base_url: str,
    model: str,
    api_key: str,
    prompt: str,
    *,
    report_cost=None,
    output_size: str | None = None,
    reference_image: bytes | None = None,
) -> Image.Image:
    endpoint = provider_request_url(provider_type, base_url)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = build_request_payload(
        provider_type, model, prompt, output_size=output_size, reference_image=reference_image
    )
    if provider_type == "tokenhub_hy":
        return _submit_sync(endpoint, headers, payload, stream=True, report_cost=report_cost)
    if provider_type in {"tokenhub_seedream", "openai_images"}:
        return _submit_sync(
            endpoint, headers, payload, report_cost=report_cost, reference_request=reference_image is not None,
        )
    response = requests.post(endpoint, headers=headers, json=payload, timeout=(15, 180))
    submitted = _check_response(response)
    _report_cost(submitted, report_cost)
    if provider_type == "tokenhub_wand":
        task_id = submitted.get("task_id")
        if not task_id:
            raise ValueError("WAND 提交响应没有 task_id。")
        return _poll_task(tokenhub_url(base_url, "wand/vega-images/tasks"), headers, task_id, provider_type, report_cost=report_cost)
    if provider_type == "tokenhub_kling":
        data = submitted.get("data", {})
        task_id = data.get("task_id") if isinstance(data, dict) else None
        if not task_id:
            raise ValueError("Kling 提交响应没有 data.task_id。")
        return _poll_task(tokenhub_url(base_url, "wand/kling-image/tasks"), headers, task_id, provider_type, report_cost=report_cost)
    raise ValueError(f"不支持的图片接口类型：{provider_type}")


def edit_image(
    base_url: str,
    model: str,
    api_key: str,
    prompt: str,
    image: Image.Image,
    mask: Image.Image,
    *,
    report_cost=None,
) -> tuple[Image.Image, float | None]:
    endpoint = openai_image_edit_url(base_url)
    image_buffer = BytesIO()
    mask_buffer = BytesIO()
    image.convert("RGBA").save(image_buffer, format="PNG")
    # OpenAI-compatible edit APIs treat transparent mask pixels as editable.
    # The input mask is white over the protected subject and black on the background.
    mask_alpha = mask.convert("L")
    protected_mask = Image.new("RGBA", mask_alpha.size, (255, 255, 255, 0))
    protected_mask.putalpha(mask_alpha)
    protected_mask.save(mask_buffer, format="PNG")
    image_buffer.seek(0)
    mask_buffer.seek(0)
    response = requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {api_key}"},
        data={"model": model, "prompt": prompt, "size": "auto"},
        files={
            "image": ("customer-artwork.png", image_buffer, "image/png"),
            "mask": ("subject-mask.png", mask_buffer, "image/png"),
        },
        timeout=(15, 240),
    )
    if not response.ok:
        raise ValueError(format_api_error(response))
    payload = _check_response(response)
    actual_cost = _report_cost(payload, report_cost)
    edited = _image_from_response(payload)
    if edited is None:
        raise ValueError("图片编辑接口已响应，但没有返回可读取的图片。")
    return edited, actual_cost


def _report_cost(payload, callback):
    cost = _cost_rmb(payload)
    if cost is not None and callback:
        callback(cost)
    return cost


def _cost_rmb(payload):
    actual_cost = payload.get("cost_rmb")
    usage = payload.get("usage")
    if actual_cost is None and isinstance(usage, dict):
        actual_cost = usage.get("cost_rmb")
        if actual_cost is None and str(usage.get("currency", "")).upper() in {"CNY", "RMB"}:
            actual_cost = usage.get("cost")
    if actual_cost is None:
        billing = payload.get("billing")
        if isinstance(billing, dict) and str(billing.get("currency", "")).upper() in {"CNY", "RMB"}:
            actual_cost = billing.get("amount")
    try:
        parsed_cost = float(actual_cost)
    except (TypeError, ValueError):
        return None
    return parsed_cost if math.isfinite(parsed_cost) and parsed_cost >= 0 else None


def probe_image_edit_endpoint(base_url: str, api_key: str) -> tuple[bool, str]:
    endpoint = openai_image_edit_url(base_url)
    try:
        response = requests.options(
            endpoint,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=12,
        )
    except requests.RequestException as exc:
        return False, f"无法探测图片编辑路由：{exc}"
    if response.status_code in {404, 410}:
        return False, f"服务未提供兼容的图片编辑路由（HTTP {response.status_code}）。"
    if response.status_code >= 500:
        return False, f"图片编辑路由探测失败：HTTP {response.status_code}。"
    return True, f"图片编辑路由可访问（HTTP {response.status_code}）。未发送图片，也未产生修图费用。"
