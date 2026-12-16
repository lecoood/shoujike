import base64
import io
import unittest
from unittest.mock import patch

from PIL import Image

import model_providers as providers


class FakeResponse:
    def __init__(self, payload=None, status_code=200, headers=None, text="", lines=None, content=b""):
        self.payload = payload
        self.status_code = status_code
        self.headers = headers or {"content-type": "application/json"}
        self.text = text
        self.lines = lines or []
        self.content = content
        self.ok = 200 <= status_code < 400
        self.reason = "test response"

    def json(self):
        if self.payload is None:
            raise ValueError("response has no JSON payload")
        return self.payload

    def raise_for_status(self):
        if not self.ok:
            raise ValueError(f"HTTP {self.status_code}")

    def iter_lines(self, decode_unicode=False):
        return iter(self.lines)


def tiny_png() -> bytes:
    image = Image.new("RGB", (2, 2), (24, 128, 210))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class ProviderAdapterTests(unittest.TestCase):
    def test_legacy_profiles_infer_the_provider_from_model_id(self):
        self.assertEqual(providers.infer_provider_type("seedream-image-v5.0-pro", "https://tokenhub.tencentmaas.com/v1"), "tokenhub_seedream")
        self.assertEqual(providers.infer_provider_type("hy-image-v3.5-preview"), "tokenhub_hy")
        self.assertEqual(providers.infer_provider_type("wand-vega-image-1.5-pro"), "tokenhub_wand")
        self.assertEqual(providers.infer_provider_type("kling-image-v3-omni"), "tokenhub_kling")
        self.assertEqual(providers.infer_provider_type("gpt-image-1"), "openai_images")

    def test_provider_routes_match_tokenhub_image_documentation(self):
        base = "https://tokenhub.tencentmaas.com/v1"
        self.assertEqual(providers.provider_request_url("tokenhub_hy", base), "https://tokenhub.tencentmaas.com/v1/wand/hunyuan-image/v35-generation")
        self.assertEqual(providers.provider_request_url("tokenhub_seedream", base), "https://tokenhub.tencentmaas.com/v1/wand/si-image/generation")
        self.assertEqual(providers.provider_request_url("tokenhub_wand", base), "https://tokenhub.tencentmaas.com/v1/wand/vega-images/generations")
        self.assertEqual(providers.provider_request_url("tokenhub_kling", base), "https://tokenhub.tencentmaas.com/v1/wand/kling-image/generation")
        self.assertEqual(providers.provider_request_url("openai_images", base), "https://tokenhub.tencentmaas.com/v1/images/generations")

    def test_seedream_sync_request_parses_url_image(self):
        response = FakeResponse({"data": [{"url": "https://images.example.test/result.png"}]})
        image_response = FakeResponse(content=tiny_png())
        with patch.object(providers.requests, "post", return_value=response) as post, patch.object(providers.requests, "get", return_value=image_response):
            image = providers.generate_image(
                "tokenhub_seedream",
                "https://tokenhub.tencentmaas.com/v1",
                "seedream-image-v5.0-pro",
                "test-key",
                "Minimal vertical design",
            )
        self.assertEqual(image.size, (2, 2))
        self.assertEqual(post.call_args.args[0], "https://tokenhub.tencentmaas.com/v1/wand/si-image/generation")
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["model"], "seedream-image-v5.0-pro")
        self.assertEqual(body["response_format"], "url")
        self.assertEqual(body["size"], "2K")
        self.assertNotIn("images", body)

    def test_seedream_recognizes_only_explicit_concurrency_rejections(self):
        model = "seedream-image-v5.0-pro"
        for message, error_type in (
            ("GenerateImage task reached the maximum concurrency.", providers.ProviderConcurrencyLimit),
            ("Daily rate limit exceeded.", ValueError),
        ):
            with self.subTest(message=message):
                response = FakeResponse(
                    {"error": {"code": "RateLimitExceeded", "message": message, "request_id": "req-capacity"}},
                    status_code=429,
                    headers={"Retry-After": "12"},
                )
                with patch.object(providers.requests, "post", return_value=response) as post:
                    with self.assertRaises(error_type) as caught:
                        providers.generate_image(
                            "tokenhub_seedream", providers.TOKENHUB_BASE_URL, model, "key", "prompt",
                            reference_image=tiny_png(),
                        )
                self.assertIs(type(caught.exception), error_type)
                self.assertIn("req-capacity", str(caught.exception))
                if isinstance(caught.exception, providers.ProviderConcurrencyLimit):
                    self.assertEqual(caught.exception.retry_after, 12)
                post.assert_called_once()

    def test_seedream_sends_a_single_reference_to_the_full_frame_generation_endpoint(self):
        model = "seedream-image-v5.0-pro"
        reference = tiny_png()
        response = FakeResponse({"data": [{"b64_json": base64.b64encode(reference).decode("ascii")}]})
        with patch.object(providers.requests, "post", return_value=response) as post:
            image = providers.generate_image(
                "tokenhub_seedream", "https://tokenhub.tencentmaas.com/v1", model,
                "test-key", "还原平面印花", output_size="1504x3008", reference_image=reference,
            )
        self.assertEqual(image.size, (2, 2))
        self.assertEqual(post.call_count, 1)
        self.assertEqual(post.call_args.args[0], "https://tokenhub.tencentmaas.com/v1/wand/si-image/generation")
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["prompt"], "还原平面印花")
        self.assertEqual(body["size"], "1504x3008")
        self.assertEqual(len(body["images"]), 1)
        prefix, encoded = body["images"][0].split(",", 1)
        self.assertEqual(prefix, "data:image/png;base64")
        self.assertEqual(base64.b64decode(encoded, validate=True), reference)
        self.assertNotIn("sequential_image_generation", body)

    def test_reference_support_rejects_unverified_models_and_oversized_sources(self):
        model = "seedream-image-v5.0-pro"
        self.assertTrue(providers.supports_reference_image("tokenhub_seedream", model))
        self.assertFalse(providers.supports_reference_image("openai_images", model))
        self.assertFalse(providers.supports_reference_image("tokenhub_seedream", "seedream-image-v5.0-lite"))
        with self.assertRaisesRegex(ValueError, "暂不支持参考图"):
            providers.build_request_payload("openai_images", model, "prompt", reference_image=tiny_png())
        with patch.object(providers, "SEEDREAM_REFERENCE_MAX_BYTES", 1), self.assertRaisesRegex(ValueError, "请求大小上限"):
            providers.build_request_payload("tokenhub_seedream", model, "prompt", reference_image=tiny_png())
        with self.assertRaisesRegex(ValueError, "PNG 或 JPEG"):
            providers.build_request_payload("tokenhub_seedream", model, "prompt", reference_image=b"invalid")

    def test_direct_generation_passes_an_exact_size_to_a_supported_provider(self):
        seedream = "seedream-image-v5.0-pro"
        hy = "hy-image-v3.5-preview"
        self.assertEqual(providers.direct_generation_size("tokenhub_seedream", seedream), "1504x3008")
        self.assertEqual(providers.direct_generation_size("tokenhub_hy", hy), "1618x3289")
        self.assertIsNone(providers.direct_generation_size("openai_images", "gpt-image-1"))
        self.assertIsNone(providers.direct_generation_size("tokenhub_hy", "custom-hy"))
        for adapter, model, size in (("tokenhub_seedream", seedream, "1504x3008"), ("tokenhub_hy", hy, "1618x3289")):
            with self.subTest(adapter=adapter), patch.object(providers, "_submit_sync") as submit:
                providers.generate_image(adapter, "https://example.test/v1", model, "key", "prompt", output_size=size)
                self.assertEqual(submit.call_args.args[2]["size"], size)
        with self.assertRaisesRegex(ValueError, "整幅直出尺寸"):
            providers.build_request_payload("openai_images", "gpt-image-1", "prompt", output_size="1504x3008")

    def test_hy_stream_extracts_final_image_url(self):
        event = {"choices": [{"delta": {"image": {"url": "https://images.example.test/hy.png"}}}]}
        line = "data: " + __import__("json").dumps(event)
        response = FakeResponse(headers={"content-type": "text/event-stream"}, lines=[line, "data: [DONE]"])
        with patch.object(providers.requests, "post", return_value=response) as post, patch.object(providers.requests, "get", return_value=FakeResponse(content=tiny_png())):
            image = providers.generate_image(
                "tokenhub_hy",
                "https://tokenhub.tencentmaas.com",
                "hy-image-v3.5-preview",
                "test-key",
                "A blue circle",
            )
        self.assertEqual(image.size, (2, 2))
        self.assertIn("/v1/wand/hunyuan-image/v35-generation", post.call_args.args[0])
        self.assertTrue(post.call_args.kwargs["json"]["stream"])

    def test_wand_submission_polls_and_reads_result_url(self):
        post_response = FakeResponse({"task_id": "wand-task"})
        poll_response = FakeResponse({"status": "completed", "data": [{"url": "https://images.example.test/wand.png"}]})
        with patch.object(providers, "POLL_INTERVAL_SECONDS", 0), patch.object(providers.requests, "post", return_value=post_response) as post, patch.object(providers.requests, "get", side_effect=[poll_response, FakeResponse(content=tiny_png())]) as get:
            image = providers.generate_image(
                "tokenhub_wand",
                "https://tokenhub.tencentmaas.com/v1",
                "wand-vega-image-1.5-pro",
                "test-key",
                "A blue circle",
            )
        self.assertEqual(image.size, (2, 2))
        self.assertIn("/v1/wand/vega-images/generations", post.call_args.args[0])
        self.assertEqual(get.call_args_list[0].args[0], "https://tokenhub.tencentmaas.com/v1/wand/vega-images/tasks/wand-task")

    def test_kling_submission_polls_task_result_images(self):
        post_response = FakeResponse({"code": 0, "data": {"task_id": "kling-task", "task_status": "submitted"}})
        poll_response = FakeResponse({"code": 0, "data": {"task_status": "succeed", "task_result": {"images": [{"url": "https://images.example.test/kling.png"}]}}})
        with patch.object(providers, "POLL_INTERVAL_SECONDS", 0), patch.object(providers.requests, "post", return_value=post_response) as post, patch.object(providers.requests, "get", side_effect=[poll_response, FakeResponse(content=tiny_png())]) as get:
            image = providers.generate_image(
                "tokenhub_kling",
                "https://tokenhub.tencentmaas.com/v1",
                "kling-image-v3-omni",
                "test-key",
                "A blue circle",
            )
        self.assertEqual(image.size, (2, 2))
        self.assertIn("/v1/wand/kling-image/generation", post.call_args.args[0])
        self.assertEqual(post.call_args.kwargs["json"]["aspect_ratio"], "2:3")
        self.assertEqual(get.call_args_list[0].args[0], "https://tokenhub.tencentmaas.com/v1/wand/kling-image/tasks/kling-task")

    def test_openai_compatible_route_parses_base64_image(self):
        encoded = base64.b64encode(tiny_png()).decode("ascii")
        response = FakeResponse({"data": [{"b64_json": encoded}]})
        with patch.object(providers.requests, "post", return_value=response) as post:
            image = providers.generate_image(
                "openai_images",
                "https://api.example.test/v1",
                "custom-image-model",
                "test-key",
                "A blue circle",
            )
        self.assertEqual(image.size, (2, 2))
        self.assertEqual(post.call_args.args[0], "https://api.example.test/v1/images/generations")

    def test_image_edit_mask_keeps_subject_opaque_and_background_editable(self):
        encoded = base64.b64encode(tiny_png()).decode("ascii")
        response = FakeResponse({"data": [{"b64_json": encoded}]})
        image = Image.new("RGBA", (2, 2), (20, 30, 40, 255))
        mask = Image.new("L", (2, 2), 0)
        mask.putpixel((0, 0), 255)
        with patch.object(providers.requests, "post", return_value=response) as post:
            providers.edit_image(
                "https://api.example.test/v1",
                "edit-model",
                "test-key",
                "Preserve subject",
                image,
                mask,
            )
        mask_file = post.call_args.kwargs["files"]["mask"][1]
        with Image.open(mask_file) as submitted_mask:
            self.assertEqual(submitted_mask.mode, "RGBA")
            self.assertEqual(submitted_mask.getpixel((0, 0))[3], 255)
            self.assertEqual(submitted_mask.getpixel((1, 1))[3], 0)

    def test_api_errors_keep_provider_message_and_request_id(self):
        response = FakeResponse(
            {"error": {"code": "invalid_parameter", "message_zh": "无效尺寸", "request_id": "request-1"}},
            status_code=400,
        )
        message = providers.format_api_error(response)
        self.assertIn("无效尺寸", message)
        self.assertIn("request-1", message)


if __name__ == "__main__":
    unittest.main()
