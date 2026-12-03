import io
import json
import os
import socket
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

import requests
import uvicorn
from PIL import Image

import web_server


class BrowserWorkbenchApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        cls.port = listener.getsockname()[1]
        listener.close()
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.server = uvicorn.Server(
            uvicorn.Config(web_server.app, host="127.0.0.1", port=cls.port, log_level="critical", access_log=False)
        )
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                if requests.get(f"{cls.base_url}/api/health", timeout=0.3).ok:
                    break
            except requests.RequestException:
                time.sleep(0.05)
        else:
            raise RuntimeError("Web API test server failed to start")

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5)

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.patches = [
            patch.object(web_server, "SETTINGS_PATH", root / "settings.json"),
            patch.object(web_server, "PROJECT_DIR", root / "projects"),
            patch.object(web_server, "USER_DIR", root / "user_data"),
            patch.object(web_server, "EXPORT_DIR", root / "exports"),
            patch.object(web_server, "API_KEYS_PATH", root / "user_data" / "api_keys.json"),
        ]
        for item in self.patches:
            item.start()
        self.keys = {}
        self.keyring_patch = patch.multiple(
            web_server.keyring,
            get_password=Mock(side_effect=lambda _service, profile_id: self.keys.get(profile_id)),
            set_password=Mock(side_effect=lambda _service, profile_id, value: self.keys.__setitem__(profile_id, value)),
            delete_password=Mock(side_effect=lambda _service, profile_id: self.keys.pop(profile_id, None)),
        )
        self.keyring_patch.start()
        with web_server.JOBS_LOCK:
            web_server.JOBS.clear()

    def tearDown(self):
        self.keyring_patch.stop()
        for item in reversed(self.patches):
            item.stop()
        self.temp_dir.cleanup()

    def request(self, method, path, **kwargs):
        return requests.request(method, f"{self.base_url}{path}", timeout=10, **kwargs)

    def save_seedream_profile(self):
        response = self.request(
            "PUT",
            "/api/models",
            json={
                "active_profile": "seedream-test",
                "profiles": [{
                    "profile_id": "seedream-test",
                    "name": "Seedream 测试",
                    "provider_type": "tokenhub_seedream",
                    "base_url": "https://tokenhub.example.test/v1",
                    "model": "seedream-image-v5.0-pro",
                    "api_key": "test-secret-that-must-not-leak",
                }],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_local_workbench_serves_template_and_rejects_non_local_host(self):
        page = self.request("GET", "/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("PHONE CASE STUDIO", page.text)
        self.assertIn('id="print-art"', page.text)
        self.assertIn('id="scene-large-overlay"', page.text)
        self.assertIn("openPrintArtwork", (web_server.WEB_DIR / "app.js").read_text(encoding="utf-8"))
        self.assertIn('id="generation-jobs"', page.text)
        self.assertNotIn('id="job-message"', page.text)
        self.assertNotIn('id="palette"', page.text)
        self.assertIn('data-screen="export-settings"', page.text)
        self.assertIn('id="screen-export-settings"', page.text)
        self.assertIn("设置 → 下载内容", page.text)
        self.assertIn("下载前询问每个文件的保存位置", page.text)
        self.assertIn("无法读取或更改 Chrome 的下载目录", page.text)
        self.assertIn("自动搭配", page.text)
        template = self.request("GET", "/api/templates").json()
        self.assertEqual((template["width_px"], template["height_px"], template["dpi"]), (1618, 3289, 500))
        self.assertEqual(template["composition_canvas"], {"width_px": 1132, "height_px": 2264, "aspect_ratio": "1:2"})
        self.assertEqual(template["printable_area"]["source"], "vendor-reference-estimate")
        self.assertEqual(template["renderer_version"], web_server.RENDERER_VERSION)
        with Image.open(io.BytesIO(self.request("GET", "/api/template/overlay.png").content)) as overlay:
            self.assertEqual(overlay.size, (1618, 3289))
            self.assertEqual(overlay.mode, "RGBA")
        self.assertEqual(len(template["scenes"]), 8)
        rejected = self.request("GET", "/api/health", headers={"Host": "outside.example"})
        self.assertEqual(rejected.status_code, 403)

    def test_prompt_preview_uses_the_shared_camera_safe_prompt_builder(self):
        response = self.request(
            "POST",
            "/api/prompt-preview",
            json={
                "prompt": "主体放在画面上方",
                "style": "平面插画",
                "placement": "满版",
                "model": "seedream-image-v5.0-pro",
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        prompt = response.json()["prompt"]
        self.assertTrue(prompt.startswith("主体放在画面上方\n"))
        self.assertIn("1132 × 2264 px", prompt)
        self.assertIn("完整外轮廓必须位于黄色内侧安全线以内", prompt)
        self.assertIn("宽度不超过画布 70%，高度不超过画布 35%", prompt)
        self.assertIn("顶部 35% 只放背景、纹理和非关键装饰", prompt)
        self.assertIn("不得为铺满而裁切主体", prompt)
        self.assertIn("背景与纹理可铺满画布并延伸至边缘", prompt)
        self.assertIn("即使原始描述要求大特写或主体位于上方", prompt)
        self.assertTrue(prompt.endswith("当前模型：seedream-image-v5.0-pro"))

        invalid = self.request("POST", "/api/prompt-preview", json={"prompt": ""})
        self.assertEqual(invalid.status_code, 400)

    def test_public_host_can_be_explicitly_enabled_and_origin_must_match(self):
        with patch.dict(os.environ, {
            "IMPRINT_ALLOW_REMOTE": "1",
            "IMPRINT_ALLOWED_HOSTS": "studio.example",
        }):
            allowed = self.request(
                "GET",
                "/api/health",
                headers={"Host": "studio.example", "Origin": "http://studio.example"},
            )
            rejected = self.request(
                "GET",
                "/api/health",
                headers={"Host": "studio.example", "Origin": "http://other.example"},
            )
        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(rejected.status_code, 403)

    def test_api_keys_fall_back_to_a_private_file_without_a_system_keyring(self):
        unavailable = web_server.keyring.errors.NoKeyringError("no system keyring")
        with patch.object(web_server.keyring, "set_password", side_effect=unavailable), patch.object(
            web_server.keyring, "get_password", side_effect=unavailable
        ):
            web_server._set_api_key("profile", "server-secret")
            self.assertEqual(web_server._get_api_key("profile"), "server-secret")
        self.assertEqual(json.loads(web_server.API_KEYS_PATH.read_text(encoding="utf-8")), {"profile": "server-secret"})
        if os.name != "nt":
            self.assertEqual(web_server.API_KEYS_PATH.stat().st_mode & 0o777, 0o600)

    def test_model_key_is_saved_but_never_returned_and_catalog_test_does_not_generate(self):
        saved = self.save_seedream_profile()
        encoded = json.dumps(saved, ensure_ascii=False)
        self.assertNotIn("test-secret-that-must-not-leak", encoded)
        self.assertTrue(saved["profiles"][0]["has_api_key"])
        catalog_response = Mock(ok=True, status_code=200)
        catalog_response.json.return_value = {"data": [{"id": "seedream-image-v5.0-pro"}]}
        with patch.object(web_server, "_fetch_model_catalog", return_value=catalog_response) as catalog, patch.object(web_server, "generate_image") as generate:
            result = self.request("POST", "/api/models/test", json={"profile_id": "seedream-test"}).json()
        self.assertTrue(result["ok"])
        self.assertIn("没有生成图片", result["message"])
        catalog.assert_called_once()
        generate.assert_not_called()

    def test_legacy_settings_key_moves_to_credential_store_before_api_response(self):
        settings_path = web_server.SETTINGS_PATH
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(json.dumps({
            "active_profile": "legacy-seedream",
            "profiles": [{
                "profile_id": "legacy-seedream",
                "name": "Seedream 旧配置",
                "base_url": "https://tokenhub.example.test/v1",
                "model": "seedream-image-v5.0-pro",
                "api_key": "legacy-cleartext-key",
            }],
        }), encoding="utf-8")
        response = self.request("GET", "/api/models")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertNotIn("legacy-cleartext-key", response.text)
        self.assertTrue(response.json()["profiles"][0]["has_api_key"])
        disk_text = settings_path.read_text(encoding="utf-8")
        self.assertNotIn("api_key", disk_text)

    def test_generation_preview_transform_and_delivery_share_saved_artwork(self):
        self.save_seedream_profile()
        generated = Image.new("RGBA", (48, 96), (40, 95, 180, 255))
        with patch.object(web_server, "generate_image", return_value=generated) as generate:
            response = self.request(
                "POST",
                "/api/generations",
                json={
                    "prompt": "靛蓝与金色的天眼阶梯纹样",
                    "profile_id": "seedream-test",
                    "style": "细腻纹理",
                    "placement": "满版",
                    "palette": ["靛蓝", "金色"],
                },
            )
            self.assertEqual(response.status_code, 200, response.text)
            job_id = response.json()["job_id"]
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                job = self.request("GET", f"/api/generations/{job_id}").json()
                if job["status"] in {"succeeded", "failed"}:
                    break
                time.sleep(0.1)
        self.assertEqual(job["status"], "succeeded", job)
        self.assertFalse(job["preview_errors"], job)
        generate.assert_called_once()
        self.assertIn("配色策略", generate.call_args.args[4])
        self.assertIn("自动搭配协调配色", generate.call_args.args[4])
        self.assertIn("完整外轮廓必须位于黄色内侧安全线以内", generate.call_args.args[4])
        self.assertIn("主体中心安排在画布高度约 60%–75% 处", generate.call_args.args[4])
        self.assertIn("背景与纹理可铺满画布并延伸至边缘", generate.call_args.args[4])
        artwork_id = job["artwork_id"]
        artworks = self.request("GET", "/api/artworks").json()
        self.assertEqual(len(artworks), 1)
        self.assertEqual(artworks[0]["artwork_id"], artwork_id)
        self.assertEqual(artworks[0]["palette"], [])
        self.assertTrue(all(scene["ready"] for scene in artworks[0]["previews"]))
        self.assertEqual(artworks[0]["preview_renderer_version"], web_server.RENDERER_VERSION)
        stale_preview_path = web_server._artwork_folder(artwork_id) / "previews" / "scene_01.png"
        previous_preview_mtime = stale_preview_path.stat().st_mtime_ns
        web_server._preview_renderer_version_path(artwork_id).write_text("old-renderer", encoding="ascii")
        migrated = self.request("GET", f"/api/artworks/{artwork_id}").json()
        self.assertEqual(migrated["preview_renderer_version"], web_server.RENDERER_VERSION)
        self.assertGreater(stale_preview_path.stat().st_mtime_ns, previous_preview_mtime)
        self.assertTrue(all(scene["ready"] for scene in migrated["previews"]))
        self.assertEqual(len(web_server._all_artworks()), 1)
        generate.assert_called_once()
        self.assertIn("?v=", artworks[0]["image_url"])
        self.assertTrue(all("?v=" in scene["url"] for scene in artworks[0]["previews"]))
        first_print = self.request(
            "GET",
            f"/api/artworks/{artwork_id}/print-preview.png?v={artworks[0]['print_preview_version']}",
        )
        self.assertEqual(first_print.status_code, 200)
        self.assertEqual(first_print.headers.get("Cache-Control"), web_server.IMAGE_CACHE_CONTROL)
        artwork = web_server._load_artwork(artwork_id)
        first_version = web_server._print_preview_version(artwork)
        cached_path = web_server._ensure_print_preview(artwork, first_version)
        cached_mtime = cached_path.stat().st_mtime_ns
        second_print = self.request(
            "GET",
            f"/api/artworks/{artwork_id}/print-preview.png?v={first_version}",
        )
        self.assertEqual(second_print.status_code, 200)
        self.assertEqual(cached_path.stat().st_mtime_ns, cached_mtime)
        self.assertEqual(self.request("GET", artworks[0]["image_url"]).headers.get("Cache-Control"), web_server.IMAGE_CACHE_CONTROL)
        self.assertEqual(self.request("GET", artworks[0]["previews"][0]["url"]).headers.get("Cache-Control"), web_server.IMAGE_CACHE_CONTROL)
        updated = self.request("PUT", f"/api/artworks/{artwork_id}", json={"scale": 125, "rotation": 12})
        self.assertEqual(updated.status_code, 200, updated.text)
        self.assertEqual(updated.json()["scale"], 125)
        self.assertNotEqual(updated.json()["print_preview_version"], first_version)
        changed_print = self.request(
            "GET",
            f"/api/artworks/{artwork_id}/print-preview.png?v={updated.json()['print_preview_version']}",
        )
        self.assertEqual(changed_print.status_code, 200)
        self.assertNotEqual(web_server._ensure_print_preview(web_server._load_artwork(artwork_id), updated.json()["print_preview_version"]), cached_path)
        image_response = self.request("GET", f"/api/artworks/{artwork_id}/previews/4.png")
        with Image.open(io.BytesIO(image_response.content)) as image:
            self.assertEqual(image.size, (1000, 1000))
        export = self.request("POST", f"/api/artworks/{artwork_id}/export", json={"product_id": "CASE 001"})
        self.assertEqual(export.status_code, 200, export.text)
        archive_response = self.request("GET", export.json()["download_url"])
        with zipfile.ZipFile(io.BytesIO(archive_response.content)) as archive:
            names = archive.namelist()
            self.assertIn("CASE_001/CASE_001_print.tif", names)
            self.assertEqual(sum(name.endswith(".jpg") for name in names), 8)
            self.assertIn("CASE_001/delivery_manifest.json", names)

    def test_generation_queue_runs_at_most_five_and_starts_waiting_job(self):
        self.save_seedream_profile()
        five_started = threading.Event()
        six_started = threading.Event()
        release_workers = threading.Event()
        counts_lock = threading.Lock()
        counts = {"active": 0, "started": 0, "maximum": 0}

        def blocked_worker(job_id, body, profile, api_key):
            web_server._update_job(job_id, status="running", stage="generating", progress=2)
            with counts_lock:
                counts["active"] += 1
                counts["started"] += 1
                counts["maximum"] = max(counts["maximum"], counts["active"])
                if counts["started"] >= 5:
                    five_started.set()
                if counts["started"] >= 6:
                    six_started.set()
            release_workers.wait(timeout=10)
            with counts_lock:
                counts["active"] -= 1
            web_server._update_job(
                job_id,
                status="succeeded",
                stage="complete",
                progress=100,
                message="模拟任务完成。",
            )

        job_ids = []
        try:
            with patch.object(web_server, "_run_generation", side_effect=blocked_worker):
                for index in range(6):
                    response = self.request(
                        "POST",
                        "/api/generations",
                        json={
                            "prompt": f"并发测试图案 {index}",
                            "profile_id": "seedream-test",
                            "style": "细腻纹理",
                            "placement": "满版",
                        },
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    job_ids.append(response.json()["job_id"])

                self.assertTrue(five_started.wait(timeout=5), "五个并发工作线程没有启动")
                active = self.request("GET", "/api/generations").json()
                self.assertEqual(len(active), 6)
                self.assertEqual(sum(job["status"] == "running" for job in active), 5)
                self.assertEqual(sum(job["status"] == "queued" for job in active), 1)
                self.assertEqual({job["job_id"] for job in active}, set(job_ids))
        finally:
            release_workers.set()

        self.assertTrue(six_started.wait(timeout=5), "排队中的第六条任务没有自动启动")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            statuses = [self.request("GET", f"/api/generations/{job_id}").json()["status"] for job_id in job_ids]
            if all(status == "succeeded" for status in statuses):
                break
            time.sleep(0.05)
        self.assertEqual(counts["maximum"], 5)
        self.assertTrue(all(status == "succeeded" for status in statuses), statuses)


if __name__ == "__main__":
    unittest.main()
