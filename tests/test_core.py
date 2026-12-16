import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw
from unittest.mock import patch

import app
from workbench_core import (
    _make_background_plate,
    fit_without_cropping,
    segment_customer_subject,
    validate_customer_image,
    validate_direct_artwork,
)


class PrintWorkflowTests(unittest.TestCase):
    def test_image_prompt_protects_camera_crop_zone_and_honors_explicit_upper_placement(self):
        default_prompt = app.build_image_prompt("一只白色猫咪", "平面插画", "满版")
        self.assertIn("1132 × 2264 px", default_prompt)
        self.assertIn("比例 1:2", default_prompt)
        self.assertIn("整张可打印区域均可自由构图", default_prompt)
        self.assertIn("顶部不设固定禁区", default_prompt)
        self.assertIn("整个黄色圆角矩形摄像头模组避让区", default_prompt)
        self.assertIn("不得进入摄像头模组黄色外框及其内部区域", default_prompt)

        long_prompt = app.build_image_prompt("风" * 150, "平面插画", "满版", "seedream-image-v5.0-pro")
        self.assertLessEqual(len(long_prompt), 600)

        explicit_prompt = app.build_image_prompt("主体明确放在画面上方", "平面插画", "局部构图")
        self.assertTrue(explicit_prompt.startswith("主体明确放在画面上方\n"))
        self.assertIn("顶部不设固定禁区", explicit_prompt)

    def test_direct_prompt_preserves_design_description_and_protects_related_subjects(self):
        text = "圣诞老人、完整驯鹿、雪橇和礼物，背景是冬夜街景"
        prompt = app.build_image_prompt(text, "平面插画", "满版", "seedream-image-v5.0-pro", direct=True)
        self.assertTrue(prompt.startswith(text + "\n"))
        for requirement in ("1132 × 2264 px", "比例 1:2", "顶部允许出现汽车", "真实摄像头孔", "实际可打印区域内", "不强制主体集中在下方", "背景自然连续铺满四边"):
            self.assertIn(requirement, prompt)
        self.assertLessEqual(len(prompt), 600)
        with self.assertRaisesRegex(ValueError, "600"):
            app.build_image_prompt("赛车" * 300, "商业摄影", "满版", "seedream-image-v5.0-pro", direct=True)

    def test_direct_composition_checks_print_area_and_measured_camera_mask_only(self):
        image = Image.new("RGB", (160, 320), (36, 62, 90))
        mask = Image.new("L", image.size, 0)
        draw = ImageDraw.Draw(mask)
        draw.rectangle((45, 20, 72, 50), fill=255)  # top logo outside camera
        draw.rectangle((90, 162, 117, 222), fill=255)
        camera_mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(camera_mask).rectangle((5, 5, 30, 35), fill=255)

        with tempfile.TemporaryDirectory() as directory:
            camera_path = Path(directory) / "camera.json"
            camera_path.write_text(json.dumps({
                "canvas_size_px": [1132, 2264],
                "shape": "rounded_rectangle",
                "bounds_px": [35, 35, 220, 255],
                "radius_px": 5,
                "production_ready": True,
                "measurement_status": "test_fixture",
            }), encoding="utf-8")
            with patch("workbench_core.CAMERA_EXCLUSION_MASK", camera_path), \
                 patch("workbench_core.segment_customer_subject", side_effect=lambda source: (mask, mask.getbbox(), 0.05)):
                details = validate_direct_artwork(image)
                self.assertEqual(details["status"], "passed")
                self.assertEqual(details["camera_overlap_pixels"], 0)
                self.assertEqual(details["outside_print_pixels"], 0)

                # Move an object into the measured camera exclusion shape.
                draw.rectangle((10, 10, 20, 20), fill=255)
                details = validate_direct_artwork(image)
                self.assertEqual(details["status"], "out_of_bounds")
                self.assertGreater(details["camera_overlap_pixels"], 0)

        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).rectangle((5, 175, 59, 220), fill=255)
        with tempfile.TemporaryDirectory() as directory:
            camera_path = Path(directory) / "camera.json"
            camera_path.write_text(json.dumps({
                "canvas_size_px": [1132, 2264],
                "shape": "rounded_rectangle",
                "bounds_px": [35, 35, 220, 255],
                "radius_px": 5,
                "production_ready": True,
                "measurement_status": "test_fixture",
            }), encoding="utf-8")
            with patch("workbench_core.CAMERA_EXCLUSION_MASK", camera_path), \
                 patch("workbench_core.segment_customer_subject", return_value=(mask, mask.getbbox(), 0.05)):
                self.assertEqual(validate_direct_artwork(image)["status"], "out_of_bounds")

        with patch("workbench_core.segment_customer_subject", side_effect=RuntimeError("unavailable")) as segment:
            self.assertEqual(validate_direct_artwork(Image.new("RGB", (160, 240)))["status"], "incompatible")
            segment.assert_not_called()
            self.assertEqual(validate_direct_artwork(image)["status"], "unverified")

    def test_direct_validation_fails_closed_when_camera_mask_is_missing(self):
        image = Image.new("RGB", (160, 320), (36, 62, 90))
        mask = Image.new("L", image.size, 255)
        with patch("workbench_core.CAMERA_EXCLUSION_MASK", Path("missing-camera-mask.png")), \
             patch("workbench_core.segment_customer_subject", return_value=(mask, mask.getbbox(), 0.5)):
            result = validate_direct_artwork(image)
        self.assertEqual(result["status"], "unverified")
        self.assertIn("摄像头避让模板", result["message"])

    def test_direct_canvases_preserve_original_edges_without_legacy_adaptation(self):
        source = Image.new("RGBA", (150, 300), (24, 47, 89, 255))
        draw = ImageDraw.Draw(source)
        draw.line((0, 0, 0, 299), fill=(255, 0, 0, 255), width=3)
        draw.line((149, 0, 149, 299), fill=(0, 255, 0, 255), width=3)
        draw.line((0, 0, 149, 0), fill=(0, 0, 255, 255), width=3)
        draw.line((0, 299, 149, 299), fill=(255, 255, 0, 255), width=3)
        artwork = app.Artwork("id", "title", "prompt", "profile", "model", "template", "style", [], "满版", "now", "", render_mode="direct")
        with patch("workbench_core._artwork_subject_mask", side_effect=AssertionError("legacy fitting")), \
             patch("workbench_core.fit_without_cropping", side_effect=AssertionError("legacy fitting")):
            print_canvas = app.fit_print_canvas(source, artwork)
            mockup_canvas = app.fit_mockup_canvas(source, direct=True)
        self.assertEqual(print_canvas.size, (1618, 3289))
        self.assertEqual(mockup_canvas.size, (1575, 3150))
        for canvas in (print_canvas, mockup_canvas):
            self.assertIsNone(ImageChops.difference(canvas.convert("RGB"), source.convert("RGB").resize(canvas.size, Image.Resampling.LANCZOS)).getbbox())
            self.assertEqual(canvas.getchannel("A").getextrema(), (255, 255))

    def test_legacy_seedream_profile_migrates_to_tokenhub_seedream_adapter(self):
        profile = app.model_profile_from_data({
            "profile_id": "legacy",
            "name": "seedream",
            "base_url": "https://tokenhub.tencentmaas.com/v1",
            "model": "seedream-image-v5.0-pro",
        })
        self.assertEqual(profile.provider_type, "tokenhub_seedream")

    def test_api_error_shows_provider_detail_instead_of_only_status(self):
        response = unittest.mock.Mock()
        response.json.return_value = {"error": {"code": "invalid_parameter", "message_zh": "当前模型不支持该尺寸", "request_id": "req-123"}}
        response.status_code = 400
        response.headers = {}
        message = app.response_error(response)
        self.assertIn("当前模型不支持该尺寸", message)
        self.assertIn("req-123", message)

    def test_provider_error_preserves_tokenhub_message_without_unverified_advice(self):
        response = unittest.mock.Mock()
        response.json.return_value = {"error": {"message_zh": "请求中的模型或服务 ID kling-image-v3-omni 不存在，请检查服务 ID 是否正确"}}
        response.status_code = 400
        response.headers = {}
        message = app.response_error(response)
        self.assertIn("kling-image-v3-omni", message)
        self.assertIn("HTTP 400", message)

    def test_source_psd_produces_eight_square_scenes(self):
        scenes = app.ensure_scenes()
        self.assertEqual(len(scenes), 8)
        sizes = []
        for path in scenes:
            with Image.open(path) as image:
                sizes.append(image.size)
        self.assertEqual(sizes, [(1000, 1000)] * 8)

    def test_vendor_reference_retains_500_dpi_and_scene_calibrations(self):
        reference_path = app.APP_ROOT / "assets" / "templates" / "uv_17promax_reference.tif"
        with Image.open(reference_path) as reference:
            self.assertEqual(reference.size, (1618, 3289))
            self.assertEqual(reference.info["dpi"], (500.0, 500.0))
        calibrations = app.load_calibrations()
        self.assertEqual(len(calibrations), 8)
        self.assertTrue(all(len(scene["quad"]) == 4 for scene in calibrations))
        self.assertEqual([scene["smart_object_source_size"] for scene in calibrations], [[1575, 3150]] * 8)
        self.assertEqual(calibrations[3]["print_mask"], "assets/scenes/face_mask_04.png")
        self.assertEqual(calibrations[3]["smart_object_layer_index"], 7)

    def test_all_eight_psd_face_masks_are_covered_by_smart_object_warps(self):
        calibrations = app.load_calibrations()
        target = np.asarray([[0, 0], [1574, 0], [1574, 3149], [0, 3149]], dtype=np.float32)
        for calibration in calibrations:
            with Image.open(app.APP_ROOT / calibration["print_mask"]) as source_mask:
                face_mask = np.asarray(source_mask.convert("L"))
            quad = np.asarray(calibration["quad"], dtype=np.float32)
            transform = cv2.getPerspectiveTransform(target, quad)
            projected = cv2.warpPerspective(
                np.full((3150, 1575), 255, dtype=np.uint8),
                transform,
                (1000, 1000),
                flags=cv2.INTER_LINEAR,
            )
            face_pixels = face_mask > 127
            covered_pixels = (projected > 127) & face_pixels
            self.assertGreaterEqual(
                np.count_nonzero(covered_pixels) / np.count_nonzero(face_pixels),
                0.995,
                f"场景 {calibration['index']:02d} 的智能对象变形没有覆盖完整壳面",
            )

    def test_print_canvas_uses_vendor_uv_dimensions(self):
        artwork = app.Artwork("id", "title", "prompt", "profile", "model", "template", "style", [], "满版", "now", "")
        canvas = app.fit_print_canvas(Image.new("RGBA", (300, 600), (255, 0, 0, 255)), artwork)
        self.assertEqual(canvas.size, (1618, 3289))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "print.tif"
            canvas.save(path, format="TIFF", dpi=(500, 500), compression="tiff_lzw")
            with Image.open(path) as exported:
                self.assertEqual(exported.size, (1618, 3289))
                self.assertEqual(exported.info["dpi"], (500.0, 500.0))

    def test_fit_without_cropping_preserves_source_content_and_fills_both_canvas_ratios(self):
        source = Image.new("RGBA", (300, 450), (20, 40, 60, 255))
        draw = ImageDraw.Draw(source)
        draw.rectangle((140, 5, 160, 25), fill=(255, 0, 0, 255))
        draw.rectangle((140, 425, 160, 445), fill=(0, 255, 0, 255))
        draw.rectangle((5, 215, 25, 235), fill=(0, 0, 255, 255))
        draw.rectangle((275, 215, 295, 235), fill=(255, 255, 0, 255))

        composition = fit_without_cropping(source, (1132, 2264))
        mockup = app.fit_mockup_canvas(Image.new("RGBA", (300, 600), (20, 40, 60, 255)))
        self.assertEqual(composition.size, (1132, 2264))
        self.assertEqual(mockup.size, (1575, 3150))
        self.assertEqual(composition.getpixel((566, 343)), (255, 0, 0, 255))
        self.assertEqual(composition.getpixel((566, 1921)), (0, 255, 0, 255))
        self.assertEqual(composition.getpixel((57, 1132)), (0, 0, 255, 255))
        self.assertEqual(composition.getpixel((1075, 1132)), (255, 255, 0, 255))
        self.assertEqual(composition.getpixel((566, 1))[3], 255)

    def test_customer_subject_validation_allows_top_art_but_excludes_camera_module(self):
        image = Image.new("RGBA", (100, 200), (0, 0, 0, 0))
        ImageDraw.Draw(image).rectangle((42, 125, 57, 150), fill=(220, 30, 40, 255))
        mask, bounds, coverage = segment_customer_subject(image)
        self.assertEqual(bounds, (42, 125, 58, 151))
        self.assertGreater(coverage, 0)
        self.assertEqual(mask.getbbox(), bounds)

        with tempfile.TemporaryDirectory() as directory:
            safe_path = Path(directory) / "safe.png"
            camera_path = Path(directory) / "camera.json"
            Image.fromarray(np.full((2264, 1132), 255, dtype=np.uint8)).save(safe_path)
            camera_path.write_text(json.dumps({
                "canvas_size_px": [1132, 2264],
                "shape": "rounded_rectangle",
                "bounds_px": [440, 50, 700, 410],
                "radius_px": 50,
                "production_ready": True,
                "measurement_status": "test_fixture",
            }), encoding="utf-8")
            with patch("workbench_core.PRINTABLE_AREA_MASK", safe_path), \
                 patch("workbench_core.CAMERA_EXCLUSION_MASK", camera_path):
                passed, details, _ = validate_customer_image(image, safe_path)
                self.assertTrue(passed, details)
                self.assertTrue(details["within_size_cap"])

                # Top artwork outside the camera module is allowed.
                top_logo = Image.new("RGBA", (100, 200), (0, 0, 0, 0))
                ImageDraw.Draw(top_logo).rectangle((75, 5, 90, 30), fill=(220, 30, 40, 255))
                passed, details, _ = validate_customer_image(top_logo, safe_path)
                self.assertTrue(passed, details)

                # Artwork inside the yellow rounded-rectangle keep-out is rejected.
                camera_art = Image.new("RGBA", (100, 200), (0, 0, 0, 0))
                ImageDraw.Draw(camera_art).rectangle((42, 5, 57, 30), fill=(220, 30, 40, 255))
                passed, details, _ = validate_customer_image(camera_art, safe_path)
                self.assertFalse(passed)
                self.assertGreater(details["camera_overlap_pixels"], 0)

    def test_template_overlay_shows_estimated_print_and_subject_safe_areas(self):
        overlay = app.build_template_overlay()
        self.assertEqual(overlay.size, (app.PRINT_WIDTH, app.PRINT_HEIGHT))
        self.assertGreater(overlay.getpixel((app.PRINT_WIDTH // 2, app.PRINT_HEIGHT // 2))[3], 0)
        self.assertEqual(overlay.getpixel((0, 0))[3], 0)
        metadata = app.load_json(
            app.APP_ROOT / "assets" / "templates" / "printable_area_metadata.json",
            {},
        )
        self.assertEqual(metadata["canvas_size_px"], [1132, 2264])
        self.assertEqual(metadata["measurement_status"], "estimated_from_vendor_reference_image")

    def test_print_canvas_scales_subject_to_80_percent_and_never_extends_subject_at_edges(self):
        source = Image.new("RGBA", (300, 600), (245, 245, 245, 255))
        ImageDraw.Draw(source).rectangle((80, 180, 220, 420), fill=(230, 20, 40, 255))
        subject_mask = Image.new("L", source.size, 0)
        ImageDraw.Draw(subject_mask).rectangle((80, 180, 220, 420), fill=255)
        artwork = app.Artwork("id", "title", "prompt", "profile", "model", "template", "style", [], "满版", "now", "")

        with patch("workbench_core._artwork_subject_mask", return_value=subject_mask):
            output = app.fit_print_canvas(source, artwork)
        pixels = np.asarray(output)
        subject = (pixels[:, :, 0] > 200) & (pixels[:, :, 1] < 80)
        ys, xs = np.where(subject)

        self.assertEqual(output.size, (app.PRINT_WIDTH, app.PRINT_HEIGHT))
        self.assertGreaterEqual(xs.min(), round(app.PRINT_WIDTH * 0.30))
        self.assertLessEqual(xs.max(), round(app.PRINT_WIDTH * 0.70))
        self.assertGreaterEqual(ys.min(), round(app.PRINT_HEIGHT * 0.30))
        self.assertLessEqual(ys.max(), round(app.PRINT_HEIGHT * 0.70))
        self.assertTrue(np.allclose(output.getpixel((0, 0)), (245, 245, 245, 255), atol=2))
        self.assertTrue(np.allclose(output.getpixel((app.PRINT_WIDTH - 1, app.PRINT_HEIGHT - 1)), (245, 245, 245, 255), atol=2))
        self.assertFalse(np.any(subject[:, :round(app.PRINT_WIDTH * 0.08)]))
        self.assertFalse(np.any(subject[:, -round(app.PRINT_WIDTH * 0.08):]))
        self.assertTrue(np.all(pixels[:, :, 3] == 255))

        portrait_source = Image.new("RGBA", (300, 450), (245, 245, 245, 255))
        ImageDraw.Draw(portrait_source).rectangle((80, 150, 220, 300), fill=(230, 20, 40, 255))
        portrait_mask = Image.new("L", portrait_source.size, 0)
        ImageDraw.Draw(portrait_mask).rectangle((80, 150, 220, 300), fill=255)
        with patch("workbench_core._artwork_subject_mask", return_value=portrait_mask):
            portrait_output = app.fit_print_canvas(portrait_source, artwork)
        portrait_pixels = np.asarray(portrait_output)
        portrait_subject = (portrait_pixels[:, :, 0] > 200) & (portrait_pixels[:, :, 1] < 80)
        portrait_ys, portrait_xs = np.where(portrait_subject)
        self.assertTrue(np.any(portrait_subject))
        self.assertTrue(np.all(portrait_pixels[:, :, 3] == 255))
        self.assertGreaterEqual(portrait_xs.min(), round(app.PRINT_WIDTH * 0.30))
        self.assertLessEqual(portrait_xs.max(), round(app.PRINT_WIDTH * 0.70))
        self.assertGreaterEqual(portrait_ys.min(), round(app.PRINT_HEIGHT * 0.30))
        self.assertLessEqual(portrait_ys.max(), round(app.PRINT_HEIGHT * 0.70))

    def test_background_fill_never_repeats_subjects_touching_source_edges(self):
        source = Image.new("RGBA", (300, 600), (30, 75, 110, 255))
        draw = ImageDraw.Draw(source)
        draw.rectangle((0, 220, 54, 300), fill=(235, 20, 30, 255))
        draw.rectangle((246, 260, 299, 340), fill=(245, 205, 20, 255))
        subject_mask = Image.new("L", source.size, 0)
        ImageDraw.Draw(subject_mask).rectangle((0, 220, 54, 300), fill=255)
        ImageDraw.Draw(subject_mask).rectangle((246, 260, 299, 340), fill=255)
        artwork = app.Artwork("id", "title", "prompt", "profile", "model", "template", "style", [], "满版", "now", "")

        with patch("workbench_core._artwork_subject_mask", return_value=subject_mask):
            output = app.fit_print_canvas(source, artwork)

        pixels = np.asarray(output)
        red = (pixels[:, :, 0] > 180) & (pixels[:, :, 1] < 75)
        yellow = (pixels[:, :, 0] > 180) & (pixels[:, :, 1] > 140) & (pixels[:, :, 2] < 75)
        self.assertFalse(np.any(red[:, :150]), "red edge subject leaked into left fill")
        self.assertFalse(np.any(yellow[:, -150:]), "yellow edge subject leaked into right fill")
        self.assertGreater(np.count_nonzero(red[:, 160:400]), 0, "original red subject was not preserved")
        self.assertGreater(np.count_nonzero(yellow[:, -400:-160]), 0, "original yellow subject was not preserved")

    def test_segmentation_fallback_uses_low_detail_fill_without_repeated_subjects(self):
        source = Image.new("RGB", (240, 480), (30, 90, 150))
        ImageDraw.Draw(source).rectangle((0, 190, 36, 280), fill=(255, 0, 0))
        artwork = app.Artwork("id", "title", "prompt", "profile", "model", "template", "style", [], "满版", "now", "")

        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "artwork.png"
            source.save(image_path)
            artwork.image_path = str(image_path)
            with patch("workbench_core.segment_customer_subject", side_effect=RuntimeError("Numba cache is unavailable")) as segment:
                output = app.fit_print_canvas(source, artwork)
            segment.assert_called_once()

        pixels = np.asarray(output)
        crisp_red = (pixels[:, :, 0] > 220) & (pixels[:, :, 1] < 40)
        self.assertFalse(np.any(crisp_red[:, :150]), "fallback duplicated a crisp subject on the left")
        self.assertGreater(np.count_nonzero(crisp_red), 0, "fallback should retain the original input image once")

    def test_background_plate_removes_all_masked_subject_pixels_before_extension(self):
        source = Image.new("RGBA", (240, 480), (35, 90, 145, 255))
        ImageDraw.Draw(source).rectangle((0, 190, 54, 280), fill=(255, 0, 0, 255))
        mask = Image.new("L", source.size, 0)
        ImageDraw.Draw(mask).rectangle((0, 190, 54, 280), fill=255)

        background = _make_background_plate(source, mask)
        pixels = np.asarray(background)
        crisp_red = (pixels[:, :, 0] > 220) & (pixels[:, :, 1] < 40)
        self.assertEqual(background.size, source.size)
        self.assertFalse(np.any(crisp_red), "inpainted background still contains masked subject pixels")
        self.assertTrue(np.all(pixels[:, :, 3] == 255))

    def test_transparent_artwork_keeps_empty_background_transparent_after_fit(self):
        source = Image.new("RGBA", (240, 480), (0, 0, 0, 0))
        ImageDraw.Draw(source).ellipse((80, 170, 160, 300), fill=(30, 150, 70, 255))
        mask = source.getchannel("A")
        artwork = app.Artwork("id", "title", "prompt", "profile", "model", "template", "style", [], "满版", "now", "")

        with patch("workbench_core._artwork_subject_mask", return_value=mask):
            output = app.fit_print_canvas(source, artwork)

        alpha = np.asarray(output.getchannel("A"))
        self.assertEqual(alpha.min(), 0)
        self.assertEqual(alpha.max(), 255)
        self.assertGreater(np.count_nonzero(alpha), 0)

    def test_scene_mapping_preserves_unaffected_logo_region(self):
        scenes = app.ensure_scenes()
        calibration = app.load_calibrations()[0]
        production = Image.new("RGBA", (app.PRINT_WIDTH, app.PRINT_HEIGHT), (230, 20, 90, 255))
        artwork = app.fit_mockup_canvas(production)
        output = app.render_scene(scenes[0], artwork, calibration)
        with Image.open(scenes[0]) as source_image:
            source = source_image.convert("RGB")
        self.assertEqual(output.size, (1000, 1000))
        self.assertIsNone(ImageChops.difference(source.crop((740, 30, 980, 240)), output.crop((740, 30, 980, 240))).getbbox())

    def test_all_eight_scene_mappings_render(self):
        production = Image.new("RGBA", (app.PRINT_WIDTH, app.PRINT_HEIGHT), (180, 45, 120, 255))
        artwork = app.fit_mockup_canvas(production)
        scenes = app.ensure_scenes()
        calibrations = app.load_calibrations()
        outputs = [app.render_scene(path, artwork, calibrations[index]) for index, path in enumerate(scenes)]
        self.assertEqual([image.size for image in outputs], [(1000, 1000)] * 8)

    def test_scenes_five_through_eight_restore_psd_camera_details(self):
        camera_layers = {5: 8, 6: 7, 7: 11, 8: 6}
        production = Image.new("RGBA", (app.PRINT_WIDTH, app.PRINT_HEIGHT), (40, 170, 220, 255))
        artwork = app.fit_mockup_canvas(production)
        scenes = app.ensure_scenes()
        calibrations = app.load_calibrations()

        for scene_index, camera_layer_index in camera_layers.items():
            with self.subTest(scene=scene_index):
                calibration = calibrations[scene_index - 1]
                foreground_layers = calibration["foreground_layers"]
                foreground_indices = [layer["layer_index"] for layer in foreground_layers]
                self.assertIn(camera_layer_index, foreground_indices)

                camera_layer = next(
                    layer for layer in foreground_layers
                    if layer["layer_index"] == camera_layer_index
                )
                with Image.open(app.APP_ROOT / camera_layer["path"]) as layer_image:
                    camera_pixels = np.asarray(layer_image.convert("RGBA"))
                untouched_by_later_layers = np.ones(camera_pixels.shape[:2], dtype=bool)
                for foreground in foreground_layers:
                    if foreground["layer_index"] <= camera_layer_index:
                        continue
                    with Image.open(app.APP_ROOT / foreground["path"]) as later_image:
                        later_alpha = np.asarray(later_image.convert("RGBA"))[:, :, 3]
                    untouched_by_later_layers &= later_alpha == 0

                opaque_camera_pixels = (camera_pixels[:, :, 3] == 255) & untouched_by_later_layers
                self.assertGreater(np.count_nonzero(opaque_camera_pixels), 0)
                output = app.render_scene(scenes[scene_index - 1], artwork, calibration)
                y, x = np.argwhere(opaque_camera_pixels)[0]
                np.testing.assert_array_equal(
                    np.asarray(output)[y, x],
                    camera_pixels[y, x, :3],
                )

    def test_psd_foreground_hand_layer_overlays_new_art_instead_of_revealing_old_base(self):
        scenes = app.ensure_scenes()
        calibration = app.load_calibrations()[1]
        output = app.render_scene(
            scenes[1],
            app.fit_mockup_canvas(Image.new("RGBA", (app.PRINT_WIDTH, app.PRINT_HEIGHT), (40, 170, 220, 255))),
            calibration,
        )
        foreground = next(layer for layer in calibration["foreground_layers"] if layer["layer_index"] == 6)
        with Image.open(app.APP_ROOT / foreground["path"]) as layer_image:
            layer_pixels = np.asarray(layer_image.convert("RGBA"))
        alpha = layer_pixels[:, :, 3] > 250
        with Image.open(app.APP_ROOT / calibration["print_mask"]) as mask_image:
            alpha &= np.asarray(mask_image.convert("L")) > 250
        y, x = np.argwhere(alpha)[len(np.argwhere(alpha)) // 2]
        expected = layer_pixels[y, x, :3]
        actual = np.asarray(output)[y, x]
        np.testing.assert_allclose(actual, expected, atol=2)

    def test_scene_seven_uses_visible_finger_layer_outside_the_case_mask(self):
        scenes = app.ensure_scenes()
        calibration = app.load_calibrations()[6]
        foreground = next(
            layer for layer in calibration["foreground_layers"] if layer["layer_index"] == 8
        )
        with Image.open(app.APP_ROOT / foreground["path"]) as layer_image:
            layer_pixels = np.asarray(layer_image.convert("RGBA"))
        with Image.open(app.APP_ROOT / calibration["print_mask"]) as mask_image:
            face_mask = np.asarray(mask_image.convert("L")) > 250
        visible_finger_pixels = (layer_pixels[:, :, 3] > 250) & ~face_mask
        self.assertGreater(np.count_nonzero(visible_finger_pixels), 1000)

        production = Image.new("RGBA", (app.PRINT_WIDTH, app.PRINT_HEIGHT), (40, 170, 220, 255))
        output = app.render_scene(scenes[6], app.fit_mockup_canvas(production), calibration)
        y, x = np.argwhere(visible_finger_pixels)[len(np.argwhere(visible_finger_pixels)) // 2]
        np.testing.assert_allclose(np.asarray(output)[y, x], layer_pixels[y, x, :3], atol=2)

    def test_project_json_is_written_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "project.json"
            app.save_json(path, {"prompt": "天眼阶梯", "dpi": 500})
            self.assertEqual(app.load_json(path, {}), {"prompt": "天眼阶梯", "dpi": 500})


if __name__ == "__main__":
    unittest.main()
