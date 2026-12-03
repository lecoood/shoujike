import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops

import app


class PrintWorkflowTests(unittest.TestCase):
    def test_image_prompt_protects_camera_crop_zone_and_honors_explicit_upper_placement(self):
        default_prompt = app.build_image_prompt("一只白色猫咪", "平面插画", "满版")
        self.assertIn("顶部 35% 的主体安全区", default_prompt)
        self.assertIn("画布高度约 60%–75% 处", default_prompt)
        self.assertIn("背景与纹理仍可铺满画布", default_prompt)
        self.assertIn("若原始描述明确要求主体位于上方，则优先遵循", default_prompt)

        explicit_prompt = app.build_image_prompt("主体明确放在画面上方", "平面插画", "局部构图")
        self.assertTrue(explicit_prompt.startswith("主体明确放在画面上方\n"))
        self.assertIn("主体位于上方", explicit_prompt)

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
