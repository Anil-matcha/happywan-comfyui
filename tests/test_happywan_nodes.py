import os
import sys
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    import numpy as np

    class _TorchTestStub:
        """Minimal test-only stand-in; tests mock tensor processing itself."""

        @staticmethod
        def zeros(*shape):
            return np.zeros(shape, dtype=np.float32)

        @staticmethod
        def from_numpy(array):
            return array

    torch = _TorchTestStub()
    sys.modules["torch"] = torch

from happywan_nodes import (
    HappyWanExtend,
    HappyWanImageToVideo,
    HappyWanReferenceToVideo,
    HappyWanTextToVideo,
    HappyWanVideoEdit,
    HappyHorse11ImageToVideo,
    HappyHorse11ReferenceToVideo,
    HappyHorse11TextToVideo,
    HappyHorse11VideoEdit,
    NODE_CLASS_MAPPINGS,
    Wan3ImageToVideo,
    Wan3ReferenceToVideo,
    Wan3TextToVideo,
    _load_api_key,
    _split_values,
    _submit,
)
from happywan_video_saver import HappyWanVideoSaver, _safe_subfolder


class HappyWanNodeContractTests(unittest.TestCase):
    def test_registered_nodes(self):
        self.assertEqual(
            set(NODE_CLASS_MAPPINGS),
            {
                "HappyWanApiKey",
                "HappyWanTextToVideo",
                "HappyWanImageToVideo",
                "HappyWanReferenceToVideo",
                "HappyWanVideoEdit",
                "HappyWanExtend",
                "Wan3TextToVideo",
                "Wan3ImageToVideo",
                "Wan3ReferenceToVideo",
                "HappyHorse11TextToVideo",
                "HappyHorse11ImageToVideo",
                "HappyHorse11ReferenceToVideo",
                "HappyHorse11VideoEdit",
            },
        )

    def _run_patched(self, fn):
        with patch("happywan_nodes._first_frame", return_value=torch.zeros(1, 2, 2, 3)), \
                patch("happywan_nodes._poll", return_value={"outputs": ["https://video.test/hw.mp4"]}), \
                patch("happywan_nodes._submit", return_value="hw-request") as submit:
            fn()
        return submit.call_args.args[1], submit.call_args.args[2]

    def test_happywan_t2v_standard_and_prime(self):
        endpoint, payload = self._run_patched(lambda: HappyWanTextToVideo().run("a fox", "720p", "16:9", 45, True, "standard", api_key="key"))
        self.assertEqual(endpoint, "happywan-text-to-video")
        self.assertEqual(payload, {"prompt": "a fox", "resolution": "720p", "audio": True, "aspect_ratio": "16:9", "duration": 45})
        endpoint, payload = self._run_patched(lambda: HappyWanTextToVideo().run("a fox", "480p", "21:9", -1, False, "prime", api_key="key"))
        self.assertEqual(endpoint, "happywan-prime-text-to-video")
        self.assertEqual(payload["duration"], -1)
        self.assertFalse(payload["audio"])
        endpoint, _ = self._run_patched(lambda: HappyWanTextToVideo().run("a fox", "720p", "16:9", 5, True, "spicy", api_key="key"))
        self.assertEqual(endpoint, "happywan-spicy-text-to-video")
        endpoint, _ = self._run_patched(lambda: HappyWanTextToVideo().run("a fox", "720p", "16:9", 5, True, "prime_spicy", api_key="key"))
        self.assertEqual(endpoint, "happywan-prime-spicy-text-to-video")
        with self.assertRaises(ValueError):
            HappyWanTextToVideo().run("a fox", "720p", "16:9", 1, True, "standard", api_key="key")
        req = HappyWanTextToVideo.INPUT_TYPES()["required"]
        self.assertEqual(req["duration"][1]["max"], 45)
        self.assertIn("adaptive", req["aspect_ratio"][0])
        self.assertEqual(req["resolution"][0], ["480p", "720p", "1080p"])

    def test_happywan_i2v_uses_image_url_and_last_image(self):
        endpoint, payload = self._run_patched(lambda: HappyWanImageToVideo().run(
            "", "720p", "adaptive", 5, True, "prime", api_key="key",
            image_url="https://img.test/a.jpg", last_image_url="https://img.test/b.jpg"))
        self.assertEqual(endpoint, "happywan-prime-image-to-video")
        self.assertEqual(payload["image_url"], "https://img.test/a.jpg")
        self.assertEqual(payload["last_image"], "https://img.test/b.jpg")
        self.assertNotIn("images_list", payload)
        self.assertNotIn("prompt", payload)

    def test_happywan_reference_limits_and_lists(self):
        imgs = "\n".join(f"https://img.test/{i}.jpg" for i in range(10))
        endpoint, payload = self._run_patched(lambda: HappyWanReferenceToVideo().run(
            "Image1 meets Video1", "720p", "adaptive", 10, True, "standard", api_key="key",
            reference_image_urls=imgs, reference_videos="https://v.test/1.mp4", reference_audios="https://a.test/1.mp3"))
        self.assertEqual(endpoint, "happywan-reference-to-video")
        self.assertEqual(len(payload["images_list"]), 10)
        self.assertEqual(payload["videos_list"], ["https://v.test/1.mp4"])
        self.assertEqual(payload["audios_list"], ["https://a.test/1.mp3"])
        with self.assertRaises(ValueError):
            HappyWanReferenceToVideo().run("x", "720p", "adaptive", 10, True, "standard", api_key="key", reference_image_urls=imgs + "\nhttps://img.test/11.jpg")
        with self.assertRaises(ValueError):
            HappyWanReferenceToVideo().run("x", "720p", "adaptive", 10, True, "standard", api_key="key")
        optional = HappyWanReferenceToVideo.INPUT_TYPES()["optional"]
        self.assertIn("image_10", optional)
        self.assertNotIn("image_11", optional)

    def test_happywan_edit_and_extend(self):
        endpoint, payload = self._run_patched(lambda: HappyWanVideoEdit().run(
            "make it night", "https://v.test/s.mp4", "1080p", True, "prime", api_key="key"))
        self.assertEqual(endpoint, "happywan-prime-video-edit")
        self.assertEqual(payload, {"prompt": "make it night", "video_url": "https://v.test/s.mp4", "resolution": "1080p", "audio": True})
        endpoint, payload = self._run_patched(lambda: HappyWanExtend().run(
            "", "https://v.test/s.mp4", "720p", 8, True, "standard", api_key="key"))
        self.assertEqual(endpoint, "happywan-extend")
        self.assertEqual(payload["duration"], 8)
        self.assertNotIn("prompt", payload)
        self.assertNotIn("aspect_ratio", payload)

    @patch("happywan_nodes._first_frame", return_value=torch.zeros(1, 2, 2, 3))
    @patch("happywan_nodes._poll", return_value={"outputs": ["https://video.test/wan.mp4"]})
    @patch("happywan_nodes._submit", return_value="wan-request")
    def test_wan_t2v_endpoint_and_payload(self, submit, _poll, _frame):
        result = Wan3TextToVideo().run(
            "A red kite over the sea", "1080p", "16:9", 8, True, False, 23, api_key="k"
        )
        self.assertEqual(result[0], "https://video.test/wan.mp4")
        key, endpoint, payload = submit.call_args.args
        self.assertEqual(key, "k")
        self.assertEqual(endpoint, "wan3.0-text-to-video")
        self.assertEqual(payload["prompt"], "A red kite over the sea")
        self.assertEqual(payload["duration"], 8)
        self.assertEqual(payload["seed"], 23)
        self.assertTrue(payload["thinking_mode"])
        self.assertFalse(payload["enable_audio"])

    @patch("happywan_nodes._first_frame", return_value=torch.zeros(1, 2, 2, 3))
    @patch("happywan_nodes._poll", return_value={"output": {"video": {"url": "https://video.test/horse.mp4"}}})
    @patch("happywan_nodes._submit", return_value="horse-request")
    def test_happyhorse_t2v_uses_model_route_and_fields(self, submit, _poll, _frame):
        result = HappyHorse11TextToVideo().run(
            "A horse runs through a meadow", "720p", "9:16", 7, api_key="k"
        )
        self.assertEqual(result[0], "https://video.test/horse.mp4")
        _key, endpoint, payload = submit.call_args.args
        self.assertEqual(endpoint, "happy-horse-1.1-text-to-video")
        self.assertEqual(payload["duration"], 7)
        self.assertEqual(payload["aspect_ratio"], "9:16")

    @patch("happywan_nodes._upload_image", return_value="https://upload.test/frame.jpg")
    @patch("happywan_nodes._first_frame", return_value=torch.zeros(1, 2, 2, 3))
    @patch("happywan_nodes._poll", return_value={"outputs": ["https://video.test/i2v.mp4"]})
    @patch("happywan_nodes._submit", return_value="i2v-request")
    def test_wan_i2v_uploads_frame_and_optional_end_frame(self, submit, _poll, _frame, upload):
        image = torch.zeros(1, 2, 2, 3)
        Wan3ImageToVideo().run(
            "Push in slowly", "720p", "adaptive", 5, False, True, -1,
            api_key="k", image=image, last_image=image,
        )
        self.assertEqual(upload.call_count, 2)
        _key, endpoint, payload = submit.call_args.args
        self.assertEqual(endpoint, "wan3.0-image-to-video")
        self.assertEqual(payload["image_url"], "https://upload.test/frame.jpg")
        self.assertEqual(payload["last_image"], "https://upload.test/frame.jpg")
        self.assertNotIn("seed", payload)

    @patch("happywan_nodes._upload_image", return_value="https://upload.test/ref.jpg")
    @patch("happywan_nodes._first_frame", return_value=torch.zeros(1, 2, 2, 3))
    @patch("happywan_nodes._poll", return_value={"outputs": ["https://video.test/ref.mp4"]})
    @patch("happywan_nodes._submit", return_value="ref-request")
    def test_happyhorse_reference_builds_reference_payload(self, submit, _poll, _frame, _upload):
        HappyHorse11ReferenceToVideo().run(
            "Keep the subject consistent", "1080p", "16:9", 5,
            api_key="k", image_1=torch.zeros(1, 2, 2, 3),
        )
        _key, endpoint, payload = submit.call_args.args
        self.assertEqual(endpoint, "happy-horse-1.1-reference-to-video")
        self.assertEqual(payload["images_list"], ["https://upload.test/ref.jpg"])

    @patch("happywan_nodes._upload_image", return_value="https://upload.test/source.jpg")
    @patch("happywan_nodes._first_frame", return_value=torch.zeros(1, 2, 2, 3))
    @patch("happywan_nodes._poll", return_value={"outputs": ["https://video.test/horse-i2v.mp4"]})
    @patch("happywan_nodes._submit", return_value="horse-i2v-request")
    def test_happyhorse_image_to_video_uses_single_uploaded_image(self, submit, _poll, _frame, _upload):
        HappyHorse11ImageToVideo().run(
            "Move gently", "720p", "16:9", 5,
            api_key="k", image=torch.zeros(1, 2, 2, 3),
        )
        _key, endpoint, payload = submit.call_args.args
        self.assertEqual(endpoint, "happy-horse-1.1-image-to-video")
        self.assertEqual(payload["images_list"], ["https://upload.test/source.jpg"])

    @patch("happywan_nodes._upload_image", return_value="https://upload.test/image.jpg")
    @patch("happywan_nodes._first_frame", return_value=torch.zeros(1, 2, 2, 3))
    @patch("happywan_nodes._poll", return_value={"outputs": ["https://video.test/edit.mp4"]})
    @patch("happywan_nodes._submit", return_value="edit-request")
    def test_happyhorse_edit_route_and_optional_refs(self, submit, _poll, _frame, _upload):
        HappyHorse11VideoEdit().run(
            "Replace the background", "https://video.test/source.mp4", "1080p", "origin", 42,
            api_key="k", image_1=torch.zeros(1, 2, 2, 3),
        )
        _key, endpoint, payload = submit.call_args.args
        self.assertEqual(endpoint, "happy-horse-1.1-video-edit")
        self.assertEqual(payload["video_url"], "https://video.test/source.mp4")
        self.assertEqual(payload["audio_setting"], "origin")
        self.assertEqual(payload["seed"], 42)
        self.assertEqual(payload["images_list"], ["https://upload.test/image.jpg"])

    @patch("happywan_nodes._upload_image", return_value="https://upload.test/ref.jpg")
    @patch("happywan_nodes._first_frame", return_value=torch.zeros(1, 2, 2, 3))
    @patch("happywan_nodes._poll", return_value={"outputs": ["https://video.test/wan-ref.mp4"]})
    @patch("happywan_nodes._submit", return_value="wan-ref-request")
    def test_wan_reference_keeps_multiple_reference_types(self, submit, _poll, _frame, _upload):
        Wan3ReferenceToVideo().run(
            "Follow the references", "720p", "16:9", 5, False, True, -1,
            api_key="k", image_1=torch.zeros(1, 2, 2, 3),
            reference_videos="https://media.test/clip.mp4",
            reference_audios="https://media.test/voice.wav",
        )
        _key, endpoint, payload = submit.call_args.args
        self.assertEqual(endpoint, "wan3.0-reference-to-video")
        self.assertEqual(payload["images_list"], ["https://upload.test/ref.jpg"])
        self.assertEqual(payload["videos_list"], ["https://media.test/clip.mp4"])
        self.assertEqual(payload["audios_list"], ["https://media.test/voice.wav"])

    def test_media_parser_and_key_error(self):
        self.assertEqual(_split_values("https://a.test/1.jpg\nhttps://b.test/2.jpg", 2), [
            "https://a.test/1.jpg", "https://b.test/2.jpg"
        ])
        with self.assertRaisesRegex(ValueError, "maximum of 1"):
            _split_values("a,b", 1)
        with patch.dict("os.environ", {}, clear=True):
            with patch("happywan_nodes.os.path.isfile", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "No MuAPI key"):
                    _load_api_key("")

    @patch("happywan_nodes.requests.post")
    def test_submit_uses_muapi_auth_and_extracts_request_id(self, post):
        response = unittest.mock.Mock(status_code=200, ok=True)
        response.json.return_value = {"request_id": "task-123"}
        post.return_value = response

        request_id = _submit("test-key", "wan3.0-text-to-video", {"prompt": "A test"})

        self.assertEqual(request_id, "task-123")
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://api.muapi.ai/api/v1/wan3.0-text-to-video")
        self.assertEqual(kwargs["headers"]["x-api-key"], "test-key")
        self.assertEqual(kwargs["json"], {"prompt": "A test"})


class HappyWanSaverTests(unittest.TestCase):
    def test_saver_is_registered(self):
        from happywan_video_saver import NODE_CLASS_MAPPINGS

        self.assertEqual(NODE_CLASS_MAPPINGS["HappyWanVideoSaver"], HappyWanVideoSaver)

    def test_subfolder_cannot_escape_output_directory(self):
        self.assertEqual(_safe_subfolder("renders/day1"), os.path.join("renders", "day1"))
        with self.assertRaisesRegex(ValueError, "stay inside"):
            _safe_subfolder("../outside")


if __name__ == "__main__":
    unittest.main()
