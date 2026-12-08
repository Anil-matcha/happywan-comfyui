"""ComfyUI nodes for HappyWan, Wan 3.0 and HappyHorse 1.1 through MuAPI."""

import io
import json
import mimetypes
import os
import pathlib
import tempfile
import time

import numpy as np
import requests
import torch
from PIL import Image


BASE_URL = os.getenv(
    "HAPPYWAN_API_BASE_URL",
    os.getenv("MUAPI_BASE_URL", "https://api.muapi.ai/api/v1"),
).rstrip("/")
POLL_INTERVAL = 5
MAX_WAIT = 1800
_NONE_CHOICE = "(none)"

VIDEO_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v")
AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus")
_WAN_RESOLUTIONS = ["480p", "720p", "1080p"]
_WAN_RATIOS = ["adaptive", "16:9", "9:16", "1:1", "4:3", "3:4"]
_HH_RESOLUTIONS = ["720p", "1080p"]
_HH_RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:4"]
_AUDIO_SETTINGS = ["auto", "origin"]
_HW_RESOLUTIONS = ["480p", "720p", "1080p"]
_HW_RATIOS = ["adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"]
_HW_TIERS = ["standard", "prime", "spicy", "prime_spicy"]
HAPPYWAN_MAX_IMAGES = 10
HAPPYWAN_MAX_VIDEOS = 5
HAPPYWAN_MAX_AUDIOS = 5
HAPPYWAN_MIN_DURATION = 2
HAPPYWAN_MAX_DURATION = 45


def _input_directory():
    try:
        import folder_paths

        return folder_paths.get_input_directory()
    except Exception:
        return None


def _list_input_files(extensions):
    input_dir = _input_directory()
    if not input_dir or not os.path.isdir(input_dir):
        return [_NONE_CHOICE]
    try:
        names = [
            name
            for name in os.listdir(input_dir)
            if os.path.isfile(os.path.join(input_dir, name))
            and name.lower().endswith(extensions)
        ]
    except OSError:
        return [_NONE_CHOICE]
    return [_NONE_CHOICE] + sorted(names)


def _load_api_key(api_key_input=""):
    """Resolve an API key from the node, environment, or MuAPI CLI config."""
    if api_key_input and str(api_key_input).strip():
        return str(api_key_input).strip()

    for env_name in ("MUAPI_API_KEY", "HAPPYWAN_API_KEY", "MUAPI_KEY"):
        value = os.getenv(env_name, "").strip()
        if value:
            return value

    config_path = os.path.expanduser("~/.muapi/config.json")
    if os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as handle:
                config = json.load(handle)
            value = config.get("api_key") or config.get("MUAPI_API_KEY") or ""
            if str(value).strip():
                return str(value).strip()
        except (OSError, ValueError, TypeError):
            pass

    raise RuntimeError(
        "No MuAPI key found. Connect the HappyWan API Key node, set MUAPI_API_KEY, "
        "or set HAPPYWAN_API_KEY. Get a key at muapi.ai/access-keys."
    )


def _api_url(endpoint):
    return f"{BASE_URL.rstrip('/')}/{endpoint.lstrip('/')}"


def _check_response(response):
    if response.status_code == 401:
        raise RuntimeError("MuAPI authentication failed. Check the API key.")
    if response.status_code == 402:
        raise RuntimeError("MuAPI rejected the request because the account lacks credits.")
    if response.status_code == 429:
        raise RuntimeError("MuAPI rate limit reached. Retry the workflow later.")
    if response.ok:
        return
    try:
        detail = response.json()
    except ValueError:
        detail = response.text[:500]
    raise RuntimeError(f"MuAPI HTTP {response.status_code}: {detail}")


def _submit(api_key, endpoint, payload):
    try:
        response = requests.post(
            _api_url(endpoint),
            headers={"x-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
            timeout=120,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not submit the MuAPI request: {exc}") from exc

    _check_response(response)
    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError("MuAPI returned a non-JSON submission response.") from exc

    request_id = data.get("request_id") or data.get("id")
    if not request_id:
        raise RuntimeError(f"MuAPI submission did not include request_id: {data}")
    return str(request_id)


def _poll(api_key, request_id):
    deadline = time.monotonic() + MAX_WAIT
    while time.monotonic() < deadline:
        try:
            response = requests.get(
                _api_url(f"predictions/{request_id}/result"),
                headers={"x-api-key": api_key},
                timeout=60,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Could not poll MuAPI request {request_id}: {exc}") from exc

        _check_response(response)
        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError("MuAPI returned a non-JSON polling response.") from exc

        status = str(data.get("status", "")).strip().lower()
        print(f"[HappyWan] {status or 'unknown'} — {request_id}")
        if status in {"completed", "complete", "succeeded", "success", "done"}:
            return data
        if status in {"failed", "failure", "error", "cancelled", "canceled"}:
            error = data.get("error") or data.get("message") or data
            raise RuntimeError(f"HappyWan generation failed: {error}")
        time.sleep(POLL_INTERVAL)

    raise RuntimeError(f"Timed out waiting for HappyWan request {request_id}.")


def _output_value(value):
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, dict):
        for key in ("url", "video_url", "image_url", "file_url", "output", "video", "file"):
            found = _output_value(value.get(key))
            if found:
                return found
        for nested in value.values():
            found = _output_value(nested)
            if found:
                return found
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _output_value(item)
            if found:
                return found
    return None


def _output_url(result):
    for key in ("outputs", "output", "video_url", "url", "file_url"):
        found = _output_value(result.get(key))
        if found:
            return found
    raise RuntimeError(f"MuAPI result did not contain an output URL: {result}")


def _download_image(url):
    try:
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        image = Image.open(io.BytesIO(response.content)).convert("RGB")
        array = np.asarray(image).astype(np.float32) / 255.0
        return torch.from_numpy(array).unsqueeze(0)
    except (OSError, ValueError, requests.RequestException) as exc:
        raise RuntimeError(f"Could not download image output: {exc}") from exc


def _first_frame(video_url):
    """Download a generated video and return its first frame as a ComfyUI IMAGE."""
    temp_path = None
    try:
        import cv2

        response = requests.get(video_url, timeout=180, stream=True)
        response.raise_for_status()
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
            temp_path = handle.name
            for chunk in response.iter_content(1024 * 32):
                if chunk:
                    handle.write(chunk)

        capture = cv2.VideoCapture(temp_path)
        ok, frame = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError("the downloaded video had no readable first frame")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return torch.from_numpy(rgb).unsqueeze(0)
    except Exception as exc:
        print(f"[HappyWan] Could not decode first frame: {exc}")
        return torch.zeros(1, 64, 64, 3)
    finally:
        if temp_path:
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _image_bytes(image_tensor):
    if image_tensor is None:
        raise ValueError("An image input is required.")
    tensor = image_tensor.detach() if hasattr(image_tensor, "detach") else image_tensor
    if getattr(tensor, "dim", lambda: 0)() == 4:
        tensor = tensor[0]
    array = tensor.cpu().numpy() if hasattr(tensor, "cpu") else np.asarray(tensor)
    if array.ndim != 3:
        raise ValueError("Expected a ComfyUI IMAGE tensor with shape [H, W, C].")
    array = array.astype(np.float32)
    if array.size and float(np.max(array)) > 1.0:
        array /= 255.0
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.shape[-1] < 3:
        raise ValueError("The image input must have at least one color channel.")
    array = np.clip(array[..., :3], 0.0, 1.0)
    buffer = io.BytesIO()
    Image.fromarray((array * 255.0).round().astype(np.uint8), "RGB").save(
        buffer, format="JPEG", quality=95
    )
    buffer.seek(0)
    return buffer


def _upload_file(api_key, path_or_file, filename=None, mime_type=None, timeout=600):
    name = filename or os.path.basename(str(path_or_file)) or "upload.bin"
    mime = mime_type or mimetypes.guess_type(name)[0] or "application/octet-stream"
    try:
        response = requests.post(
            _api_url("upload_file"),
            headers={"x-api-key": api_key},
            files={"file": (name, path_or_file, mime)},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not upload {name} to MuAPI: {exc}") from exc
    _check_response(response)
    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError("MuAPI returned a non-JSON file upload response.") from exc
    url = _output_value(data)
    if not url:
        raise RuntimeError(f"MuAPI file upload did not return a URL: {data}")
    return url


def _upload_image(api_key, image_tensor):
    buffer = _image_bytes(image_tensor)
    return _upload_file(api_key, buffer, "image.jpg", "image/jpeg", timeout=180)


def _resolve_media_ref(api_key, reference, kind):
    """Resolve an HTTP URL or local file path to a URL MuAPI can fetch."""
    if not reference or not str(reference).strip() or reference == _NONE_CHOICE:
        return None
    reference = str(reference).strip().strip('"').strip("'")
    if reference.lower().startswith(("http://", "https://")):
        return reference

    path = pathlib.Path(os.path.expanduser(reference))
    if not path.is_file():
        input_dir = _input_directory()
        if input_dir:
            candidate = pathlib.Path(input_dir) / reference
            if candidate.is_file():
                path = candidate
    if not path.is_file():
        raise RuntimeError(
            f"{kind.title()} reference not found: {reference!r}. Use an http(s) URL, "
            "an absolute path, or a file in ComfyUI/input."
        )

    try:
        with path.open("rb") as handle:
            return _upload_file(
                api_key,
                handle,
                path.name,
                mimetypes.guess_type(path.name)[0],
                timeout=600,
            )
    except OSError as exc:
        raise RuntimeError(f"Could not read {kind} reference {path}: {exc}") from exc


def _split_values(value, limit=None):
    if not value:
        return []
    text = str(value).strip()
    if not text:
        return []
    parts = text.splitlines() if "\n" in text or "\r" in text else text.split(",")
    values = [part.strip().strip('"').strip("'") for part in parts if part.strip()]
    if limit is not None and len(values) > limit:
        raise ValueError(f"A maximum of {limit} references is supported; received {len(values)}.")
    return values


def _image_reference_inputs(count, tooltip):
    optional = {
        "reference_image_urls": (
            "STRING",
            {
                "multiline": True,
                "default": "",
                "tooltip": f"Optional public image URLs, one per line. {tooltip}",
            },
        )
    }
    for index in range(1, count + 1):
        optional[f"image_{index}"] = ("IMAGE",)
    return optional


def _collect_images(api_key, kwargs, max_count):
    images = []
    for index in range(1, max_count + 1):
        image = kwargs.get(f"image_{index}")
        if image is not None:
            images.append(_upload_image(api_key, image))
    images.extend(_split_values(kwargs.get("reference_image_urls", ""), max_count - len(images)))
    return images


def _wan_inputs():
    return {
        "resolution": (_WAN_RESOLUTIONS, {"default": "720p"}),
        "aspect_ratio": (_WAN_RATIOS, {"default": "16:9"}),
        "duration": ("INT", {"default": 5, "min": 2, "max": 30, "step": 1}),
        "thinking_mode": ("BOOLEAN", {"default": False}),
        "enable_audio": ("BOOLEAN", {"default": True}),
        "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
    }


def _wan_payload(resolution, aspect_ratio, duration, thinking_mode, enable_audio, seed):
    payload = {
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
        "duration": int(duration),
        "thinking_mode": bool(thinking_mode),
        "enable_audio": bool(enable_audio),
    }
    if seed is not None and int(seed) >= 0:
        payload["seed"] = int(seed)
    return payload


def _hh_inputs():
    return {
        "resolution": (_HH_RESOLUTIONS, {"default": "720p"}),
        "aspect_ratio": (_HH_RATIOS, {"default": "16:9"}),
        "duration": ("INT", {"default": 5, "min": 3, "max": 15, "step": 1}),
    }


def _hh_payload(resolution, aspect_ratio, duration):
    return {
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
        "duration": int(duration),
    }


_HW_DURATION_TIP = "Seconds, 2-45. Use -1 to let the model choose the length."
_HW_TIER_TIP = (
    "standard = happywan-* endpoints ($0.05/$0.10/$0.20 per second at 480p/720p/1080p). "
    "prime = happywan-prime-* endpoints ($0.075/$0.15/$0.30 per second). "
    "spicy = happywan-spicy-* endpoints ($0.0575/$0.115/$0.23 per second, 15% above standard). "
    "prime_spicy = happywan-prime-spicy-* endpoints ($0.08625/$0.1725/$0.345 per second, 15% above Prime). Audio is free."
)


def _hw_inputs(default_ratio="16:9", with_duration=True, with_ratio=True):
    inputs = {"resolution": (_HW_RESOLUTIONS, {"default": "720p"})}
    if with_ratio:
        inputs["aspect_ratio"] = (_HW_RATIOS, {"default": default_ratio})
    if with_duration:
        inputs["duration"] = (
            "INT",
            {"default": 5, "min": -1, "max": HAPPYWAN_MAX_DURATION, "step": 1, "tooltip": _HW_DURATION_TIP},
        )
    inputs["audio"] = ("BOOLEAN", {"default": True, "tooltip": "Generate synchronized audio (free)."})
    inputs["tier"] = (_HW_TIERS, {"default": "standard", "tooltip": _HW_TIER_TIP})
    return inputs


def _hw_duration(duration):
    value = int(duration)
    if value != -1 and not (HAPPYWAN_MIN_DURATION <= value <= HAPPYWAN_MAX_DURATION):
        raise ValueError(
            f"duration must be {HAPPYWAN_MIN_DURATION}-{HAPPYWAN_MAX_DURATION} seconds, or -1 for model-chosen length."
        )
    return value


def _hw_payload(resolution, audio, aspect_ratio=None, duration=None):
    payload = {"resolution": resolution, "audio": bool(audio)}
    if aspect_ratio is not None:
        payload["aspect_ratio"] = aspect_ratio
    if duration is not None:
        payload["duration"] = _hw_duration(duration)
    return payload


def _hw_endpoint(env_name, mode, tier):
    """Endpoint for a HappyWan mode (text-to-video, ...) on the standard, prime, spicy or prime_spicy tier."""
    if tier not in _HW_TIERS:
        raise ValueError(f"tier must be one of {_HW_TIERS}.")
    prefix = {"standard": "", "prime": "prime-", "spicy": "spicy-", "prime_spicy": "prime-spicy-"}[tier]
    env_prefix = {"standard": "HW", "prime": "HW_PRIME", "spicy": "HW_SPICY", "prime_spicy": "HW_PRIME_SPICY"}[tier]
    return _endpoint(f"{env_prefix}_{env_name}", f"happywan-{prefix}{mode}")


def _hw_media_list(api_key, value, kind, limit):
    items = [_resolve_media_ref(api_key, item, kind) for item in _split_values(value, limit)]
    return [item for item in items if item]


class _HappyWanGenerationNode:
    def _complete(self, api_key, endpoint, payload, label):
        print(f"[{label}] Submitting to {endpoint}...")
        request_id = _submit(api_key, endpoint, payload)
        result = _poll(api_key, request_id)
        video_url = _output_url(result)
        print(f"[{label}] Done — request_id={request_id}")
        return video_url, _first_frame(video_url), request_id


class HappyWanApiKey:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": (
                    "STRING",
                    {
                        "multiline": False,
                        "default": "",
                        "tooltip": "MuAPI key. Get one at muapi.ai → Dashboard → API Keys.",
                    },
                )
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("api_key",)
    FUNCTION = "run"
    CATEGORY = "🎬 HappyWan"

    def run(self, api_key):
        return (_load_api_key(api_key),)


_HW_RETURNS = dict(
    RETURN_TYPES=("STRING", "IMAGE", "STRING"),
    RETURN_NAMES=("video_url", "first_frame", "request_id"),
    FUNCTION="run",
    CATEGORY="🎬 HappyWan/HappyWan",
)


class HappyWanTextToVideo(_HappyWanGenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "prompt": ("STRING", {"multiline": True, "default": "A paper boat drifts down a rain-soaked city street at dusk, neon reflections on the water, slow tracking shot"}),
            **_hw_inputs("16:9"),
        }
        return {"required": required, "optional": {"api_key": ("STRING", {"default": ""})}}

    locals().update(_HW_RETURNS)

    def run(self, prompt, resolution, aspect_ratio, duration, audio, tier, api_key=""):
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt cannot be empty.")
        payload = {"prompt": prompt, **_hw_payload(resolution, audio, aspect_ratio, duration)}
        return self._complete(_load_api_key(api_key), _hw_endpoint("T2V", "text-to-video", tier), payload, "HappyWan T2V")


class HappyWanImageToVideo(_HappyWanGenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "Optional motion/scene prompt."}),
            **_hw_inputs("adaptive"),
        }
        return {
            "required": required,
            "optional": {
                "api_key": ("STRING", {"default": ""}),
                "image": ("IMAGE", {"tooltip": "First frame."}),
                "image_url": ("STRING", {"default": "", "tooltip": "First-frame public URL or local path; used when no IMAGE is connected."}),
                "last_image": ("IMAGE", {"tooltip": "Optional last frame."}),
                "last_image_url": ("STRING", {"default": "", "tooltip": "Optional last-frame URL or local path."}),
            },
        }

    locals().update(_HW_RETURNS)

    def run(self, prompt, resolution, aspect_ratio, duration, audio, tier, api_key="", image=None, image_url="", last_image=None, last_image_url=""):
        key = _load_api_key(api_key)
        source_url = _upload_image(key, image) if image is not None else _resolve_media_ref(key, image_url, "image")
        if not source_url:
            raise ValueError("Connect an IMAGE or provide image_url to HappyWan Image-to-Video.")
        payload = {"image_url": source_url, **_hw_payload(resolution, audio, aspect_ratio, duration)}
        final_url = _upload_image(key, last_image) if last_image is not None else _resolve_media_ref(key, last_image_url, "image")
        if final_url:
            payload["last_image"] = final_url
        if (prompt or "").strip():
            payload["prompt"] = prompt.strip()
        return self._complete(key, _hw_endpoint("I2V", "image-to-video", tier), payload, "HappyWan I2V")


class HappyWanReferenceToVideo(_HappyWanGenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "prompt": ("STRING", {"multiline": True, "default": "Image1 walks into the room shown in Video1, with the voice from Audio1", "tooltip": "Cite references as Image1, Video1, Audio1 (in order)."}),
            **_hw_inputs("adaptive"),
        }
        optional = {
            "api_key": ("STRING", {"default": ""}),
            **_image_reference_inputs(HAPPYWAN_MAX_IMAGES, f"Up to {HAPPYWAN_MAX_IMAGES} images in total."),
            "reference_videos": ("STRING", {"multiline": True, "default": "", "tooltip": f"Up to {HAPPYWAN_MAX_VIDEOS} public video URLs or local paths, one per line. Input-video seconds are billed."}),
            "reference_audios": ("STRING", {"multiline": True, "default": "", "tooltip": f"Up to {HAPPYWAN_MAX_AUDIOS} public audio URLs or local paths, one per line."}),
        }
        return {"required": required, "optional": optional}

    locals().update(_HW_RETURNS)

    def run(self, prompt, resolution, aspect_ratio, duration, audio, tier, api_key="", **kwargs):
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt cannot be empty.")
        key = _load_api_key(api_key)
        images = _collect_images(key, kwargs, HAPPYWAN_MAX_IMAGES)
        videos = _hw_media_list(key, kwargs.get("reference_videos", ""), "video", HAPPYWAN_MAX_VIDEOS)
        audios = _hw_media_list(key, kwargs.get("reference_audios", ""), "audio", HAPPYWAN_MAX_AUDIOS)
        if not (images or videos or audios):
            raise ValueError("Add at least one image, video, or audio reference to HappyWan Reference-to-Video.")
        payload = {"prompt": prompt, **_hw_payload(resolution, audio, aspect_ratio, duration)}
        if images:
            payload["images_list"] = images
        if videos:
            payload["videos_list"] = videos
        if audios:
            payload["audios_list"] = audios
        return self._complete(key, _hw_endpoint("R2V", "reference-to-video", tier), payload, "HappyWan R2V")


class HappyWanVideoEdit(_HappyWanGenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "prompt": ("STRING", {"multiline": True, "default": "Change the background to a snowy mountain scene while keeping the original camera movement"}),
            "video_url": ("STRING", {"default": "", "tooltip": "Public source video URL or a local path; input-video seconds are billed."}),
            **_hw_inputs(with_duration=False, with_ratio=False),
        }
        optional = {
            "api_key": ("STRING", {"default": ""}),
            "video_file": (_list_input_files(VIDEO_EXTS), {"default": _NONE_CHOICE}),
        }
        return {"required": required, "optional": optional}

    locals().update(_HW_RETURNS)

    def run(self, prompt, video_url, resolution, audio, tier, api_key="", video_file=_NONE_CHOICE):
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt cannot be empty.")
        key = _load_api_key(api_key)
        source = video_file if video_file and video_file != _NONE_CHOICE else video_url
        source_url = _resolve_media_ref(key, source, "video")
        if not source_url:
            raise ValueError("Provide a source video URL or select a file in ComfyUI/input.")
        payload = {"prompt": prompt, "video_url": source_url, **_hw_payload(resolution, audio)}
        return self._complete(key, _hw_endpoint("EDIT", "video-edit", tier), payload, "HappyWan Edit")


class HappyWanExtend(_HappyWanGenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "Optional description of how the video continues."}),
            "video_url": ("STRING", {"default": "", "tooltip": "Public source video URL or a local path; input-video seconds are billed."}),
            **_hw_inputs(with_ratio=False),
        }
        optional = {
            "api_key": ("STRING", {"default": ""}),
            "video_file": (_list_input_files(VIDEO_EXTS), {"default": _NONE_CHOICE}),
        }
        return {"required": required, "optional": optional}

    locals().update(_HW_RETURNS)

    def run(self, prompt, video_url, resolution, duration, audio, tier, api_key="", video_file=_NONE_CHOICE):
        key = _load_api_key(api_key)
        source = video_file if video_file and video_file != _NONE_CHOICE else video_url
        source_url = _resolve_media_ref(key, source, "video")
        if not source_url:
            raise ValueError("Provide a source video URL or select a file in ComfyUI/input.")
        payload = {"video_url": source_url, **_hw_payload(resolution, audio, duration=duration)}
        if (prompt or "").strip():
            payload["prompt"] = prompt.strip()
        return self._complete(key, _hw_endpoint("EXTEND", "extend", tier), payload, "HappyWan Extend")


class Wan3TextToVideo(_HappyWanGenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "prompt": ("STRING", {"multiline": True, "default": "A paper boat drifts down a rain-soaked city street at dusk, neon reflections on the water, slow tracking shot"}),
            **_wan_inputs(),
        }
        return {"required": required, "optional": {"api_key": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("video_url", "first_frame", "request_id")
    FUNCTION = "run"
    CATEGORY = "🎬 HappyWan/Wan 3.0"

    def run(self, prompt, resolution, aspect_ratio, duration, thinking_mode, enable_audio, seed, api_key=""):
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt cannot be empty.")
        payload = {"prompt": prompt, **_wan_payload(resolution, aspect_ratio, duration, thinking_mode, enable_audio, seed)}
        return self._complete(_load_api_key(api_key), _endpoint("WAN_T2V", "wan3.0-text-to-video"), payload, "Wan 3.0 T2V")


class Wan3ImageToVideo(_HappyWanGenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "prompt": ("STRING", {"multiline": True, "default": "The camera slowly pushes in as a breeze moves through the subject's hair"}),
            **_wan_inputs(),
        }
        return {
            "required": required,
            "optional": {
                "api_key": ("STRING", {"default": ""}),
                "image": ("IMAGE",),
                "image_url": ("STRING", {"default": "", "tooltip": "Optional public image URL or local path; used when no IMAGE is connected."}),
                "last_image": ("IMAGE",),
                "last_image_url": ("STRING", {"default": "", "tooltip": "Optional ending frame URL or local path."}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("video_url", "first_frame", "request_id")
    FUNCTION = "run"
    CATEGORY = "🎬 HappyWan/Wan 3.0"

    def run(self, prompt, resolution, aspect_ratio, duration, thinking_mode, enable_audio, seed, api_key="", image=None, image_url="", last_image=None, last_image_url=""):
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt cannot be empty.")
        key = _load_api_key(api_key)
        source_url = _upload_image(key, image) if image is not None else _resolve_media_ref(key, image_url, "image")
        if not source_url:
            raise ValueError("Connect an IMAGE or provide image_url to the Wan 3.0 Image-to-Video node.")
        payload = {"prompt": prompt, "image_url": source_url, **_wan_payload(resolution, aspect_ratio, duration, thinking_mode, enable_audio, seed)}
        final_url = _upload_image(key, last_image) if last_image is not None else _resolve_media_ref(key, last_image_url, "image")
        if final_url:
            payload["last_image"] = final_url
        return self._complete(key, _endpoint("WAN_I2V", "wan3.0-image-to-video"), payload, "Wan 3.0 I2V")


class Wan3ReferenceToVideo(_HappyWanGenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "prompt": ("STRING", {"multiline": True, "default": "The person from the reference image walks into the room shown in the reference video"}),
            **_wan_inputs(),
        }
        optional = {
            "api_key": ("STRING", {"default": ""}),
            **_image_reference_inputs(10, "Wan 3.0 supports up to 10 images."),
            "reference_videos": ("STRING", {"multiline": True, "default": "", "tooltip": "Up to 5 public video URLs or local paths, one per line."}),
            "reference_audios": ("STRING", {"multiline": True, "default": "", "tooltip": "Up to 5 public audio URLs or local paths, one per line."}),
        }
        return {"required": required, "optional": optional}

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("video_url", "first_frame", "request_id")
    FUNCTION = "run"
    CATEGORY = "🎬 HappyWan/Wan 3.0"

    def run(self, prompt, resolution, aspect_ratio, duration, thinking_mode, enable_audio, seed, api_key="", **kwargs):
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt cannot be empty.")
        key = _load_api_key(api_key)
        payload = {"prompt": prompt, **_wan_payload(resolution, aspect_ratio, duration, thinking_mode, enable_audio, seed)}
        images = _collect_images(key, kwargs, 10)
        videos = [_resolve_media_ref(key, item, "video") for item in _split_values(kwargs.get("reference_videos", ""), 5)]
        audios = [_resolve_media_ref(key, item, "audio") for item in _split_values(kwargs.get("reference_audios", ""), 5)]
        videos = [item for item in videos if item]
        audios = [item for item in audios if item]
        if images:
            payload["images_list"] = images
        if videos:
            payload["videos_list"] = videos
        if audios:
            payload["audios_list"] = audios
        if not (images or videos or audios):
            raise ValueError("Add at least one image, video, or audio reference to Wan 3.0 Reference-to-Video.")
        return self._complete(key, _endpoint("WAN_R2V", "wan3.0-reference-to-video"), payload, "Wan 3.0 R2V")


class HappyHorse11TextToVideo(_HappyWanGenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "prompt": ("STRING", {"multiline": True, "default": "A golden retriever runs through a sunlit field of wildflowers, cinematic tracking shot"}),
            **_hh_inputs(),
        }
        return {"required": required, "optional": {"api_key": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("video_url", "first_frame", "request_id")
    FUNCTION = "run"
    CATEGORY = "🎬 HappyWan/HappyHorse 1.1"

    def run(self, prompt, resolution, aspect_ratio, duration, api_key=""):
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt cannot be empty.")
        payload = {"prompt": prompt, **_hh_payload(resolution, aspect_ratio, duration)}
        return self._complete(_load_api_key(api_key), _endpoint("HH_T2V", "happy-horse-1.1-text-to-video"), payload, "HappyHorse 1.1 T2V")


class HappyHorse11ImageToVideo(_HappyWanGenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "prompt": ("STRING", {"multiline": True, "default": "Animate the image with gentle movement and a slow camera push-in"}),
            **_hh_inputs(),
        }
        return {
            "required": required,
            "optional": {
                "api_key": ("STRING", {"default": ""}),
                "image": ("IMAGE",),
                "image_url": ("STRING", {"default": "", "tooltip": "Optional public image URL or local path; used when no IMAGE is connected."}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("video_url", "first_frame", "request_id")
    FUNCTION = "run"
    CATEGORY = "🎬 HappyWan/HappyHorse 1.1"

    def run(self, prompt, resolution, aspect_ratio, duration, api_key="", image=None, image_url=""):
        key = _load_api_key(api_key)
        source_url = _upload_image(key, image) if image is not None else _resolve_media_ref(key, image_url, "image")
        if not source_url:
            raise ValueError("Connect an IMAGE or provide image_url to HappyHorse 1.1 Image-to-Video.")
        payload = {"prompt": (prompt or "").strip(), "images_list": [source_url], **_hh_payload(resolution, aspect_ratio, duration)}
        return self._complete(key, _endpoint("HH_I2V", "happy-horse-1.1-image-to-video"), payload, "HappyHorse 1.1 I2V")


class HappyHorse11ReferenceToVideo(_HappyWanGenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "prompt": ("STRING", {"multiline": True, "default": "Keep the character from the reference images consistent in a new cinematic scene"}),
            **_hh_inputs(),
        }
        optional = {"api_key": ("STRING", {"default": ""}), **_image_reference_inputs(9, "HappyHorse 1.1 supports 1–9 reference images.")}
        return {"required": required, "optional": optional}

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("video_url", "first_frame", "request_id")
    FUNCTION = "run"
    CATEGORY = "🎬 HappyWan/HappyHorse 1.1"

    def run(self, prompt, resolution, aspect_ratio, duration, api_key="", **kwargs):
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt cannot be empty.")
        key = _load_api_key(api_key)
        images = _collect_images(key, kwargs, 9)
        if not images:
            raise ValueError("Add at least one reference image to HappyHorse 1.1 Reference-to-Video.")
        payload = {"prompt": prompt, "images_list": images, **_hh_payload(resolution, aspect_ratio, duration)}
        return self._complete(key, _endpoint("HH_R2V", "happy-horse-1.1-reference-to-video"), payload, "HappyHorse 1.1 R2V")


class HappyHorse11VideoEdit(_HappyWanGenerationNode):
    @classmethod
    def INPUT_TYPES(cls):
        optional = {
            "api_key": ("STRING", {"default": ""}),
            "video_file": (_list_input_files(VIDEO_EXTS), {"default": _NONE_CHOICE}),
            "reference_image_urls": ("STRING", {"multiline": True, "default": "", "tooltip": "Optional public image URLs or local paths, up to 5, one per line."}),
        }
        for index in range(1, 6):
            optional[f"image_{index}"] = ("IMAGE",)
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "Change the background to a snowy mountain scene while keeping the original camera movement"}),
                "video_url": ("STRING", {"default": "", "tooltip": "Public source video URL or an absolute/local ComfyUI input path."}),
                "resolution": (_HH_RESOLUTIONS, {"default": "720p"}),
                "audio_setting": (_AUDIO_SETTINGS, {"default": "auto"}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
            },
            "optional": optional,
        }

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("video_url", "first_frame", "request_id")
    FUNCTION = "run"
    CATEGORY = "🎬 HappyWan/HappyHorse 1.1"

    def run(self, prompt, video_url, resolution, audio_setting, seed, api_key="", video_file=_NONE_CHOICE, **kwargs):
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt cannot be empty.")
        key = _load_api_key(api_key)
        source = video_file if video_file and video_file != _NONE_CHOICE else video_url
        source_url = _resolve_media_ref(key, source, "video")
        if not source_url:
            raise ValueError("Provide a source video URL or select a file in ComfyUI/input.")
        payload = {"prompt": prompt, "video_url": source_url, "resolution": resolution, "audio_setting": audio_setting}
        if seed is not None and int(seed) >= 0:
            payload["seed"] = int(seed)
        images = _collect_images(key, kwargs, 5)
        if images:
            payload["images_list"] = images
        return self._complete(key, _endpoint("HH_EDIT", "happy-horse-1.1-video-edit"), payload, "HappyHorse 1.1 Edit")


def _endpoint(name, default):
    return os.getenv(f"HAPPYWAN_{name}_ENDPOINT", default)


NODE_CLASS_MAPPINGS = {
    "HappyWanApiKey": HappyWanApiKey,
    "HappyWanTextToVideo": HappyWanTextToVideo,
    "HappyWanImageToVideo": HappyWanImageToVideo,
    "HappyWanReferenceToVideo": HappyWanReferenceToVideo,
    "HappyWanVideoEdit": HappyWanVideoEdit,
    "HappyWanExtend": HappyWanExtend,
    "Wan3TextToVideo": Wan3TextToVideo,
    "Wan3ImageToVideo": Wan3ImageToVideo,
    "Wan3ReferenceToVideo": Wan3ReferenceToVideo,
    "HappyHorse11TextToVideo": HappyHorse11TextToVideo,
    "HappyHorse11ImageToVideo": HappyHorse11ImageToVideo,
    "HappyHorse11ReferenceToVideo": HappyHorse11ReferenceToVideo,
    "HappyHorse11VideoEdit": HappyHorse11VideoEdit,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HappyWanApiKey": "🔑 HappyWan API Key",
    "HappyWanTextToVideo": "🎬 HappyWan Text-to-Video",
    "HappyWanImageToVideo": "🎬 HappyWan Image-to-Video",
    "HappyWanReferenceToVideo": "🎬 HappyWan Reference-to-Video",
    "HappyWanVideoEdit": "🎬 HappyWan Video Edit",
    "HappyWanExtend": "🎬 HappyWan Extend",
    "Wan3TextToVideo": "🎬 Wan 3.0 Text-to-Video",
    "Wan3ImageToVideo": "🎬 Wan 3.0 Image-to-Video",
    "Wan3ReferenceToVideo": "🎬 Wan 3.0 Reference-to-Video",
    "HappyHorse11TextToVideo": "🐴 HappyHorse 1.1 Text-to-Video",
    "HappyHorse11ImageToVideo": "🐴 HappyHorse 1.1 Image-to-Video",
    "HappyHorse11ReferenceToVideo": "🐴 HappyHorse 1.1 Reference-to-Video",
    "HappyHorse11VideoEdit": "🐴 HappyHorse 1.1 Video Edit",
}
