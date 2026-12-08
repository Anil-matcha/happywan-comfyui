# HappyWan 1.0 API ComfyUI Nodes (Happy-Wan 1.0 API) — Wan 3.0 & HappyHorse 1.1 Video

> **HappyWan 1.0 API (also written Happy-Wan 1.0 API, HappyWan API or Happy Wan 1.0 API) is available now on MuAPI** with 20 dedicated endpoints: **HappyWan**, **HappyWan Prime**, **HappyWan Spicy** and **HappyWan Prime Spicy** text-to-video, image-to-video, reference-to-video, video-edit and extend (**clips of 2-45 seconds, 480p/720p/1080p, free audio**), alongside the **Wan 3.0** and **HappyHorse 1.1** model families it builds on. Get a key at [muapi.ai/access-keys](https://muapi.ai/access-keys); see the [HappyWan API page](https://muapi.ai/happywan) and the [MuAPI ComfyUI docs](https://muapi.ai/docs/comfyui).

ComfyUI custom nodes for the Wan 3.0 and HappyHorse 1.1 video APIs on [MuAPI](https://muapi.ai). The nodes submit a task, wait for its result, and return the video URL, first frame, and request ID. A saver node downloads the generated video into ComfyUI's output folder.

## Related Projects

- [HappyWan 1.0 API (Happy-Wan 1.0 API) on MuAPI](https://muapi.ai/happywan) — HappyWan, HappyWan Prime and HappyWan Spicy (text, image, reference, video edit, extend; 2-45 second clips), plus Wan 3.0 and HappyHorse 1.1.
- [HappyWan Spicy API](https://muapi.ai/happywan-spicy) — dedicated `happywan-spicy-*` endpoints (15% above standard) plus the Wan 3.0 Spicy tier.
- [HappyWan-API](https://github.com/Anil-matcha/HappyWan-API) — Python client and cURL examples for text, image and reference to video.
- [n8n-nodes-happywan](https://github.com/Anil-matcha/n8n-nodes-happywan) — HappyWan n8n node.
- [happywan-mcp](https://github.com/Anil-matcha/happywan-mcp) — HappyWan MCP server.

## Nodes

| Node | MuAPI endpoint |
| --- | --- |
| 🔑 HappyWan API Key | — |
| HappyWan Text-to-Video | `happywan-text-to-video` / `happywan-prime-text-to-video` / `happywan-spicy-text-to-video` / `happywan-prime-spicy-text-to-video` |
| HappyWan Image-to-Video | `happywan-image-to-video` / `happywan-prime-image-to-video` / `happywan-spicy-image-to-video` / `happywan-prime-spicy-image-to-video` |
| HappyWan Reference-to-Video | `happywan-reference-to-video` / `happywan-prime-reference-to-video` / `happywan-spicy-reference-to-video` / `happywan-prime-spicy-reference-to-video` |
| HappyWan Video Edit | `happywan-video-edit` / `happywan-prime-video-edit` / `happywan-spicy-video-edit` / `happywan-prime-spicy-video-edit` |
| HappyWan Extend | `happywan-extend` / `happywan-prime-extend` / `happywan-spicy-extend` / `happywan-prime-spicy-extend` |
| Wan 3.0 Text-to-Video | `wan3.0-text-to-video` |
| Wan 3.0 Image-to-Video | `wan3.0-image-to-video` |
| Wan 3.0 Reference-to-Video | `wan3.0-reference-to-video` |
| HappyHorse 1.1 Text-to-Video | `happy-horse-1.1-text-to-video` |
| HappyHorse 1.1 Image-to-Video | `happy-horse-1.1-image-to-video` |
| HappyHorse 1.1 Reference-to-Video | `happy-horse-1.1-reference-to-video` |
| HappyHorse 1.1 Video Edit | `happy-horse-1.1-video-edit` |
| HappyWan Save Video | — |

Every HappyWan node has a `tier` dropdown (`standard`, `prime`, `spicy` or `prime_spicy`) that selects the `happywan-*`, `happywan-prime-*`, `happywan-spicy-*` or `happywan-prime-spicy-*` endpoint; the Wan 3.0 and HappyHorse 1.1 nodes call those model families directly. All use MuAPI's asynchronous `request_id` polling flow.

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Anil-matcha/happywan-comfyui.git
pip install -r happywan-comfyui/requirements.txt
```

Restart ComfyUI, then load [`HappyWan_Wan3_T2V_Example.json`](HappyWan_Wan3_T2V_Example.json) using **File → Load**. A HappyWan version (with the `tier` dropdown) is in [`HappyWan_HappyWan_T2V_Example.json`](HappyWan_HappyWan_T2V_Example.json).

## API key

Connect the **HappyWan API Key** node, or set `MUAPI_API_KEY` (also accepts `HAPPYWAN_API_KEY` or `MUAPI_KEY`). You can also paste a key directly into a generation node. Get a key from [MuAPI API Keys](https://muapi.ai/access-keys).

## Inputs and limits

- **HappyWan / HappyWan Prime / HappyWan Spicy / HappyWan Prime Spicy** support 2–45 second clips (or `-1` to let the model choose) at 480p, 720p (default) or 1080p, with free `audio` (default on). Aspect ratios: adaptive, 21:9, 16:9, 4:3, 1:1, 3:4, 9:16.
  - Text-to-video: `prompt` required (default ratio 16:9).
  - Image-to-video: `image_url` is the first frame (IMAGE socket or URL/path), optional `last_image`, optional `prompt` (default ratio adaptive).
  - Reference-to-video: `prompt` plus at least one reference: up to 10 images, 5 videos, 5 audios. Cite them in the prompt as `Image1`, `Video1`, `Audio1`.
  - Video Edit: `prompt` and a source video; no duration or aspect ratio.
  - Extend: source video, optional `prompt`, `duration` 2-45 (or -1).
  - Pricing per billed second: standard $0.05 / $0.10 / $0.20 at 480p / 720p / 1080p; Prime $0.075 / $0.15 / $0.30; Spicy $0.0575 / $0.115 / $0.23 (15% above standard); Prime Spicy $0.08625 / $0.1725 / $0.345 (15% above Prime). Edit, extend and reference-to-video with videos also bill the input-video seconds. Audio is free.
- **Wan 3.0** supports 2–30 second clips at 480p, 720p, or 1080p. The image-to-video node accepts a start image and optional end image. Reference-to-video accepts up to 10 images, 5 videos, and 5 audio files.
- **HappyHorse 1.1** generation supports 3–15 second clips at 720p or 1080p. Its image-to-video node accepts one source image; reference-to-video accepts 1–9 images.
- **HappyHorse 1.1 Video Edit** accepts a video URL or a local ComfyUI input path and up to 5 optional reference images. Use `audio_setting=origin` to preserve the source audio, or `auto` to let the model choose.
- Image sockets accept ComfyUI `IMAGE` tensors. The nodes upload connected images to MuAPI before submitting generation. Reference video/audio and edit/extend video fields accept public URLs, absolute paths, or paths relative to `ComfyUI/input`.
- Reference URL fields accept one URL or path per line. Wan reference video duration plus generated duration must fit within 30 seconds. HappyHorse edit source requirements are enforced by MuAPI.

The selected MuAPI endpoint docs have the current accepted values: [Wan 3.0](https://muapi.ai/wan-3), [HappyHorse 1.1](https://muapi.ai/happyhorse-1.1), and [HappyHorse 1.1 Video Edit](https://muapi.ai/playground/happy-horse-1.1-video-edit/api).

## Configuration

Optional environment variables:

```text
MUAPI_BASE_URL=https://api.muapi.ai/api/v1
HAPPYWAN_API_BASE_URL=https://api.muapi.ai/api/v1
HAPPYWAN_HW_T2V_ENDPOINT=happywan-text-to-video
HAPPYWAN_HW_PRIME_T2V_ENDPOINT=happywan-prime-text-to-video
HAPPYWAN_HW_SPICY_T2V_ENDPOINT=happywan-spicy-text-to-video
# also HW_/HW_PRIME_/HW_SPICY_/HW_PRIME_SPICY_ + I2V, R2V, EDIT, EXTEND
HAPPYWAN_WAN_T2V_ENDPOINT=wan3.0-text-to-video
HAPPYWAN_WAN_I2V_ENDPOINT=wan3.0-image-to-video
HAPPYWAN_WAN_R2V_ENDPOINT=wan3.0-reference-to-video
HAPPYWAN_HH_T2V_ENDPOINT=happy-horse-1.1-text-to-video
HAPPYWAN_HH_I2V_ENDPOINT=happy-horse-1.1-image-to-video
HAPPYWAN_HH_R2V_ENDPOINT=happy-horse-1.1-reference-to-video
HAPPYWAN_HH_EDIT_ENDPOINT=happy-horse-1.1-video-edit
```

## Tests

Contract tests use mocked HTTP requests and do not submit paid generations:

```bash
python -m unittest discover -s tests -v
```

## HappyWan Spicy & Uncensored HappyWan API (Happy-Wan Spicy)

Looking for an **uncensored HappyWan API** or **HappyWan Spicy API**? On MuAPI, "Spicy" is the high-intensity tier: bolder contrast, stronger motion and more dramatic scenes. The Spicy tier for the HappyWan workflow is **Wan 3.0 Spicy**, live now with text, image and reference inputs (HappyHorse 1.1 has no Spicy tier):

| Endpoint | Input |
| --- | --- |
| `wan3.0-spicy-text-to-video` | Text prompt |
| `wan3.0-spicy-image-to-video` | Start image + prompt |
| `wan3.0-spicy-reference-to-video` | Reference images / videos / audio + prompt |

The routes are the same MuAPI submit-and-poll flow as the standard endpoints; only the model route changes. The nodes/tools in this package currently cover the standard Wan 3.0 and HappyHorse 1.1 routes; for Wan 3.0 Spicy use the routes above directly or the [HappyWan-API Python client](https://github.com/Anil-matcha/HappyWan-API). Details: [Wan Spicy API on MuAPI](https://muapi.ai/wan-spicy).

> **Content policy:** Spicy is a separate model tier, not a moderation bypass and not an anything-goes endpoint. Output must comply with MuAPI's terms and applicable law. Do not generate content involving minors, non-consensual imagery or other prohibited material.

<sub>Keywords: HappyWan API, Happy-Wan API, HappyWan Spicy, uncensored HappyWan, uncensored Happy-Wan API, spicy AI video API, uncensored AI video generator API.</sub>

## License

MIT

<sub>Keywords: HappyWan 1.0 API, Happy-Wan 1.0 API, Happy Wan 1.0 API, HappyWan 1.0, Happy-Wan 1.0, HappyWan API, Happy-Wan API.</sub>
