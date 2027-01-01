# hailo-usb-hub

Multi-tenant shared-`VDevice` multiplexer, OpenAI-compatible HTTP gateway, USB 3.2 Gen 2 transport benchmarks, and offline dual-FunctionFS custom RAM-rootfs tooling for **Hailo-10H USB accelerators** (tested on the ASUS UGen300 on ARM64 Linux — NVIDIA DGX Spark GB10 and Apple M5 Max Linux).

## Why this exists

Opening a Hailo-10H USB device (`usb/002:003`) from two separate OS processes fails with `HAILO_DEVICE_IN_USE(73)`.

`hailo-hub` solves this with one lightweight C++17 daemon holding a single shared `VDevice(HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN)` in the dongle's 8 GB LPDDR4X. Every client shares the same physical USB dongle concurrently with zero collisions:

- **Binary Unix-socket IPC (`/tmp/hailo-hub.sock`):** ~29–47 µs persistent keep-alive IPC overhead for low-latency control loops (`CMD_LIST`, `CMD_INFER`, `CMD_INFER_BATCH = 5` pipelined via `run_async`, `CMD_WHISPER`, `CMD_LOAD` with content-addressed SHA-256 verification and zero-downtime hot-loading).
- **Crash-proof USB auto-recovery (`scripts/hailo_usb_reset_if_wedged.py`):** stdlib-only `USBDEVFS_RESET` helper wired into `systemd/hailo-hub-core.service` `ExecStopPost` — skips clean exits and healthy devices, automatically resets and waits for re-enumeration only on `HAILO_OUT_OF_PHYSICAL_DEVICES(74)`, OOM/SIGKILL, or failed `hailortcli scan`.
- **OpenAI-compatible HTTP gateway (`127.0.0.1:8895`):**
  - `POST /v1/audio/transcriptions` — `Whisper-Base.hef` (**15.3× real time**, 919 ms for 14.05 s audio)
  - `POST /v1/vision/detect` — `yolov8s.hef` (**22.2 ms**)
  - `POST /v1/vision/classify` — `resnet_v1_50.hef` (**7.8 ms**)
  - `POST /v1/vision/embed` — `clip_vit_b_16_image_encoder.hef` (**23.9 ms**, 512-dim L2-norm)
  - `POST /v1/vision/scene` — unified single-call multi-model scene analyzer: decodes the image once (JSON `image_b64`, multipart `file`, or raw bytes, bounded `<= 16 MiB`), runs `yolov8s` + `resnet50` + optional `clip_image` concurrently on the shared round-robin `VDevice` with per-slot graceful degradation, and returns detections, classifications, L2-normalized embedding, human-readable `summary`, and `timings_ms`
  - `POST /v1/embeddings` — `tinyclip_vit_40m_32_text_19m_laion400m_text_encoder.hef` (512-dim, **13.7–15.0 ms/prompt**) and `siglip2_b_16_text_encoder.hef` (768-dim, aliases `siglip2`, `siglip2-b-16`, `siglip2_text`), backed by a collision-free SHA-256 bounded LRU cache (`<0.1 ms` on repeat queries/docs) and batched `CMD_INFER_BATCH`. On Strix Halo hosts, the exact model name `local-embeddings` can instead select an opt-in OpenAI-compatible loopback service (see below).
  - `POST /v1/rerank` — Cohere / Jina / vLLM-compatible RAG reranker (`hailo-rerank`, `siglip2-rerank`, `tinyclip-rerank`) fusing NPU embeddings (`siglip2` or `tinyclip`) with 16 calibrated semantic + BM25/IDF + bigram + exact-identifier features through a `<1 ms` Hailo-10H `a16_w16` `rerank_fusion.hef` MLP (`16→32→16→1`) in one pipelined `CMD_INFER_BATCH` call (with deterministic FP32 CPU fallback)
  - `POST /v1/route` — semantic prompt router over TinyCLIP embeddings (**13.6–14.7 ms/prompt**)
  - `GET /v1/models` — OpenAI-style model catalog for loaded embedding and rerank backends
  - `GET /metrics` — Prometheus exposition endpoint (`text/plain; version=0.0.4; charset=utf-8`) exporting core liveness (`hailo_hub_up`), uptime, loaded model count, die temperatures (`ts0`/`ts1`), per-slot & Whisper inference counters and `mean`/`p50`/`p95` latencies, embedding LRU cache metrics, and per-endpoint HTTP request counters

## Measured Results (DGX Spark GB10 + ASUS UGen300)

- **15 resident AI models running simultaneously on ONE 2.5W ASUS UGen300:**
  - `whisper`, `yolov8s`, `clip_image`, `resnet50`, `mobilenet_v2`, `siglip2_text`, `tinyclip_text`, `rerank_fusion`, plus 7 compiled `<1 ms` control/safety HEF slots hammered concurrently in a 15-second multi-thread storm: **1,189 inferences @ 62.1 inf/s**, **0 errors**, only **+1.01 °C** die temp rise (`42.32 → 43.33 °C`), **0 GB** host GPU VRAM consumed.
- **Hardware `/v1/rerank` RAG offload (`rerank_fusion.hef` + `tinyclip` / `siglip2`):**
  - On an 8-query × 20-document technical RAG suite (half zero-keyword-overlap synonyms, half exact-identifier lookups): `tinyclip-rerank` achieved **7/8 (87.5%) Top-1, 8/8 (100%) Top-2, 0.9375 MRR@5** in **12.60 ms** warm LRU (`32.84 ms` cold, `7.82e-5` NPU-vs-CPU logit parity) — **87.3× faster** than GPU 56B LLM reranking (`~1,100 ms`) at **0 GB** GPU VRAM. (`hailo-rerank` defaults to `tinyclip` first with automatic fallback to `siglip2`; `siglip2-rerank` remains explicitly selectable at `19.76 ms` warm / `66.1×` vs GPU 56B.)
- **4-workload concurrent ABBA on ONE ASUS UGen300 while serving GB10 CUDA LLM:**
  - `14.500 vs 14.495 tok/s` (**100.03% GPU retention**, 6/6 exact SHA-256 parity, `0.00 GiB` added host RAM)
  - **916–968 concurrent NPU inferences per 13.3 s decode window** across Whisper-Base (9 full 14 s clips = 126 s of speech), YOLOv8s + ResNet-50 (282–292 frames), TinyCLIP router/embeddings (294–318 prompts), and binary Tier-2 IPC (331–351 calls) with **0 errors** at 38.5–38.9 °C.
- **USB 3.2 Gen 2 transport optimization (`bench/usb_transport_bench.cpp`):**
  - `mobilenet_v2_1.0`: `268.5 FPS` sync → **`1,366.5 FPS`** (`batch=4, pipe=4`, **5.09×**, `732 µs/item`).
  - `resnet_v1_50` (multi-context): `b=1` async hits a hard `330 FPS` context-switch ceiling; `set_batch_size(8)` + `run_async` (`d=4`) breaks it at **`983.5 FPS`** (**4.94× baseline**, **2.98× over `b=1` async**).

## Layout

| Path | What it does |
|---|---|
| `hub/` | C++17 `hailo_hub_core` daemon, Python binary IPC client (`hailo_hub_client.py`), OpenAI/multimodal HTTP gateway (`hailo_hub_api.py`), 16-feature rerank fusion module (`rerank_fusion.py`), mock E2E tests (`test_hub.py`, `test_rerank.py`, `test_metrics_scene.py`) |
| `scripts/` | Stdlib-only `hailo_usb_reset_if_wedged.py` USB auto-recovery helper, `prepare_siglip2_tokenizer.py` (mmap `token_embedding.npy` extractor), `train_rerank_fusion.py` (`rerank_fusion.hef` trainer + ONNX/DFC compiler) |
| `systemd/` | Reference `hailo-hub-core.service` unit with failure-only `ExecStopPost` USB recovery |
| `bench/` | `usb_transport_bench.cpp` (34-mode sync/async/batched/scheduler USB roofline), `test_multimodel.cpp`, `hailo_infer_rtt.cpp`, `hailo_whisper_bench.cpp` |
| `custom-rfs/` | Experimental pure-C dual-FunctionFS (`ffs.ns_fast`) raw-bulk dongle daemon (`ns_fast_dongle.c`), `libusb-1.0` async host client (`ns_fast_host.c`), and offline ext4 image builder (`build_custom_dongle_rfs.sh`) |

## Quick Start

Requires HailoRT 5.3.0 (`libhailort` + headers) and Python 3.10+ (`numpy`, `pillow`).

```bash
# 1. Build the C++17 core daemon
make -C hub

# 2. Run offline mock E2E tests (no hardware required)
python3 hub/test_hub.py
python3 hub/test_rerank.py
python3 hub/test_metrics_scene.py
python3 hub/test_local_embeddings.py

# 3. Start the core daemon and HTTP gateway
./hub/hailo_hub_core --sock /tmp/hailo-hub.sock --config slots.conf &
python3 hub/hailo_hub_api.py --sock /tmp/hailo-hub.sock --port 8895
```

Example `slots.conf`:

```text
whisper       /path/to/Whisper-Base.hef
tinyclip_text /path/to/tinyclip_vit_40m_32_text_19m_laion400m_text_encoder.hef float32 float32
siglip2_text  /path/to/siglip2_b_16_text_encoder.hef float32 float32
rerank_fusion /path/to/rerank_fusion.hef float32 float32
clip_image    /path/to/clip_vit_b_16_image_encoder.hef uint8 float32
yolov8s       /path/to/yolov8s.hef uint8 auto
resnet50      /path/to/resnet_v1_50.hef uint8 float32
mobilenet_v2  /path/to/mobilenet_v2_1.0.hef auto auto
```

> **Note on `custom-rfs/`:** Experimental offline prototype only. Do not replace your live `/lib/firmware/hailo/hailo10h_usb/core-image-hailo-hailo10-usb-dongle.ext4` unless you have physical access to replug the USB dongle (or a PPPS USB hub) for recovery.

## Optional local embeddings on Strix Halo hosts

A separately started AMD-capable OpenAI-compatible embeddings service can serve the gateway's explicit `local-embeddings` model. This is opt-in and leaves all existing Hailo embedding aliases and defaults unchanged. The local path does not require a Hailo socket, Hailo model slots, or TinyCLIP/SigLIP2 tokenizer assets.

```bash
# Start the separately managed service first (example; configure its model separately).
# It must expose POST /v1/embeddings on 127.0.0.1:18099.
python3 hub/hailo_hub_api.py --port 8895 \
  --local-embeddings-endpoint http://127.0.0.1:18099/v1/embeddings \
  --local-embeddings-model your-fixed-upstream-model \
  --local-embeddings-timeout 30 \
  --local-embeddings-max-response-bytes 16777216

curl http://127.0.0.1:8895/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-embeddings","input":["hello","world"]}'
```

Both the endpoint and fixed upstream model flags are required together. Endpoints must be plain HTTP with a numeric IPv4 or IPv6 loopback address; hostnames, remote addresses, URL credentials, query strings, HTTPS, proxies, and redirects are not accepted. The gateway forwards only the configured model and input, not client authorization headers or model overrides. Timeouts are limited to 300 seconds, response limits to 64 MiB, and upstream errors are returned as generic gateway errors without response-body details. This integration makes no hardware-acceleration claim.
