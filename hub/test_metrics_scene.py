#!/usr/bin/env python3
"""Unit & HTTP integration tests for GET /metrics and POST /v1/vision/scene."""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from hailo_hub_api import (  # noqa: E402
    HubGatewayState,
    make_handler,
    render_prometheus_metrics,
)
from hailo_hub_client import HailoHubError  # noqa: E402


def _make_png_bytes(size: tuple[int, int] = (320, 240), color: tuple[int, int, int] = (64, 128, 192)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _make_nms_payload(boxes: list[tuple[int, float, float, float, float, float]]) -> bytes:
    """Build packed HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS float32 buffer for 80 COCO classes."""
    by_cls: dict[int, list[tuple[float, float, float, float, float]]] = {}
    for cls_id, y1, x1, y2, x2, score in boxes:
        by_cls.setdefault(cls_id, []).append((y1, x1, y2, x2, score))
    arr: list[float] = []
    for c in range(80):
        entries = by_cls.get(c, [])
        arr.append(float(len(entries)))
        for y1, x1, y2, x2, score in entries:
            arr.extend([y1, x1, y2, x2, score])
    return np.asarray(arr, dtype="<f4").tobytes()


class FakeVisionMetricsHub:
    """Thread-safe fake HailoHubClient for /metrics and /v1/vision/scene tests."""

    def __init__(self) -> None:
        self.reachable = True
        self.uptime_s = 1234.56
        self.temp_c: dict[str, float] | None = {"ts0": 42.32, "ts1": 43.10}
        self.whisper_info: dict = {
            "loaded": True,
            "hef": "/models/Whisper-Base.hef",
            "count": 17,
            "mean_us": 91234.5,
            "p50_us": 90100,
            "p95_us": 95400,
        }
        self.loaded_slots: set[str] = {"yolov8s", "resnet50", "clip_image"}
        self.extra_slots: dict[str, dict] = {}
        self.delay_s = 0.0
        self.barrier: threading.Barrier | None = None

        self._lock = threading.Lock()
        self.calls: list[tuple[str, int]] = []
        self.active = 0
        self.max_active = 0
        self.slot_counts: dict[str, int] = {
            "yolov8s": 10,
            "resnet50": 20,
            "clip_image": 5,
        }

        self.yolo_raw = _make_nms_payload([
            (0, 0.1, 0.1, 0.9, 0.4, 0.91),   # person
            (5, 0.2, 0.3, 0.8, 0.9, 0.87),   # bus
            (16, 0.5, 0.5, 0.7, 0.7, 0.30),  # dog (filtered when conf > 0.30)
        ])
        probs = np.zeros(1000, dtype="<f4")
        probs[874] = 0.72
        probs[281] = 0.18
        probs[654] = 0.06
        probs[779] = 0.04
        self.resnet_raw = probs.tobytes()
        vec = np.arange(1, 513, dtype="<f4")
        self.clip_raw = vec.tobytes()

    def list_slots(self) -> dict:
        if not self.reachable:
            raise ConnectionRefusedError("mock hailo-hub-core socket unreachable")
        slots: dict[str, dict] = {}
        with self._lock:
            for name in sorted(self.loaded_slots):
                slots[name] = {
                    "hef": f"/models/{name}.hef",
                    "hef_sha256": "0" * 64,
                    "count": self.slot_counts.get(name, 0),
                    "mean_us": 1234.5,
                    "p50_us": 1200,
                    "p95_us": 1500,
                }
            for name, info in self.extra_slots.items():
                slots[name] = dict(info)
        return {
            "device_id": "usb/mock",
            "scheduler": "ROUND_ROBIN",
            "uptime_s": self.uptime_s,
            "temp_c": self.temp_c,
            "whisper": dict(self.whisper_info),
            "slots": slots,
        }

    def infer(self, slot: str, raw_input: bytes) -> tuple[bytes, int]:
        with self._lock:
            self.calls.append((slot, len(raw_input)))
            self.active += 1
            if self.active > self.max_active:
                self.max_active = self.active
        try:
            if self.barrier is not None:
                self.barrier.wait()
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            if slot not in self.loaded_slots:
                raise HailoHubError(2, f"slot '{slot}' not found")
            with self._lock:
                self.slot_counts[slot] = self.slot_counts.get(slot, 0) + 1
            if slot == "yolov8s":
                assert len(raw_input) == 640 * 640 * 3, f"bad yolov8s input len {len(raw_input)}"
                return self.yolo_raw, 22100
            if slot == "resnet50":
                assert len(raw_input) == 224 * 224 * 3, f"bad resnet50 input len {len(raw_input)}"
                return self.resnet_raw, 7800
            if slot == "clip_image":
                assert len(raw_input) == 224 * 224 * 3, f"bad clip_image input len {len(raw_input)}"
                return self.clip_raw, 23900
            raise HailoHubError(2, f"unknown slot '{slot}'")
        finally:
            with self._lock:
                self.active -= 1


def _http_request(
    base: str,
    path: str,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    method: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(f"{base}{path}", data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read()


def _http_json(base: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    hdrs = {} if payload is None else {"Content-Type": "application/json"}
    code, _, raw = _http_request(base, path, data=data, headers=hdrs)
    return code, json.loads(raw.decode("utf-8"))


def _build_multipart(fields: dict[str, bytes | tuple[str, bytes, str]], boundary: str = "----HailoSceneTestBoundary") -> tuple[str, bytes]:
    parts: list[bytes] = []
    for name, val in fields.items():
        parts.append(f"--{boundary}\r\n".encode("ascii"))
        if isinstance(val, tuple):
            filename, payload, ctype = val
            parts.append(
                f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                f"Content-Type: {ctype}\r\n\r\n".encode("ascii")
            )
            parts.append(payload)
            parts.append(b"\r\n")
        else:
            parts.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("ascii"))
            parts.append(val)
            parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("ascii"))
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


_PROM_SAMPLE_RE = re.compile(
    r'^[a-zA-Z_:][a-zA-Z0-9_:]*(\{[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\["\\n])*"(?:,[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\["\\n])*")*\})? [-+]?(?:\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|NaN|\+Inf|-Inf)$'
)


def _assert_valid_prometheus_text(text: str) -> None:
    assert text.endswith("\n"), "Prometheus text must end with newline"
    for line in text.splitlines():
        if not line or line.startswith("# HELP ") or line.startswith("# TYPE "):
            continue
        assert _PROM_SAMPLE_RE.match(line), f"Invalid Prometheus sample line: {line!r}"


def test_prometheus_unit_15_slots_and_escaping() -> None:
    state = HubGatewayState("/tmp/nonexistent-metrics-unit.sock", "", siglip2_tok_dir="")
    fake = FakeVisionMetricsHub()
    # Populate 15 NPU slots (+ whisper = 16 models loaded), including special chars for label escaping.
    slot_names = [
        "yolov8s", "resnet50", "clip_image", "mobilenet_v2",
        "tinyclip_text", "siglip2_text", "rerank_fusion",
        "ctrl_01", "ctrl_02", "ctrl_03", "ctrl_04", "ctrl_05",
        "ctrl_06", "ctrl_07", 'edge"slot\\line\nname',
    ]
    fake.loaded_slots = set()
    for idx, sname in enumerate(slot_names):
        fake.extra_slots[sname] = {
            "count": 100 + idx,
            "mean_us": 500.5 + idx,
            "p50_us": 480 + idx,
            "p95_us": 620 + idx,
        }
    state.hub = fake  # type: ignore[assignment]
    state.embed_cache.put("tinyclip", "hello", np.ones(4, dtype=np.float32), 2)
    assert state.embed_cache.get("tinyclip", "hello") is not None
    assert state.embed_cache.get("tinyclip", "miss") is None
    state.record_http_request("/health", 200)
    state.record_http_request("/v1/vision/scene", 200)
    state.record_http_request("/v1/vision/scene", 400)

    text = render_prometheus_metrics(state)
    _assert_valid_prometheus_text(text)

    for header in (
        "# TYPE hailo_hub_up gauge",
        "# TYPE hailo_hub_uptime_seconds gauge",
        "# TYPE hailo_hub_models_loaded gauge",
        "# TYPE hailo_hub_temperature_celsius gauge",
        "# TYPE hailo_hub_slot_inferences_total counter",
        "# TYPE hailo_hub_slot_latency_microseconds gauge",
        "# TYPE hailo_hub_embed_cache_hits_total counter",
        "# TYPE hailo_hub_embed_cache_misses_total counter",
        "# TYPE hailo_hub_embed_cache_entries gauge",
        "# TYPE hailo_hub_http_requests_total counter",
    ):
        assert header in text, f"missing header {header!r}"

    assert "hailo_hub_up 1\n" in text
    assert "hailo_hub_uptime_seconds 1234.56\n" in text
    assert "hailo_hub_models_loaded 16\n" in text  # 15 slots + whisper loaded
    assert 'hailo_hub_temperature_celsius{sensor="ts0"} 42.32\n' in text
    assert 'hailo_hub_temperature_celsius{sensor="ts1"} 43.1\n' in text
    assert 'hailo_hub_slot_inferences_total{slot="whisper"} 17\n' in text
    assert 'hailo_hub_slot_latency_microseconds{slot="whisper",stat="mean"} 91234.5\n' in text
    assert 'hailo_hub_slot_latency_microseconds{slot="whisper",stat="p50"} 90100\n' in text
    assert 'hailo_hub_slot_latency_microseconds{slot="whisper",stat="p95"} 95400\n' in text
    # Escaped special label value.
    escaped_slot = 'edge\\"slot\\\\line\\nname'
    assert f'hailo_hub_slot_inferences_total{{slot="{escaped_slot}"}} 114\n' in text
    assert f'hailo_hub_slot_latency_microseconds{{slot="{escaped_slot}",stat="p95"}} 634\n' in text
    # Cache & HTTP request metrics.
    assert "hailo_hub_embed_cache_hits_total 1\n" in text
    assert "hailo_hub_embed_cache_misses_total 1\n" in text
    assert "hailo_hub_embed_cache_entries 1\n" in text
    assert 'hailo_hub_http_requests_total{endpoint="/health",status="200"} 1\n' in text
    assert 'hailo_hub_http_requests_total{endpoint="/v1/vision/scene",status="200"} 1\n' in text
    assert 'hailo_hub_http_requests_total{endpoint="/v1/vision/scene",status="400"} 1\n' in text

    # Whisper unloaded reduces hailo_hub_models_loaded by 1; null temp_c skips temp gauges cleanly.
    fake.whisper_info["loaded"] = False
    fake.temp_c = None
    text_no_wh = render_prometheus_metrics(state)
    _assert_valid_prometheus_text(text_no_wh)
    assert "hailo_hub_models_loaded 15\n" in text_no_wh
    assert "hailo_hub_temperature_celsius{" not in text_no_wh

    # Unreachable core socket -> hailo_hub_up 0, no exception, cache & HTTP metrics preserved.
    fake.reachable = False
    text_down = render_prometheus_metrics(state)
    _assert_valid_prometheus_text(text_down)
    assert "hailo_hub_up 0\n" in text_down
    assert "hailo_hub_embed_cache_entries 1\n" in text_down
    assert 'hailo_hub_http_requests_total{endpoint="/health",status="200"} 1\n' in text_down

    state.close()
    print("PASS: Prometheus metrics rendering (15 slots + whisper, escaping, cache/HTTP counters, core down)")


def test_http_metrics_and_vision_scene_integration() -> None:
    # Provide an optional ImageNet labels fixture mapping class 874 -> trolleybus, 281 -> tabby cat.
    with tempfile.TemporaryDirectory() as td:
        labels_path = os.path.join(td, "imagenet_labels.txt")
        labels = [f"imagenet_{i}" for i in range(1000)]
        labels[874] = "trolleybus"
        labels[281] = "tabby cat"
        with open(labels_path, "w", encoding="utf-8") as f:
            f.write("\n".join(labels) + "\n")

        state = HubGatewayState(
            "/tmp/nonexistent-http-test.sock",
            "",
            siglip2_tok_dir="",
            imagenet_labels_path=labels_path,
        )
        fake = FakeVisionMetricsHub()
        state.hub = fake  # type: ignore[assignment]

        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        srv.daemon_threads = True
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()

        try:
            # 1. /health advertises both new endpoints.
            code, health = _http_json(base, "/health")
            assert code == 200 and health["status"] == "ok"
            assert "GET /metrics" in health["endpoints"]
            assert "POST /v1/vision/scene" in health["endpoints"]

            # 2. POST /v1/vision/scene JSON base64 + true concurrent 3-model fanout!
            png_bytes = _make_png_bytes((640, 480))
            b64_png = base64.b64encode(png_bytes).decode("ascii")
            fake.barrier = threading.Barrier(3, timeout=2.0)
            fake.delay_s = 0.02
            code, scene = _http_json(base, "/v1/vision/scene", {
                "image_b64": f"data:image/png;base64,{b64_png}",
                "include_embedding": True,
                "conf": 0.5,
                "top_k": 3,
            })
            fake.barrier = None
            fake.delay_s = 0.0
            assert code == 200, (code, scene)
            assert fake.max_active == 3, f"expected 3 concurrent NPU calls, saw peak={fake.max_active}"
            assert [d["label"] for d in scene["detections"]] == ["person", "bus"], scene["detections"]
            assert len(scene["classifications"]) == 3
            assert scene["classifications"][0]["class_id"] == 874
            assert scene["classifications"][0]["label"] == "trolleybus"
            assert abs(scene["classifications"][0]["score"] - 0.72) < 1e-4
            assert scene["embedding_dim"] == 512 and len(scene["embedding"]) == 512
            norm = float(np.linalg.norm(np.asarray(scene["embedding"], dtype=np.float32)))
            assert abs(norm - 1.0) < 1e-4, f"embedding not L2-normalized: norm={norm}"
            assert scene["summary"] == "person (0.91), bus (0.87); scene: trolleybus (0.72)", scene["summary"]
            tm = scene["timings_ms"]
            for k in ("decode_ms", "yolov8s_ms", "resnet50_ms", "clip_image_ms", "total_ms"):
                assert isinstance(tm[k], (int, float)) and math.isfinite(tm[k]) and tm[k] >= 0.0, tm

            # 3. Multipart upload with file + options.
            ctype, mp_body = _build_multipart({
                "file": ("bus.png", png_bytes, "image/png"),
                "conf": b"0.25",
                "top_k": b"2",
                "include_embedding": b"true",
            })
            code, _, raw = _http_request(base, "/v1/vision/scene", data=mp_body, headers={"Content-Type": ctype})
            assert code == 200, (code, raw)
            mp_scene = json.loads(raw.decode("utf-8"))
            assert len(mp_scene["detections"]) == 3  # person, bus, dog (0.30 >= 0.25)
            assert len(mp_scene["classifications"]) == 2
            assert mp_scene["embedding_dim"] == 512

            # 4. Raw image upload with query params & include_embedding=false skips clip_image.
            fake.calls.clear()
            code, _, raw = _http_request(
                base,
                "/v1/vision/scene?conf=0.88&top_k=1&include_embedding=false",
                data=png_bytes,
                headers={"Content-Type": "image/png"},
            )
            assert code == 200, (code, raw)
            no_emb = json.loads(raw.decode("utf-8"))
            assert [d["label"] for d in no_emb["detections"]] == ["person"]
            assert len(no_emb["classifications"]) == 1
            assert no_emb["embedding"] is None and no_emb["embedding_dim"] is None
            assert no_emb["timings_ms"]["clip_image_ms"] is None
            called_slots = {s for s, _ in fake.calls}
            assert called_slots == {"yolov8s", "resnet50"}, called_slots

            # 5. JSON include_embedding: false & high conf producing empty detections list.
            fake.calls.clear()
            code, no_emb_json = _http_json(base, "/v1/vision/scene", {
                "image_b64": b64_png,
                "include_embedding": False,
                "conf": 0.99,
            })
            assert code == 200 and no_emb_json["embedding"] is None and no_emb_json["embedding_dim"] is None
            assert no_emb_json["detections"] == []
            assert no_emb_json["summary"] == "scene: trolleybus (0.72)", no_emb_json["summary"]
            assert {s for s, _ in fake.calls} == {"yolov8s", "resnet50"}

            # Fallback label format when no ImageNet labels list is loaded.
            saved_labels = state.imagenet_labels
            state.imagenet_labels = []
            try:
                code, fallback_lbl = _http_json(base, "/v1/vision/scene", {
                    "image_b64": b64_png,
                    "include_embedding": False,
                    "top_k": 1,
                })
                assert code == 200
                assert fallback_lbl["classifications"][0]["label"] == "class_874"
                assert "scene: class_874 (0.72)" in fallback_lbl["summary"]
            finally:
                state.imagenet_labels = saved_labels

            # 6. Partial slot missing graceful degradation (fail open per sub-task).
            fake.loaded_slots = {"yolov8s", "resnet50"}  # clip_image missing
            code, deg_clip = _http_json(base, "/v1/vision/scene", {"image_b64": b64_png, "include_embedding": True})
            assert code == 200
            assert deg_clip["detections"] is not None and deg_clip["classifications"] is not None
            assert deg_clip["embedding"] is None and deg_clip["embedding_dim"] is None
            assert deg_clip["timings_ms"]["clip_image_ms"] is None

            fake.loaded_slots = {"resnet50", "clip_image"}  # yolov8s missing
            code, deg_yolo = _http_json(base, "/v1/vision/scene", {"image_b64": b64_png, "include_embedding": True})
            assert code == 200
            assert deg_yolo["detections"] is None and deg_yolo["timings_ms"]["yolov8s_ms"] is None
            assert deg_yolo["classifications"] is not None and deg_yolo["embedding_dim"] == 512
            assert deg_yolo["summary"] == "scene: trolleybus (0.72)", deg_yolo["summary"]

            fake.loaded_slots = {"yolov8s", "clip_image"}  # resnet50 missing
            code, deg_res = _http_json(base, "/v1/vision/scene", {"image_b64": b64_png, "include_embedding": True})
            assert code == 200
            assert deg_res["classifications"] is None and deg_res["timings_ms"]["resnet50_ms"] is None
            assert deg_res["detections"] is not None and deg_res["embedding_dim"] == 512
            assert "person (0.91)" in deg_res["summary"] and "scene:" not in deg_res["summary"]

            # 7. All requested slots missing -> 503.
            fake.loaded_slots = set()
            code, err503 = _http_json(base, "/v1/vision/scene", {"image_b64": b64_png, "include_embedding": True})
            assert code == 503 and err503.get("hub_status") == 2, (code, err503)

            # Only clip_image loaded, but include_embedding=False -> both requested slots missing -> 503.
            fake.loaded_slots = {"clip_image"}
            code, err503_no_emb = _http_json(base, "/v1/vision/scene", {"image_b64": b64_png, "include_embedding": False})
            assert code == 503 and err503_no_emb.get("hub_status") == 2, (code, err503_no_emb)

            fake.loaded_slots = {"yolov8s", "resnet50", "clip_image"}

            # 8. Invalid inputs -> 400.
            bad_json_cases = [
                {"image_b64": "!!!not-valid-base64!!!"},
                {"image_b64": base64.b64encode(b"not an image").decode("ascii")},
                {"image_b64": ""},
                {},
                {"image_b64": b64_png, "conf": -0.1},
                {"image_b64": b64_png, "conf": 1.5},
                {"image_b64": b64_png, "conf": True},
                {"image_b64": b64_png, "top_k": 0},
                {"image_b64": b64_png, "top_k": True},
                {"image_b64": b64_png, "include_embedding": "yes"},
            ]
            for bad in bad_json_cases:
                code, _ = _http_json(base, "/v1/vision/scene", bad)
                assert code == 400, f"expected 400 for {bad}, got {code}"

            # Raw invalid image bytes -> 400.
            code, _, _ = _http_request(
                base,
                "/v1/vision/scene",
                data=b"definitely not an image",
                headers={"Content-Type": "image/png"},
            )
            assert code == 400, f"expected 400 for invalid raw image, got {code}"

            # Oversized (> 16 MiB) raw image and JSON base64 -> 400.
            oversized = b"\x00" * (16 * 1024 * 1024 + 1)
            code, _, _ = _http_request(
                base,
                "/v1/vision/scene",
                data=oversized,
                headers={"Content-Type": "application/octet-stream"},
            )
            assert code == 400, f"expected 400 for >16 MiB raw payload, got {code}"

            oversized_b64 = base64.b64encode(oversized).decode("ascii")
            code, _ = _http_json(base, "/v1/vision/scene", {"image_b64": oversized_b64})
            assert code == 400, f"expected 400 for >16 MiB base64 payload, got {code}"

            # Concurrent requests test thread-safety of HTTP request counters.
            before_health = dict((ep, cnt) for ep, st, cnt in state.http_request_counts() if st == 200).get("/health", 0)
            errs: list[Exception] = []
            def _hit_health() -> None:
                try:
                    for _ in range(5):
                        c, _ = _http_json(base, "/health")
                        assert c == 200
                except Exception as exc:
                    errs.append(exc)
            workers = [threading.Thread(target=_hit_health) for _ in range(4)]
            for w in workers:
                w.start()
            for w in workers:
                w.join()
            assert not errs, f"concurrent /health errors: {errs}"
            after_health = dict((ep, cnt) for ep, st, cnt in state.http_request_counts() if st == 200).get("/health", 0)
            assert after_health - before_health == 20, f"expected +20 health counts, got {after_health - before_health}"

            # Unknown path -> 404 (counted under __unknown__ in metrics).
            code, _ = _http_json(base, "/does-not-exist-random-probe")
            assert code == 404

            # 9. GET /metrics over HTTP verifies Content-Type, format, and live request counters!
            code, hdrs, raw = _http_request(base, "/metrics")
            assert code == 200
            ct_val = next((v for k, v in hdrs.items() if k.lower() == "content-type"), "")
            assert ct_val == "text/plain; version=0.0.4; charset=utf-8", ct_val
            metrics_text = raw.decode("utf-8")
            _assert_valid_prometheus_text(metrics_text)
            assert "hailo_hub_up 1\n" in metrics_text
            assert 'hailo_hub_http_requests_total{endpoint="/health",status="200"} 21\n' in metrics_text
            assert 'hailo_hub_http_requests_total{endpoint="/v1/vision/scene",status="200"}' in metrics_text
            assert 'hailo_hub_http_requests_total{endpoint="/v1/vision/scene",status="400"}' in metrics_text
            assert 'hailo_hub_http_requests_total{endpoint="/v1/vision/scene",status="503"} 2\n' in metrics_text
            assert 'hailo_hub_http_requests_total{endpoint="__unknown__",status="404"} 1\n' in metrics_text

            # 10. Core socket unreachable -> GET /metrics MUST return 200 with hailo_hub_up 0 (never 500!).
            fake.reachable = False
            code, hdrs, raw = _http_request(base, "/metrics")
            assert code == 200, f"expected 200 on core down, got {code}"
            ct_val = next((v for k, v in hdrs.items() if k.lower() == "content-type"), "")
            assert ct_val == "text/plain; version=0.0.4; charset=utf-8", ct_val
            down_text = raw.decode("utf-8")
            _assert_valid_prometheus_text(down_text)
            assert "hailo_hub_up 0\n" in down_text
            assert 'hailo_hub_http_requests_total{endpoint="/metrics",status="200"} 1\n' in down_text
        finally:
            srv.shutdown()
            srv.server_close()
            state.close()

    print("PASS: HTTP GET /metrics & POST /v1/vision/scene integration suite")


if __name__ == "__main__":
    test_prometheus_unit_15_slots_and_escaping()
    test_http_metrics_and_vision_scene_integration()
