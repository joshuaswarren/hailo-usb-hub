#!/usr/bin/env python3
"""Offline mock gateway tests for the opt-in loopback embeddings adapter."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from hailo_hub_api import HubGatewayState, LocalEmbeddingClient, make_handler  # noqa: E402


class MockEmbeddingUpstream:
    def __init__(self):
        self.requests: list[dict] = []
        self.response_mode = "success"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1/embeddings"

    def _make_handler(self):
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                upstream.requests.append({
                    "path": self.path,
                    "headers": dict(self.headers.items()),
                    "json": json.loads(body),
                })
                mode = upstream.response_mode
                if mode == "sleep":
                    time.sleep(0.25)
                    mode = "success"
                if mode == "redirect":
                    self.send_response(302)
                    self.send_header("Location", upstream.endpoint + "/redirected")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if mode == "error":
                    self.send_response(500)
                    payload = b'{"error":"secret upstream diagnostic"}'
                elif mode == "bad_json":
                    self.send_response(200)
                    payload = b'not-json secret upstream diagnostic'
                else:
                    self.send_response(200)
                    rows = [
                        {"object": "embedding", "index": 1, "embedding": [0.5, -2.0]},
                        {"object": "embedding", "index": 0, "embedding": [1.25, 2]},
                    ]
                    if mode.startswith("bad_"):
                        if mode == "bad_index":
                            rows[0]["index"] = 2
                        elif mode == "bad_duplicate":
                            rows[0]["index"] = 0
                        elif mode == "bad_index_type":
                            rows[0]["index"] = True
                        elif mode == "bad_count":
                            rows = rows[:1]
                        elif mode == "bad_vector":
                            rows[0]["embedding"] = [0.5, None]
                        elif mode == "bad_boolean":
                            rows[0]["embedding"] = [0.5, True]
                        elif mode == "bad_dimensions":
                            rows[0]["embedding"] = [0.5]
                        elif mode == "bad_empty":
                            rows[0]["embedding"] = []
                        elif mode == "bad_nan":
                            payload = b'{"data":[{"index":0,"embedding":[1,NaN]},{"index":1,"embedding":[2,3]}]}'
                            self.send_header("Content-Length", str(len(payload)))
                            self.end_headers()
                            self.wfile.write(payload)
                            return
                    payload = json.dumps({
                        "object": "list",
                        "model": "wrong-upstream-name-is-ignored",
                        "data": rows,
                        "usage": {"prompt_tokens": 7, "total_tokens": 7},
                    }).encode()

                if mode == "chunked":
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    split = len(payload) // 2
                    for chunk in (payload[:split], payload[split:]):
                        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.write(b"0\r\n\r\n")
                    return
                if mode == "eof":
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(payload)
                    self.close_connection = True
                    return
                if mode in ("oversized", "oversized_eof", "oversized_chunked"):
                    payload = b'{"data":' + b" " * 4096 + b"[]}"
                    if mode == "oversized_chunked":
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()
                        self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n")
                    elif mode == "oversized_eof":
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(payload)
                        self.close_connection = True
                    else:
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                    return
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        return Handler

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class NoHailoHub:
    def __getattr__(self, name):
        # Handler/state cleanup is safe with no Hailo socket; all actual hub calls fail.
        if name in ("close_thread_socket", "close"):
            return lambda: None
        raise AssertionError(f"local embeddings must not access Hailo: {name}")


def _request(base: str, payload: dict, *, authorization: bool = False) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"}
    if authorization:
        headers.update({"Authorization": "Bearer client-secret", "X-Api-Key": "another-secret"})
    req = urllib.request.Request(base + "/v1/embeddings", data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=3) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def _assert_generic_error(status: int, response: dict, expected: int = 502):
    assert status == expected, (status, response)
    assert response in (
        {"error": "local embeddings upstream returned an invalid response"},
        {"error": "local embeddings upstream request failed"},
        {"error": "local embeddings upstream unavailable"},
    ), response
    assert "secret" not in json.dumps(response)


def test_local_embeddings_gateway():
    upstream = MockEmbeddingUpstream()
    state = HubGatewayState(
        "/tmp/no-hailo-socket-required.sock",
        tok_dir="",
        siglip2_tok_dir="",
        local_embedding_client=LocalEmbeddingClient(
            upstream.endpoint,
            "fixed-local-model",
            timeout_s=0.5,
            max_response_bytes=2048,
        ),
    )
    state.hub = NoHailoHub()
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    gateway.daemon_threads = True
    thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{gateway.server_address[1]}"
    try:
        status, response = _request(base, {
            "model": "local-embeddings",
            "input": ["first document", "second document"],
            "encoding_format": "base64",
        }, authorization=True)
        assert status == 200, (status, response)
        assert response["model"] == "fixed-local-model" and response["dim"] == 2, response
        assert [row["index"] for row in response["data"]] == [0, 1], response
        assert response["data"][0]["embedding"] == [1.25, 2.0], response
        assert response["data"][1]["embedding"] == [0.5, -2.0], response
        assert response["usage"] == {"prompt_tokens": 7, "total_tokens": 7}
        sent = upstream.requests[-1]
        assert sent["path"] == "/v1/embeddings"
        assert sent["json"] == {"model": "fixed-local-model", "input": ["first document", "second document"]}
        header_text = json.dumps(sent["headers"]).lower()
        assert "client-secret" not in header_text and "another-secret" not in header_text
        assert "authorization" not in header_text and "x-api-key" not in header_text
        response_count = len(upstream.requests)
        assert response_count == 1

        # Redirects are errors, never followed or converted into proxy requests.
        upstream.response_mode = "redirect"
        _assert_generic_error(*_request(base, {"model": "local-embeddings", "input": "one"}))
        assert len(upstream.requests) == response_count + 1

        upstream.response_mode = "error"
        _assert_generic_error(*_request(base, {"model": "local-embeddings", "input": "one"}))
        upstream.requests.clear()
        upstream.response_mode = "success"
        for bad_input in (None, [], [""] * 129, ["valid", 4], {"text": "no"}):
            status, response = _request(base, {"model": "local-embeddings", "input": bad_input})
            assert status == 400, (bad_input, status, response)

        for mode in (
            "error", "bad_json", "bad_index", "bad_duplicate", "bad_index_type",
            "bad_count", "bad_vector", "bad_boolean", "bad_dimensions", "bad_empty", "bad_nan",
            "oversized", "oversized_eof", "oversized_chunked",
        ):
            upstream.response_mode = mode
            _assert_generic_error(*_request(base, {"model": "local-embeddings", "input": "one"}))

        for mode in ("chunked", "eof"):
            upstream.response_mode = mode
            status, response = _request(base, {"model": "local-embeddings", "input": ["one", "two"]})
            assert status == 200 and len(response["data"]) == 2, (mode, status, response)

        upstream.response_mode = "sleep"
        started = time.monotonic()
        _assert_generic_error(*_request(base, {"model": "local-embeddings", "input": "one"}))
        assert time.monotonic() - started < 1.5
    finally:
        gateway.shutdown()
        gateway.server_close()
        thread.join(timeout=2)
        state.close()
        upstream.close()
    print("PASS: local embeddings mock gateway, validation, bounds, timeout, and credential isolation")


def test_opt_in_and_default_hailo_behavior():
    state = HubGatewayState("/tmp/default-hailo-path.sock", tok_dir="", siglip2_tok_dir="")
    gateway = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    gateway.daemon_threads = True
    thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{gateway.server_address[1]}"
    try:
        status, response = _request(base, {"model": "local-embeddings", "input": "one"})
        assert status == 503 and response == {"error": "local embeddings backend is not configured"}
        # No case-insensitive alias: the exact model name is the sole selector.
        status, _ = _request(base, {"model": "Local-Embeddings", "input": "one"})
        assert status == 400

        class ExistingEmbedder:
            model_id = "existing-hailo-model"
            dim = 2
            slot = "tinyclip_text"

            def embed_batch(self, texts):
                return [[1.0, 2.0] for _ in texts], [1] * len(texts), 25, 0

        state.get_embedder = lambda model: (ExistingEmbedder(), "tinyclip")
        status, response = _request(base, {"input": "existing path"})
        assert status == 200 and response["model"] == "existing-hailo-model"
        assert response["infer_ms"] == 0.025 and response["cache_hits"] == 0
    finally:
        gateway.shutdown()
        gateway.server_close()
        thread.join(timeout=2)
        state.close()
    print("PASS: opt-in local selector and unchanged default Hailo dispatch")


def test_loopback_startup_validation():
    valid = (
        "http://127.0.0.1:8000/v1/embeddings",
        "http://[::1]:8000/v1/embeddings",
    )
    for endpoint in valid:
        LocalEmbeddingClient(endpoint, "model")
    invalid = (
        "http://localhost:8000/v1/embeddings",
        "http://192.0.2.1:8000/v1/embeddings",
        "https://127.0.0.1:8000/v1/embeddings",
        "http://user:pass@127.0.0.1:8000/v1/embeddings",
        "http://127.0.0.1:8000/v1/embeddings?key=secret",
        "http://127.0.0.1:8000/v1/embeddings#fragment",
    )
    for endpoint in invalid:
        try:
            LocalEmbeddingClient(endpoint, "model")
            raise AssertionError(f"accepted invalid local endpoint: {endpoint}")
        except ValueError:
            pass
    for args in (("127.0.0.1", 0), ("127.0.0.1", -1), ("127.0.0.1", 301)):
        try:
            LocalEmbeddingClient(f"http://{args[0]}:8000", "model", timeout_s=args[1])
            raise AssertionError(f"accepted invalid timeout: {args[1]}")
        except ValueError:
            pass
    print("PASS: strict numeric loopback endpoint and startup value validation")


if __name__ == "__main__":
    test_local_embeddings_gateway()
    test_opt_in_and_default_hailo_behavior()
    test_loopback_startup_validation()
