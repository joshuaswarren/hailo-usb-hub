#!/usr/bin/env python3
"""OpenAI/multimodal HTTP gateway on 127.0.0.1:8895 backed by hailo_hub_core."""
import argparse
import base64
import binascii
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import email.parser
import email.policy
import hashlib
import heapq
import http.client
import io
import ipaddress
import json
import math
import os
import re
import socket
import threading
import time
import unicodedata
import urllib.parse
import uuid
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from hailo_hub_client import HailoHubClient, HailoHubError
from rerank_fusion import extract_rerank_features, logits_to_scores, score_rerank_cpu

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

ROUTE_CONFIG = {
    "Qwen4-35B-A3B": {
        "endpoint": "http://127.0.0.1:8097",
        "role": "deep reasoning, architecture, math, and Remnic synthesis",
        "dflash2_prefill": True,
        "exemplars": [
            "Analyze the trade-offs of distributed consensus protocols and prove liveness under partial synchrony",
            "Synthesize our recent engineering decisions and explain the architectural root cause in depth",
            "Derive the mathematical proof and explain step by step why this optimization converges",
            "Design a multi-stage system architecture comparing memory bandwidth, latency, and fault tolerance",
            "Reflect on project history from memory and plan the strategic roadmap for next quarter",
        ],
    },
    "Inkling-2-Mini": {
        "endpoint": "http://127.0.0.1:8172",
        "role": "fast compact chat, quick summaries, and simple Q&A",
        "dflash2_prefill": False,
        "exemplars": [
            "Hi there, give me a one sentence summary of what a Unix socket is",
            "What is the capital of France and what time zone is it in",
            "Rewrite this short email to sound polite and concise",
            "Quick question: convert 72 degrees Fahrenheit to Celsius",
            "List three quick dinner ideas with chicken and rice",
        ],
    },
    "selfforge-35b": {
        "endpoint": "http://127.0.0.1:18092",
        "role": "coding, debugging, refactoring, shell tooling, and PR patches",
        "dflash2_prefill": True,
        "exemplars": [
            "Write a C++17 lock-free ring buffer and fix the race condition in this unit test",
            "Debug this Python traceback, inspect the git diff, and patch the failing CI check",
            "Implement a Rust CLI tool that parses binary frames over a Unix domain socket",
            "Refactor this SQL migration and write pytest coverage for edge cases",
            "Fix the segmentation fault in the CUDA kernel and benchmark throughput with curl",
        ],
    },
}


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class ClipBPETokenizer:
    """Zero-dependency exact CLIP BPE tokenizer matching HF tokenizer.json."""

    _PAT = re.compile(
        r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|"
        r"[a-zA-Z]+|[0-9]|[^\s a-zA-Z0-9]+",
        re.IGNORECASE,
    )

    def __init__(self, tokenizer_json_path: str, max_length: int = 77):
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab: dict[str, int] = data["model"]["vocab"]
        merges_raw = data["model"]["merges"]
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(merges_raw):
            pair = tuple(m.split(" ")) if isinstance(m, str) else tuple(m)
            self.bpe_ranks[pair] = i
        self.byte_encoder = _bytes_to_unicode()
        self.bos_id = self.vocab.get("<|startoftext|>", 49406)
        self.eos_id = self.vocab.get("<|endoftext|>", 49407)
        self.max_length = max_length
        self._cache: dict[str, list[str]] = {
            "<|startoftext|>": ["<|startoftext|>"],
            "<|endoftext|>": ["<|endoftext|>"],
        }

    def _bpe(self, token: str) -> list[str]:
        if token in self._cache:
            return self._cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        while len(word) > 1:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            best = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**9))
            if best not in self.bpe_ranks:
                break
            first, second = best
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        res = list(word)
        if len(self._cache) < 65536:
            self._cache[token] = res
        return res

    def encode(self, text: str) -> tuple[np.ndarray, int]:
        norm = unicodedata.normalize("NFC", text)
        norm = re.sub(r"\s+", " ", norm).strip().lower()
        ids = [self.bos_id]
        for tok in self._PAT.findall(norm):
            encoded = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
            for piece in self._bpe(encoded):
                tid = self.vocab.get(piece)
                if tid is not None:
                    ids.append(tid)
        if len(ids) > self.max_length - 1:
            ids = ids[: self.max_length - 1]
        ids.append(self.eos_id)
        last_token = len(ids) - 1
        if len(ids) < self.max_length:
            ids.extend([self.eos_id] * (self.max_length - len(ids)))
        return np.asarray(ids, dtype=np.int64), last_token


TINYCLIP_MODEL_NAME = "tinyclip_vit_40m_32_text_19m_laion400m_text_encoder"
SIGLIP2_MODEL_NAME = "siglip2_b_16_text_encoder"

# Keep each CMD_INFER_BATCH payload well under hailo_hub_core's 64 MiB limit
# (64 * 64*768*4 = 12 MiB for SigLIP2; 64 * 77*512*4 = 9.6 MiB for TinyCLIP).
_EMBED_MAX_BATCH = 64
_RERANK_MAX_BATCH = 512
_VISION_MAX_IMAGE_BYTES = 16 * 1024 * 1024
_VISION_MAX_IMAGE_DIM = 8192
_VISION_MAX_IMAGE_PIXELS = 33_554_432  # 32 MP cap before pixel buffer allocation
_PROM_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
_LOCAL_EMBEDDINGS_MODEL = "local-embeddings"
_LOCAL_EMBEDDINGS_MAX_BATCH = 128
_LOCAL_EMBEDDINGS_MAX_VECTOR_DIM = 65536
_LOCAL_EMBEDDINGS_DEFAULT_TIMEOUT_S = 30.0
_LOCAL_EMBEDDINGS_DEFAULT_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_KNOWN_ENDPOINTS = frozenset({
    "/health",
    "/metrics",
    "/v1/models",
    "/v1/status",
    "/v1/audio/transcriptions",
    "/v1/vision/detect",
    "/v1/vision/classify",
    "/v1/vision/embed",
    "/v1/vision/scene",
    "/v1/embeddings",
    "/v1/rerank",
    "/v1/route",
})

EMBED_MODEL_ALIASES: dict[str, str] = {
    "": "tinyclip",
    "tinyclip": "tinyclip",
    "tinyclip_text": "tinyclip",
    "tinyclip-vit-40m": "tinyclip",
    TINYCLIP_MODEL_NAME: "tinyclip",
    "siglip2": "siglip2",
    "siglip2-b-16": "siglip2",
    "siglip2_text": "siglip2",
    SIGLIP2_MODEL_NAME: "siglip2",
}

RERANK_MODEL_ALIASES: dict[str, str] = {
    "": "auto",
    "hailo-rerank": "auto",
    "rerank": "auto",
    "siglip2-rerank": "siglip2",
    "siglip2": "siglip2",
    "siglip2-b-16": "siglip2",
    "siglip2_text": "siglip2",
    "tinyclip-rerank": "tinyclip",
    "tinyclip": "tinyclip",
    "tinyclip_text": "tinyclip",
}


class LocalEmbeddingError(RuntimeError):
    """Gateway-safe local embeddings failure; never contains upstream details."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class LocalEmbeddingClient:
    """Direct OpenAI embeddings client for an explicitly configured loopback service."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        timeout_s: float = _LOCAL_EMBEDDINGS_DEFAULT_TIMEOUT_S,
        max_response_bytes: int = _LOCAL_EMBEDDINGS_DEFAULT_MAX_RESPONSE_BYTES,
    ):
        try:
            parsed = urllib.parse.urlsplit(endpoint)
            host = parsed.hostname
            port = parsed.port
        except (TypeError, ValueError) as exc:
            raise ValueError("local embeddings endpoint must be a valid http loopback URL") from exc
        is_loopback = False
        if host:
            try:
                is_loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                pass
        if (
            parsed.scheme != "http"
            or not is_loopback
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("local embeddings endpoint must be an http URL with a numeric loopback host")
        if not isinstance(model, str) or not model.strip() or len(model) > 256:
            raise ValueError("local embeddings upstream model must be a non-empty string of at most 256 characters")
        if not math.isfinite(timeout_s) or timeout_s <= 0 or timeout_s > 300:
            raise ValueError("local embeddings timeout must be greater than 0 and at most 300 seconds")
        if max_response_bytes < 1024 or max_response_bytes > 64 * 1024 * 1024:
            raise ValueError("local embeddings response limit must be between 1 KiB and 64 MiB")
        self.host = host
        self.port = port if port is not None else 80
        self.target = parsed.path or "/"
        self.model = model
        self.timeout_s = float(timeout_s)
        self.max_response_bytes = int(max_response_bytes)

    @staticmethod
    def _read_bounded(response: http.client.HTTPResponse, limit: int, timeout_s: float) -> bytes:
        chunks = []
        total = 0
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise socket.timeout("local embeddings response deadline exceeded")
            chunk = response.read(min(65536, limit - total + 1))
            if not chunk:
                return b"".join(chunks)
            total += len(chunk)
            if total > limit:
                raise LocalEmbeddingError(502, "local embeddings upstream returned an invalid response")
            chunks.append(chunk)

    def embed(self, request: dict) -> dict:
        inp = request.get("input")
        if isinstance(inp, str):
            texts = [inp]
        elif (
            isinstance(inp, list)
            and 0 < len(inp) <= _LOCAL_EMBEDDINGS_MAX_BATCH
            and all(isinstance(item, str) for item in inp)
        ):
            texts = inp
        else:
            raise LocalEmbeddingError(
                400,
                f"'input' must be a string or a list of 1-{_LOCAL_EMBEDDINGS_MAX_BATCH} strings",
            )

        # Construct a new payload: client credentials, headers, and model overrides are not forwarded.
        payload = json.dumps({"model": self.model, "input": texts}, separators=(",", ":")).encode("utf-8")
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        started = time.perf_counter()
        try:
            conn.request(
                "POST", self.target, body=payload,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
            response = conn.getresponse()
            # HTTPConnection already bounds socket operations with its configured timeout.
            raw = self._read_bounded(response, self.max_response_bytes, self.timeout_s)
            response.close()
            if response.status != 200:
                raise LocalEmbeddingError(502, "local embeddings upstream request failed")
            try:
                doc = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise LocalEmbeddingError(502, "local embeddings upstream returned an invalid response") from exc

            rows = doc.get("data") if isinstance(doc, dict) else None
            if not isinstance(rows, list) or len(rows) != len(texts):
                raise LocalEmbeddingError(502, "local embeddings upstream returned an invalid response")
            indexed: list[tuple[int, list[float]]] = []
            dim: int | None = None
            seen: set[int] = set()
            for row in rows:
                if not isinstance(row, dict) or type(row.get("index")) is not int:
                    raise LocalEmbeddingError(502, "local embeddings upstream returned an invalid response")
                index = row["index"]
                vector = row.get("embedding")
                if (
                    index < 0
                    or index >= len(texts)
                    or index in seen
                    or not isinstance(vector, list)
                    or not vector
                    or len(vector) > _LOCAL_EMBEDDINGS_MAX_VECTOR_DIM
                ):
                    raise LocalEmbeddingError(502, "local embeddings upstream returned an invalid response")
                if row.get("object", "embedding") != "embedding":
                    raise LocalEmbeddingError(502, "local embeddings upstream returned an invalid response")
                clean_vector = []
                for value in vector:
                    if type(value) not in (int, float) or not math.isfinite(value):
                        raise LocalEmbeddingError(502, "local embeddings upstream returned an invalid response")
                    clean_vector.append(float(value))
                if dim is None:
                    dim = len(clean_vector)
                elif len(clean_vector) != dim:
                    raise LocalEmbeddingError(502, "local embeddings upstream returned an invalid response")
                seen.add(index)
                indexed.append((index, clean_vector))
            if seen != set(range(len(texts))):
                raise LocalEmbeddingError(502, "local embeddings upstream returned an invalid response")
            indexed.sort(key=lambda item: item[0])

            usage = doc.get("usage", {})
            if not isinstance(usage, dict) or any(
                key in usage and (type(usage[key]) is not int or usage[key] < 0)
                for key in ("prompt_tokens", "total_tokens")
            ):
                raise LocalEmbeddingError(502, "local embeddings upstream returned an invalid response")
            return {
                "object": "list",
                "model": self.model,
                "dim": dim,
                "data": [
                    {"object": "embedding", "index": index, "embedding": vector}
                    for index, vector in indexed
                ],
                "usage": usage,
                "infer_ms": round((time.perf_counter() - started) * 1000.0, 3),
            }
        except LocalEmbeddingError:
            raise
        except Exception as exc:
            # Do not expose upstream bodies, exception text, paths, or connection metadata.
            raise LocalEmbeddingError(502, "local embeddings upstream unavailable") from exc
        finally:
            conn.close()


class TextEmbeddingCache:
    """Thread-safe bounded LRU text-embedding cache keyed by SHA-256(model, text)."""

    def __init__(self, max_entries: int = 2048):
        self.max_entries = max(0, int(max_entries))
        self._lock = threading.Lock()
        self._items: OrderedDict[bytes, tuple[np.ndarray, int]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(model: str, text: str) -> bytes:
        return hashlib.sha256(f"{model}\0{text}".encode("utf-8")).digest()

    def get(self, model: str, text: str) -> tuple[np.ndarray, int] | None:
        if self.max_entries <= 0:
            return None
        k = self._key(model, text)
        with self._lock:
            val = self._items.get(k)
            if val is None:
                self.misses += 1
                return None
            self._items.move_to_end(k)
            self.hits += 1
            return val

    def put(self, model: str, text: str, vec: np.ndarray, n_tokens: int) -> None:
        if self.max_entries <= 0:
            return
        k = self._key(model, text)
        stored = (np.asarray(vec, dtype=np.float32).copy(), int(n_tokens))
        with self._lock:
            self._items[k] = stored
            self._items.move_to_end(k)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def stats(self) -> dict:
        with self._lock:
            return {
                "size": len(self._items),
                "max_entries": self.max_entries,
                "hits": self.hits,
                "misses": self.misses,
            }


class Siglip2BPETokenizer:
    """Exact SigLIP2 (Gemma SentencePiece-BPE) tokenizer matching HF tokenizer.json.

    Uses the native ``tokenizers`` package if installed for fastest throughput,
    falling back seamlessly to a zero-dependency pure-Python BPE implementation.
    """

    def __init__(self, tokenizer_json_path: str, max_length: int = 64, *, force_pure_python: bool = False):
        self.max_length = int(max_length)
        self._fast = None
        if not force_pure_python:
            try:
                from tokenizers import Tokenizer  # type: ignore

                tok = Tokenizer.from_file(tokenizer_json_path)
                tok.enable_truncation(max_length=self.max_length)
                self._fast = tok
            except Exception:
                self._fast = None

        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        model = data["model"]
        self.vocab: dict[str, int] = model["vocab"]
        self.pad_id = int(self.vocab.get("<pad>", 0))
        self.eos_id = int(self.vocab.get("<eos>", 1))
        self.unk_id = int(self.vocab.get("<unk>", 3))
        self._normalizer = data.get("normalizer")
        self._added_tokens: dict[str, int] = {}
        for tok_entry in data.get("added_tokens", []):
            if isinstance(tok_entry, dict) and isinstance(tok_entry.get("content"), str) and "id" in tok_entry:
                self._added_tokens[tok_entry["content"]] = int(tok_entry["id"])
        if self._added_tokens:
            ordered = sorted(self._added_tokens.keys(), key=len, reverse=True)
            self._added_re: re.Pattern[str] | None = re.compile("(" + "|".join(re.escape(t) for t in ordered) + ")")
        else:
            self._added_re = None
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        if self._fast is None:
            for i, m in enumerate(model.get("merges", [])):
                pair = tuple(m.split(" ")) if isinstance(m, str) else (m[0], m[1])
                self.bpe_ranks[pair] = i

    def _apply_normalizer(self, text: str) -> str:
        norm_cfg = self._normalizer
        if norm_cfg is None:
            return text
        if isinstance(norm_cfg, dict):
            ntype = norm_cfg.get("type")
            if ntype == "Replace":
                pat = norm_cfg.get("pattern")
                if isinstance(pat, dict) and "String" in pat:
                    return text.replace(str(pat["String"]), str(norm_cfg.get("content", "")))
            elif ntype == "Sequence":
                out = text
                for step in norm_cfg.get("normalizers", []):
                    if isinstance(step, dict) and step.get("type") == "Replace":
                        pat = step.get("pattern")
                        if isinstance(pat, dict) and "String" in pat:
                            out = out.replace(str(pat["String"]), str(step.get("content", "")))
                    elif isinstance(step, dict) and step.get("type") == "Lowercase":
                        out = out.lower()
                return out
            elif ntype == "Lowercase":
                return text.lower()
        return text

    def _encode_bpe_segment(self, text: str) -> list[int]:
        if not text:
            return []
        norm = self._apply_normalizer(text)
        symbols: list[str] = []
        vocab = self.vocab
        for ch in norm:
            if ch in vocab:
                symbols.append(ch)
            else:
                for b in ch.encode("utf-8"):
                    btok = f"<0x{b:02X}>"
                    symbols.append(btok if btok in vocab else "<unk>")

        n = len(symbols)
        if n > 1 and self.bpe_ranks:
            ranks = self.bpe_ranks
            prev_idx = list(range(-1, n - 1))
            next_idx = list(range(1, n)) + [-1]
            ver = [0] * n
            alive = [True] * n
            heap: list[tuple[int, int, int, int]] = []
            for i in range(n - 1):
                r = ranks.get((symbols[i], symbols[i + 1]))
                if r is not None:
                    heapq.heappush(heap, (r, i, 0, 0))
            while heap:
                _, i, vi, vj = heapq.heappop(heap)
                if not alive[i] or ver[i] != vi:
                    continue
                j = next_idx[i]
                if j == -1 or not alive[j] or ver[j] != vj:
                    continue
                symbols[i] = symbols[i] + symbols[j]
                ver[i] += 1
                alive[j] = False
                nj = next_idx[j]
                next_idx[i] = nj
                if nj != -1:
                    prev_idx[nj] = i
                    rn = ranks.get((symbols[i], symbols[nj]))
                    if rn is not None:
                        heapq.heappush(heap, (rn, i, ver[i], ver[nj]))
                pi = prev_idx[i]
                if pi != -1:
                    rp = ranks.get((symbols[pi], symbols[i]))
                    if rp is not None:
                        heapq.heappush(heap, (rp, pi, ver[pi], ver[i]))
            out_syms: list[str] = []
            cur = 0
            while cur != -1:
                if alive[cur]:
                    out_syms.append(symbols[cur])
                cur = next_idx[cur]
            symbols = out_syms

        return [vocab.get(s, self.unk_id) for s in symbols]

    def _encode_pure(self, text: str) -> tuple[np.ndarray, int]:
        ids: list[int] = []
        if self._added_re is not None and text:
            for part in self._added_re.split(text):
                if not part:
                    continue
                special_id = self._added_tokens.get(part)
                if special_id is not None:
                    ids.append(special_id)
                else:
                    ids.extend(self._encode_bpe_segment(part))
        else:
            ids.extend(self._encode_bpe_segment(text))

        if len(ids) > self.max_length - 1:
            ids = ids[: self.max_length - 1]
        ids.append(self.eos_id)
        n_tokens = len(ids)
        if len(ids) < self.max_length:
            ids.extend([self.pad_id] * (self.max_length - len(ids)))
        return np.asarray(ids, dtype=np.int64), n_tokens

    def encode(self, text: str) -> tuple[np.ndarray, int]:
        if self._fast is not None:
            enc = self._fast.encode(text)
            raw_ids = list(enc.ids)
            mask = list(enc.attention_mask)
            if len(raw_ids) > self.max_length:
                raw_ids = raw_ids[: self.max_length - 1] + [self.eos_id]
                n_tokens = self.max_length
            else:
                n_tokens = min(self.max_length, int(sum(mask)))
                if len(raw_ids) < self.max_length:
                    raw_ids.extend([self.pad_id] * (self.max_length - len(raw_ids)))
            return np.asarray(raw_ids, dtype=np.int64), n_tokens
        return self._encode_pure(text)


def _embed_texts_cached(
    cache: TextEmbeddingCache | None,
    backend_name: str,
    dim: int,
    texts: list[str],
    compute_misses_fn,
) -> tuple[np.ndarray, list[int], int, int]:
    """Deduplicate + LRU-cache text embeddings; compute only unique misses in one batch."""
    n = len(texts)
    if n == 0:
        return np.zeros((0, dim), dtype=np.float32), [], 0, 0

    vecs: list[np.ndarray | None] = [None] * n
    tok_counts = [0] * n
    miss_by_text: dict[str, list[int]] = {}
    unique_misses: list[str] = []
    cache_hits = 0

    for idx, txt in enumerate(texts):
        cached = cache.get(backend_name, txt) if cache is not None else None
        if cached is not None:
            vecs[idx] = cached[0]
            tok_counts[idx] = cached[1]
            cache_hits += 1
        else:
            if txt not in miss_by_text:
                miss_by_text[txt] = []
                unique_misses.append(txt)
            else:
                cache_hits += 1
            miss_by_text[txt].append(idx)

    infer_us = 0
    if unique_misses:
        miss_vecs, miss_counts, infer_us = compute_misses_fn(unique_misses)
        for m_i, txt in enumerate(unique_misses):
            vec = miss_vecs[m_i]
            nt = miss_counts[m_i]
            if cache is not None:
                cache.put(backend_name, txt, vec, nt)
            for idx in miss_by_text[txt]:
                vecs[idx] = vec
                tok_counts[idx] = nt

    mat = np.stack([v for v in vecs if v is not None], axis=0).astype(np.float32, copy=False)
    return mat, tok_counts, infer_us, cache_hits


class Siglip2Embedder:
    """CPU token embedding lookup + Hailo-10H SigLIP2-B/16 (768-dim) + L2 norm."""

    model_id = SIGLIP2_MODEL_NAME
    backend_name = "siglip2"
    dim = 768
    max_length = 64

    def __init__(
        self,
        tok_dir: str,
        hub: HailoHubClient,
        slot: str = "siglip2_text",
        cache: TextEmbeddingCache | None = None,
    ):
        self.hub = hub
        self.slot = slot
        self.cache = cache
        self.tokenizer = Siglip2BPETokenizer(os.path.join(tok_dir, "tokenizer.json"), max_length=self.max_length)
        npy_path = os.path.join(tok_dir, "token_embedding.npy")
        npz_path = os.path.join(tok_dir, "weights.npz")
        if os.path.isfile(npy_path):
            self.token_embedding = np.load(npy_path, mmap_mode="r")
        elif os.path.isfile(npz_path):
            w = np.load(npz_path)
            self.token_embedding = w["token_embedding"]
        else:
            raise FileNotFoundError(f"Neither token_embedding.npy nor weights.npz found in {tok_dir}")
        if self.token_embedding.ndim != 2 or self.token_embedding.shape[1] != self.dim:
            raise ValueError(f"Expected (*, {self.dim}) token_embedding, got {self.token_embedding.shape}")

    def _compute_misses(self, texts: list[str]) -> tuple[list[np.ndarray], list[int], int]:
        vecs: list[np.ndarray] = []
        tok_counts: list[int] = []
        total_us = 0
        for off in range(0, len(texts), _EMBED_MAX_BATCH):
            chunk = texts[off : off + _EMBED_MAX_BATCH]
            frames: list[bytes] = []
            for txt in chunk:
                ids, n_toks = self.tokenizer.encode(txt)
                # Lookup [64, 768] little-endian float32; HEF adds position_embedding at /model/embeddings/Add.
                in_emb = np.asarray(self.token_embedding[ids], dtype="<f4")
                frames.append(np.ascontiguousarray(in_emb, dtype="<f4").tobytes())
                tok_counts.append(n_toks)
            raw_out, chunk_us = (
                self.hub.infer(self.slot, frames[0])
                if len(frames) == 1
                else self.hub.infer_batch(self.slot, frames)
            )
            total_us += chunk_us
            out_mat = np.frombuffer(raw_out, dtype="<f4").reshape(len(chunk), self.dim).copy()
            for row in out_mat:
                norm = float(np.linalg.norm(row))
                vecs.append((row / norm if norm > 1e-12 else row).astype(np.float32, copy=False))
        return vecs, tok_counts, total_us

    def embed_batch(self, texts: list[str]) -> tuple[np.ndarray, list[int], int, int]:
        return _embed_texts_cached(self.cache, self.backend_name, self.dim, texts, self._compute_misses)

    def embed(self, text: str) -> tuple[np.ndarray, int, int]:
        mat, counts, infer_us, _ = self.embed_batch([text])
        return mat[0], counts[0], infer_us


class TinyClipEmbedder:
    """CPU token embedding lookup + Hailo-10H transformer + projection + L2 norm."""

    model_id = TINYCLIP_MODEL_NAME
    backend_name = "tinyclip"
    dim = 512
    max_length = 77

    def __init__(
        self,
        tok_dir: str,
        hub: HailoHubClient,
        slot: str = "tinyclip_text",
        use_final_ln: bool = True,
        cache: TextEmbeddingCache | None = None,
    ):
        self.hub = hub
        self.slot = slot
        self.use_final_ln = use_final_ln
        self.cache = cache
        self.tokenizer = ClipBPETokenizer(os.path.join(tok_dir, "tokenizer.json"), max_length=self.max_length)
        w = np.load(os.path.join(tok_dir, "weights.npz"))
        self.token_embedding = w["token_embedding"]  # float16 [49408, 512]
        self.ln_w = w["final_ln_weight"].astype(np.float32)
        self.ln_b = w["final_ln_bias"].astype(np.float32)
        self.text_projection = w["text_projection"].astype(np.float32)  # [512, 512]

    def _project_hidden(self, hidden: np.ndarray, last_token: int) -> np.ndarray:
        vec = hidden[last_token].copy()
        if self.use_final_ln:
            mean = vec.mean()
            var = ((vec - mean) ** 2).mean()
            vec = (vec - mean) / np.sqrt(var + 1e-5) * self.ln_w + self.ln_b
        proj = vec @ self.text_projection.T
        norm = float(np.linalg.norm(proj))
        if norm > 1e-12:
            proj = proj / norm
        return proj.astype(np.float32)

    def _compute_misses(self, texts: list[str]) -> tuple[list[np.ndarray], list[int], int]:
        vecs: list[np.ndarray] = []
        tok_counts: list[int] = []
        total_us = 0
        for off in range(0, len(texts), _EMBED_MAX_BATCH):
            chunk = texts[off : off + _EMBED_MAX_BATCH]
            frames: list[bytes] = []
            last_tokens: list[int] = []
            for txt in chunk:
                ids, last_tok = self.tokenizer.encode(txt)
                # Lookup [77, 512] little-endian float32; HEF adds position_embedding at /embeddings/Add.
                in_emb = np.asarray(self.token_embedding[ids], dtype="<f4")
                frames.append(np.ascontiguousarray(in_emb, dtype="<f4").tobytes())
                last_tokens.append(last_tok)
            raw_out, chunk_us = (
                self.hub.infer(self.slot, frames[0])
                if len(frames) == 1
                else self.hub.infer_batch(self.slot, frames)
            )
            total_us += chunk_us
            hidden_batch = np.frombuffer(raw_out, dtype="<f4").reshape(len(chunk), self.max_length, self.dim)
            for i, lt in enumerate(last_tokens):
                vecs.append(self._project_hidden(hidden_batch[i], lt))
                tok_counts.append(lt + 1)
        return vecs, tok_counts, total_us

    def embed_batch(self, texts: list[str]) -> tuple[np.ndarray, list[int], int, int]:
        return _embed_texts_cached(self.cache, self.backend_name, self.dim, texts, self._compute_misses)

    def embed(self, text: str) -> tuple[np.ndarray, int, int]:
        mat, counts, infer_us, _ = self.embed_batch([text])
        return mat[0], counts[0], infer_us


class SemanticRouter:
    """Lazy Hailo-10H centroid router for Spark's live LLM endpoints."""

    def __init__(self, embedder: TinyClipEmbedder):
        self.embedder = embedder
        self._lock = threading.Lock()
        self._centroids: dict[str, np.ndarray] | None = None

    def _ensure_centroids(self) -> dict[str, np.ndarray]:
        if self._centroids is not None:
            return self._centroids
        with self._lock:
            if self._centroids is not None:
                return self._centroids
            centroids = {}
            for name, cfg in ROUTE_CONFIG.items():
                vecs = [self.embedder.embed(ex)[0] for ex in cfg["exemplars"]]
                c = np.mean(vecs, axis=0)
                n = float(np.linalg.norm(c))
                centroids[name] = (c / n) if n > 1e-12 else c
            self._centroids = centroids
            return centroids

    def route(self, prompt: str) -> dict:
        centroids = self._ensure_centroids()
        vec, n_toks, infer_us = self.embedder.embed(prompt)
        scores = {name: float(np.dot(vec, c)) for name, c in centroids.items()}
        temp = 0.07
        max_s = max(scores.values())
        exps = {k: math.exp((v - max_s) / temp) for k, v in scores.items()}
        denom = sum(exps.values())
        probs = {k: round(v / denom, 4) for k, v in exps.items()}
        best = max(scores, key=scores.get)
        cfg = ROUTE_CONFIG[best]
        word_count = len(prompt.split())
        dflash2 = bool(cfg["dflash2_prefill"] or word_count >= 40)
        return {
            "route": best,
            "endpoint": cfg["endpoint"],
            "role": cfg["role"],
            "confidence": probs[best],
            "probabilities": probs,
            "scores": {k: round(v, 5) for k, v in scores.items()},
            "dflash2_prefill": dflash2,
            "prompt_tokens": n_toks,
            "infer_ms": round(infer_us / 1000.0, 3),
        }


def decode_audio_to_16k_f32(raw: bytes, fmt: str = "auto", sample_rate: int = 16000) -> tuple[bytes, float]:
    """Decode WAV or raw f32 into 16 kHz mono float32 PCM in [-1.0, 1.0)."""
    is_wav = (fmt == "wav") or (fmt == "auto" and len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE")
    if is_wav:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sw == 1:
            pcm = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sw == 2:
            pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 3:
            b = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
            v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
            v = np.where(v >= 0x800000, v - 0x1000000, v)
            pcm = v.astype(np.float32) / 8388608.0
        elif sw == 4:
            pcm = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw}")
        if n_ch > 1:
            pcm = pcm.reshape(-1, n_ch).mean(axis=1)
        sample_rate = sr
    else:
        if len(raw) == 0 or (len(raw) % 4) != 0:
            raise ValueError("Raw audio must be non-empty little-endian float32 (multiple of 4 bytes)")
        pcm = np.frombuffer(raw, dtype=np.float32).copy()

    if sample_rate != 16000 and pcm.size > 1:
        target_len = max(1, int(round(pcm.size * 16000.0 / float(sample_rate))))
        x_old = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        pcm = np.interp(x_new, x_old, pcm).astype(np.float32)

    pcm = np.clip(pcm, -1.0, 1.0).astype("<f4", copy=False)
    return pcm.tobytes(), float(pcm.size) / 16000.0


def letterbox_rgb(img: Image.Image, size: int = 640) -> tuple[bytes, dict]:
    if img.mode != "RGB":
        img = img.convert("RGB")
    orig_w, orig_h = img.size
    scale = min(size / orig_w, size / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    arr = np.asarray(canvas, dtype=np.uint8)
    meta = {"orig_w": orig_w, "orig_h": orig_h, "scale": scale, "pad_x": pad_x, "pad_y": pad_y, "size": size}
    return np.ascontiguousarray(arr).tobytes(), meta


def center_crop_rgb(img: Image.Image, size: int = 224) -> bytes:
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = img.crop((left, top, left + side, top + side))
    resized = cropped.resize((size, size), Image.BICUBIC)
    return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8)).tobytes()


def _load_imagenet_labels(path: str | None = None) -> list[str]:
    candidates = [path or "", os.environ.get("HAILO_HUB_IMAGENET_LABELS", "")]
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.extend([
        os.path.join(here, "imagenet_labels.txt"),
        os.path.join(here, "imagenet_classes.json"),
    ])
    for cand in candidates:
        if not cand or not os.path.isfile(cand):
            continue
        try:
            with open(cand, "r", encoding="utf-8") as f:
                if cand.endswith(".json"):
                    data = json.load(f)
                    if isinstance(data, list) and all(isinstance(x, str) for x in data):
                        return data
                else:
                    lines = [line.strip() for line in f if line.strip()]
                    if lines:
                        return lines
        except OSError:
            continue
    return []


def _imagenet_label(class_id: int, labels: list[str]) -> str:
    return labels[class_id] if 0 <= class_id < len(labels) else f"class_{class_id}"


def _normalize_embedding(raw_out: bytes) -> np.ndarray:
    vec = np.frombuffer(raw_out, dtype="<f4").copy()
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm
    return vec


def _build_scene_summary(detections: list[dict] | None, classifications: list[dict] | None) -> str:
    parts: list[str] = []
    if detections:
        parts.append(", ".join(f"{d['label']} ({d['score']:.2f})" for d in detections[:5]))
    if classifications:
        top = classifications[0]
        parts.append(f"scene: {top['label']} ({top['score']:.2f})")
    return "; ".join(parts) if parts else "no detections"


def _prom_escape(val: str) -> str:
    return str(val).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _prom_num(val: float | int) -> str:
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, int):
        return str(val)
    f = float(val)
    if not math.isfinite(f):
        return "NaN"
    return f"{f:.6f}".rstrip("0").rstrip(".") or "0"


def render_prometheus_metrics(state: "HubGatewayState") -> str:
    """Render Prometheus text exposition format (0.0.4); never raises on core socket faults."""
    try:
        st = state.hub.list_slots()
    except Exception:
        st = None

    lines: list[str] = [
        "# HELP hailo_hub_up Whether hailo-hub-core is reachable over its Unix socket (1=up, 0=down).",
        "# TYPE hailo_hub_up gauge",
        f"hailo_hub_up {1 if st is not None else 0}",
    ]

    if isinstance(st, dict):
        uptime = st.get("uptime_s")
        if isinstance(uptime, (int, float)) and not isinstance(uptime, bool) and math.isfinite(uptime):
            lines.extend([
                "# HELP hailo_hub_uptime_seconds Core daemon uptime in seconds.",
                "# TYPE hailo_hub_uptime_seconds gauge",
                f"hailo_hub_uptime_seconds {_prom_num(uptime)}",
            ])

        slots_map = st.get("slots") if isinstance(st.get("slots"), dict) else {}
        whisper = st.get("whisper") if isinstance(st.get("whisper"), dict) else None
        models_loaded = len(slots_map) + (1 if whisper and whisper.get("loaded") else 0)
        lines.extend([
            "# HELP hailo_hub_models_loaded Number of loaded HEF slots plus Whisper when loaded.",
            "# TYPE hailo_hub_models_loaded gauge",
            f"hailo_hub_models_loaded {models_loaded}",
        ])

        temp_c = st.get("temp_c")
        lines.extend([
            "# HELP hailo_hub_temperature_celsius Hailo-10H die temperature in Celsius.",
            "# TYPE hailo_hub_temperature_celsius gauge",
        ])
        if isinstance(temp_c, dict):
            for sensor in ("ts0", "ts1"):
                tv = temp_c.get(sensor)
                if isinstance(tv, (int, float)) and not isinstance(tv, bool) and math.isfinite(tv):
                    lines.append(f'hailo_hub_temperature_celsius{{sensor="{sensor}"}} {_prom_num(tv)}')

        slot_entries: list[tuple[str, dict]] = [
            (name, info) for name, info in sorted(slots_map.items()) if isinstance(info, dict)
        ]
        if whisper is not None and "whisper" not in slots_map:
            slot_entries.append(("whisper", whisper))

        lines.extend([
            "# HELP hailo_hub_slot_inferences_total Total completed inferences per model slot.",
            "# TYPE hailo_hub_slot_inferences_total counter",
        ])
        for name, info in slot_entries:
            cnt = info.get("count", 0)
            if isinstance(cnt, (int, float)) and not isinstance(cnt, bool) and math.isfinite(cnt):
                lines.append(f'hailo_hub_slot_inferences_total{{slot="{_prom_escape(name)}"}} {int(cnt)}')

        lines.extend([
            "# HELP hailo_hub_slot_latency_microseconds Per-slot inference latency statistics in microseconds.",
            "# TYPE hailo_hub_slot_latency_microseconds gauge",
        ])
        for name, info in slot_entries:
            esc = _prom_escape(name)
            for stat_name, field in (("mean", "mean_us"), ("p50", "p50_us"), ("p95", "p95_us")):
                lv = info.get(field)
                if isinstance(lv, (int, float)) and not isinstance(lv, bool) and math.isfinite(lv):
                    lines.append(
                        f'hailo_hub_slot_latency_microseconds{{slot="{esc}",stat="{stat_name}"}} {_prom_num(lv)}'
                    )

    cache_st = state.embed_cache.stats()
    lines.extend([
        "# HELP hailo_hub_embed_cache_hits_total Text embedding LRU cache hits.",
        "# TYPE hailo_hub_embed_cache_hits_total counter",
        f"hailo_hub_embed_cache_hits_total {int(cache_st['hits'])}",
        "# HELP hailo_hub_embed_cache_misses_total Text embedding LRU cache misses.",
        "# TYPE hailo_hub_embed_cache_misses_total counter",
        f"hailo_hub_embed_cache_misses_total {int(cache_st['misses'])}",
        "# HELP hailo_hub_embed_cache_entries Current number of entries stored in the text embedding LRU cache.",
        "# TYPE hailo_hub_embed_cache_entries gauge",
        f"hailo_hub_embed_cache_entries {int(cache_st['size'])}",
        "# HELP hailo_hub_http_requests_total Total HTTP requests served by endpoint and status code.",
        "# TYPE hailo_hub_http_requests_total counter",
    ])
    for endpoint, status, count in state.http_request_counts():
        lines.append(
            f'hailo_hub_http_requests_total{{endpoint="{_prom_escape(endpoint)}",status="{status}"}} {count}'
        )
    return "\n".join(lines) + "\n"


def parse_hailo_nms_by_class(raw: bytes, num_classes: int, score_thresh: float, lb: dict) -> list[dict]:
    """Parse packed HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS float32 output."""
    floats = np.frombuffer(raw, dtype="<f4")
    n_floats = floats.size
    idx = 0
    dets = []
    size = lb["size"]
    pad_x, pad_y, scale = lb["pad_x"], lb["pad_y"], lb["scale"]
    orig_w, orig_h = lb["orig_w"], lb["orig_h"]
    for cls_id in range(num_classes):
        if idx >= n_floats:
            break
        cnt = int(round(float(floats[idx])))
        idx += 1
        if cnt < 0 or idx + cnt * 5 > n_floats:
            break
        for _ in range(cnt):
            y_min, x_min, y_max, x_max, score = (
                float(floats[idx]),
                float(floats[idx + 1]),
                float(floats[idx + 2]),
                float(floats[idx + 3]),
                float(floats[idx + 4]),
            )
            idx += 5
            if score < score_thresh:
                continue
            px1 = max(0.0, min(float(orig_w), (x_min * size - pad_x) / scale))
            py1 = max(0.0, min(float(orig_h), (y_min * size - pad_y) / scale))
            px2 = max(0.0, min(float(orig_w), (x_max * size - pad_x) / scale))
            py2 = max(0.0, min(float(orig_h), (y_max * size - pad_y) / scale))
            dets.append({
                "class_id": cls_id,
                "label": COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id),
                "score": round(score, 4),
                "bbox_xyxy": [round(px1, 1), round(py1, 1), round(px2, 1), round(py2, 1)],
                "bbox_norm_yxyx": [round(y_min, 4), round(x_min, 4), round(y_max, 4), round(x_max, 4)],
            })
    dets.sort(key=lambda d: d["score"], reverse=True)
    return dets


def parse_multipart(content_type: str, body: bytes) -> dict[str, bytes]:
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw_msg)
    fields: dict[str, bytes] = {}
    if msg.is_multipart():
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if name:
                fields[name] = part.get_payload(decode=True) or b""
    return fields


def _has_siglip2_assets(tok_dir: str | None) -> bool:
    if not tok_dir:
        return False
    return os.path.isfile(os.path.join(tok_dir, "tokenizer.json")) and (
        os.path.isfile(os.path.join(tok_dir, "token_embedding.npy"))
        or os.path.isfile(os.path.join(tok_dir, "weights.npz"))
    )


class HubGatewayState:
    def __init__(
        self,
        sock_path: str,
        tok_dir: str,
        use_final_ln: bool = True,
        siglip2_tok_dir: str | None = None,
        embed_cache_size: int = 2048,
        rerank_slot: str = "rerank_fusion",
        imagenet_labels_path: str | None = None,
        local_embedding_client: LocalEmbeddingClient | None = None,
    ):
        self.hub = HailoHubClient(sock_path)
        self.local_embedding_client = local_embedding_client
        self.embed_cache = TextEmbeddingCache(max_entries=embed_cache_size)
        self.rerank_slot = rerank_slot
        self.imagenet_labels = _load_imagenet_labels(imagenet_labels_path)
        self._http_req_lock = threading.Lock()
        self._http_req_counts: dict[tuple[str, int], int] = {}
        # Fixed pool bounds persistent thread-local HailoHubClient sockets (zero fd leaks).
        self._scene_pool = ThreadPoolExecutor(max_workers=12, thread_name_prefix="vision-scene")
        self.embedder: TinyClipEmbedder | None = None
        self.siglip2_embedder: Siglip2Embedder | None = None
        self.router: SemanticRouter | None = None
        if tok_dir and os.path.isfile(os.path.join(tok_dir, "tokenizer.json")) and os.path.isfile(os.path.join(tok_dir, "weights.npz")):
            self.embedder = TinyClipEmbedder(
                tok_dir,
                self.hub,
                slot="tinyclip_text",
                use_final_ln=use_final_ln,
                cache=self.embed_cache,
            )
            self.router = SemanticRouter(self.embedder)
        if _has_siglip2_assets(siglip2_tok_dir):
            self.siglip2_embedder = Siglip2Embedder(
                siglip2_tok_dir,  # type: ignore[arg-type]
                self.hub,
                slot="siglip2_text",
                cache=self.embed_cache,
            )

    def record_http_request(self, endpoint: str, status: int) -> None:
        ep = endpoint if endpoint in _KNOWN_ENDPOINTS else "__unknown__"
        key = (ep, int(status))
        with self._http_req_lock:
            self._http_req_counts[key] = self._http_req_counts.get(key, 0) + 1

    def http_request_counts(self) -> list[tuple[str, int, int]]:
        with self._http_req_lock:
            return [(ep, st, cnt) for (ep, st), cnt in sorted(self._http_req_counts.items())]

    def close(self) -> None:
        self._scene_pool.shutdown(wait=True)
        close_fn = getattr(self.hub, "close", None)
        if callable(close_fn):
            close_fn()

    def get_embedder(self, model_name: str | None) -> tuple[TinyClipEmbedder | Siglip2Embedder | None, str]:
        raw = "" if model_name is None else str(model_name).strip()
        key = EMBED_MODEL_ALIASES.get(raw.lower())
        if key is None:
            raise ValueError(
                f"unsupported embedding model {model_name!r}; expected one of: tinyclip, siglip2, siglip2-b-16, siglip2_text"
            )
        if key == "siglip2":
            return self.siglip2_embedder, "siglip2"
        return self.embedder, "tinyclip"


def make_handler(state: HubGatewayState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            print(f"[hailo-hub-api] {self.address_string()} {fmt % args}", flush=True)

        def finish(self):
            try:
                super().finish()
            finally:
                close_fn = getattr(state.hub, "close_thread_socket", None)
                if callable(close_fn):
                    close_fn()

        def _write_response(self, code: int, content_type: str, body: bytes):
            endpoint = getattr(self, "_endpoint", "__unknown__")
            state.record_http_request(endpoint, code)
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self._write_response(code, "application/json", body)

        def _send_text(self, code: int, content_type: str, text: str):
            self._write_response(code, content_type, text.encode("utf-8"))

        def _read_body(self) -> bytes:
            n = int(self.headers.get("Content-Length", "0"))
            if n < 0 or n > 64 * 1024 * 1024:
                raise ValueError("Content-Length out of bounds")
            return self.rfile.read(n) if n > 0 else b""

        def _extract_image(self, body: bytes, *, max_bytes: int | None = None) -> tuple[Image.Image, dict]:
            ct = (self.headers.get("Content-Type") or "").lower()
            opts: dict = {}
            if ct.startswith("multipart/form-data"):
                fields = parse_multipart(self.headers.get("Content-Type", ""), body)
                img_bytes = fields.get("image") or fields.get("file")
                if not img_bytes:
                    raise ValueError("multipart body missing 'image' or 'file' field")
                for k in ("threshold", "conf", "top_k", "include_embedding"):
                    if k in fields:
                        opts[k] = fields[k].decode("utf-8").strip()
            elif ct.startswith("application/json"):
                j = json.loads(body.decode("utf-8"))
                if not isinstance(j, dict):
                    raise ValueError("request body must be a JSON object")
                b64 = j.get("image_b64") or j.get("image")
                if not b64:
                    raise ValueError("JSON body missing 'image_b64'")
                if not isinstance(b64, str):
                    raise ValueError("'image_b64' must be a base64 string")
                if "," in b64 and b64.startswith("data:"):
                    b64 = b64.split(",", 1)[1]
                b64 = "".join(b64.split())
                if max_bytes is not None and len(b64) > ((max_bytes + 2) // 3) * 4:
                    raise ValueError(f"image payload exceeds {max_bytes} bytes")
                try:
                    img_bytes = base64.b64decode(b64, validate=True)
                except (binascii.Error, ValueError) as exc:
                    raise ValueError(f"invalid base64 image payload: {exc}") from exc
                opts = j
            else:
                img_bytes = body
            if not img_bytes:
                raise ValueError("empty image payload")
            if max_bytes is not None and len(img_bytes) > max_bytes:
                raise ValueError(f"image payload exceeds {max_bytes} bytes")
            try:
                img = Image.open(io.BytesIO(img_bytes))
                w, h = img.size
                if w <= 0 or h <= 0:
                    raise ValueError("image has invalid zero dimensions")
                if w > _VISION_MAX_IMAGE_DIM or h > _VISION_MAX_IMAGE_DIM:
                    raise ValueError(
                        f"image dimensions {w}x{h} exceed maximum {_VISION_MAX_IMAGE_DIM}px per side"
                    )
                if w * h > _VISION_MAX_IMAGE_PIXELS:
                    raise ValueError(
                        f"image pixel count {w * h} exceeds maximum {_VISION_MAX_IMAGE_PIXELS} pixels"
                    )
                img.load()
            except ValueError:
                raise
            except (Image.DecompressionBombError, OSError, SyntaxError) as exc:
                raise ValueError(f"invalid image payload: {exc}") from exc
            except Exception as exc:
                raise ValueError(f"invalid image payload: {exc}") from exc
            return img, opts

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            self._endpoint = parsed.path
            try:
                if parsed.path == "/health":
                    st = state.hub.list_slots()
                    slots = sorted(st.get("slots", {}).keys())
                    embed_models = []
                    if state.embedder is not None and state.embedder.slot in slots:
                        embed_models.append("tinyclip")
                    if state.siglip2_embedder is not None and state.siglip2_embedder.slot in slots:
                        embed_models.append("siglip2")
                    self._send_json(200, {
                        "status": "ok",
                        "device_id": st.get("device_id"),
                        "scheduler": st.get("scheduler"),
                        "whisper_loaded": st.get("whisper", {}).get("loaded", False),
                        "slots": slots,
                        "embed_models": embed_models,
                        "rerank_ready": bool(embed_models),
                        "rerank_fusion_loaded": state.rerank_slot in slots,
                        "local_embeddings_configured": state.local_embedding_client is not None,
                        "endpoints": [
                            "GET /health",
                            "GET /metrics",
                            "GET /v1/models",
                            "GET /v1/status",
                            "POST /v1/audio/transcriptions",
                            "POST /v1/vision/detect",
                            "POST /v1/vision/classify",
                            "POST /v1/vision/embed",
                            "POST /v1/vision/scene",
                            "POST /v1/embeddings",
                            "POST /v1/rerank",
                            "POST /v1/route",
                        ],
                        "temp_c": st.get("temp_c"),
                    })
                elif parsed.path == "/metrics":
                    payload = render_prometheus_metrics(state)
                    close_fn = getattr(state.hub, "close_thread_socket", None)
                    if callable(close_fn):
                        close_fn()
                    self._send_text(200, _PROM_CONTENT_TYPE, payload)
                elif parsed.path == "/v1/models":
                    st = state.hub.list_slots()
                    slots = set(st.get("slots", {}).keys())
                    models = []
                    if state.embedder is not None:
                        models.append({
                            "id": "tinyclip",
                            "object": "model",
                            "owned_by": "hailo-hub",
                            "task": "embeddings",
                            "dim": state.embedder.dim,
                            "slot": state.embedder.slot,
                            "loaded": state.embedder.slot in slots,
                        })
                    if state.siglip2_embedder is not None:
                        models.append({
                            "id": "siglip2",
                            "object": "model",
                            "owned_by": "hailo-hub",
                            "task": "embeddings",
                            "dim": state.siglip2_embedder.dim,
                            "slot": state.siglip2_embedder.slot,
                            "aliases": ["siglip2-b-16", "siglip2_text"],
                            "loaded": state.siglip2_embedder.slot in slots,
                        })
                    if state.local_embedding_client is not None:
                        models.append({
                            "id": _LOCAL_EMBEDDINGS_MODEL,
                            "object": "model",
                            "owned_by": "hailo-hub",
                            "task": "embeddings",
                            "backend": "local",
                            "model": state.local_embedding_client.model,
                            "loaded": True,
                        })
                    if state.embedder is not None or state.siglip2_embedder is not None:
                        models.append({
                            "id": "hailo-rerank",
                            "object": "model",
                            "owned_by": "hailo-hub",
                            "task": "rerank",
                            "endpoint": "/v1/rerank",
                            "fusion_backend": "npu" if state.rerank_slot in slots else "cpu",
                            "aliases": ["siglip2-rerank", "tinyclip-rerank"],
                            "loaded": True,
                        })
                    self._send_json(200, {"object": "list", "data": models})
                elif parsed.path == "/v1/status":
                    st = state.hub.list_slots()
                    slots = set(st.get("slots", {}).keys())
                    st["routes"] = {k: {"endpoint": v["endpoint"], "role": v["role"]} for k, v in ROUTE_CONFIG.items()}
                    st["text_embedder"] = (
                        {
                            "slot": state.embedder.slot,
                            "model": TINYCLIP_MODEL_NAME,
                            "dim": state.embedder.dim,
                            "use_final_ln": state.embedder.use_final_ln,
                            "slot_loaded": state.embedder.slot in slots,
                        }
                        if state.embedder is not None
                        else {"loaded": False}
                    )
                    st["siglip2_embedder"] = (
                        {
                            "slot": state.siglip2_embedder.slot,
                            "model": SIGLIP2_MODEL_NAME,
                            "dim": state.siglip2_embedder.dim,
                            "slot_loaded": state.siglip2_embedder.slot in slots,
                        }
                        if state.siglip2_embedder is not None
                        else {"loaded": False}
                    )
                    st["embed_cache"] = state.embed_cache.stats()
                    st["local_embeddings"] = (
                        {
                            "configured": True,
                            "model": state.local_embedding_client.model,
                        }
                        if state.local_embedding_client is not None
                        else {"configured": False}
                    )
                    st["rerank"] = {
                        "endpoint": "/v1/rerank",
                        "fusion_slot": state.rerank_slot,
                        "fusion_backend": "npu" if state.rerank_slot in slots else "cpu",
                    }
                    self._send_json(200, st)
                else:
                    self._send_json(404, {"error": f"not found: {parsed.path}"})
            except Exception as exc:
                self._send_json(503, {"error": str(exc)})

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            self._endpoint = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                body = self._read_body()
                if parsed.path == "/v1/audio/transcriptions":
                    self._handle_audio(body, qs)
                elif parsed.path == "/v1/vision/detect":
                    self._handle_detect(body, qs)
                elif parsed.path == "/v1/vision/classify":
                    self._handle_classify(body, qs)
                elif parsed.path == "/v1/vision/embed":
                    self._handle_vision_embed(body)
                elif parsed.path == "/v1/vision/scene":
                    self._handle_vision_scene(body, qs)
                elif parsed.path == "/v1/embeddings":
                    self._handle_embeddings(body)
                elif parsed.path == "/v1/rerank":
                    self._handle_rerank(body)
                elif parsed.path == "/v1/route":
                    self._handle_route(body)
                else:
                    self._send_json(404, {"error": f"not found: {parsed.path}"})
            except LocalEmbeddingError as exc:
                self._send_json(exc.status, {"error": str(exc)})
            except (ValueError, wave.Error) as exc:
                self._send_json(400, {"error": str(exc)})
            except HailoHubError as exc:
                self._send_json(502, {"error": str(exc), "hub_status": exc.status})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def _handle_audio(self, body: bytes, qs: dict):
            ct = (self.headers.get("Content-Type") or "").lower()
            fmt = (qs.get("format", ["auto"])[0]).lower()
            lang = (qs.get("language", ["en"])[0]).strip()
            sr = int(qs.get("sample_rate", ["16000"])[0])
            if ct.startswith("multipart/form-data"):
                fields = parse_multipart(self.headers.get("Content-Type", ""), body)
                raw = fields.get("file") or fields.get("audio")
                if not raw:
                    raise ValueError("multipart body missing 'file'")
                if "language" in fields:
                    lang = fields["language"].decode("utf-8").strip() or "en"
                if "format" in fields:
                    fmt = fields["format"].decode("utf-8").strip().lower() or "auto"
            elif ct.startswith("application/json"):
                j = json.loads(body.decode("utf-8"))
                b64 = j.get("audio_b64") or j.get("audio")
                if not b64:
                    raise ValueError("JSON body missing 'audio_b64'")
                raw = base64.b64decode(b64)
                fmt = str(j.get("format", fmt)).lower()
                lang = str(j.get("language", lang)).strip() or "en"
                sr = int(j.get("sample_rate", sr))
            else:
                raw = body
            pcm_f32, audio_sec = decode_audio_to_16k_f32(raw, fmt=fmt, sample_rate=sr)
            text, infer_us = state.hub.whisper(pcm_f32, language=lang)
            infer_ms = infer_us / 1000.0
            rtf = (infer_ms / 1000.0) / audio_sec if audio_sec > 0 else 0.0
            self._send_json(200, {
                "text": text,
                "language": lang,
                "audio_sec": round(audio_sec, 3),
                "infer_ms": round(infer_ms, 3),
                "rtf": round(rtf, 4),
                "model": "Whisper-Base",
            })

        def _handle_detect(self, body: bytes, qs: dict):
            img, opts = self._extract_image(body)
            thresh = float(opts.get("threshold", qs.get("threshold", ["0.25"])[0]))
            raw_in, lb = letterbox_rgb(img, size=640)
            raw_out, infer_us = state.hub.infer("yolov8s", raw_in)
            dets = parse_hailo_nms_by_class(raw_out, 80, thresh, lb)
            self._send_json(200, {
                "model": "yolov8s",
                "image_size": [lb["orig_w"], lb["orig_h"]],
                "count": len(dets),
                "detections": dets,
                "infer_ms": round(infer_us / 1000.0, 3),
            })

        def _handle_classify(self, body: bytes, qs: dict):
            img, opts = self._extract_image(body)
            top_k = max(1, min(20, int(opts.get("top_k", qs.get("top_k", ["5"])[0]))))
            raw_in = center_crop_rgb(img, size=224)
            raw_out, infer_us = state.hub.infer("resnet50", raw_in)
            probs = np.frombuffer(raw_out, dtype="<f4")
            top_idx = np.argsort(probs)[::-1][:top_k]
            preds = [{"class_id": int(i), "score": round(float(probs[i]), 5)} for i in top_idx]
            self._send_json(200, {
                "model": "resnet_v1_50",
                "predictions": preds,
                "infer_ms": round(infer_us / 1000.0, 3),
            })

        def _handle_vision_embed(self, body: bytes):
            img, _ = self._extract_image(body)
            raw_in = center_crop_rgb(img, size=224)
            raw_out, infer_us = state.hub.infer("clip_image", raw_in)
            vec = _normalize_embedding(raw_out)
            self._send_json(200, {
                "model": "clip_vit_b_16_image_encoder",
                "dim": int(vec.size),
                "embedding": [round(float(x), 6) for x in vec],
                "infer_ms": round(infer_us / 1000.0, 3),
            })

        def _parse_scene_opts(self, opts: dict, qs: dict, is_json: bool) -> tuple[float, int, bool]:
            # Track whether each option came from JSON body vs string query/multipart fields.
            conf_from_json = False
            if opts.get("conf") is not None:
                raw_conf = opts["conf"]
                conf_from_json = is_json
            elif opts.get("threshold") is not None:
                raw_conf = opts["threshold"]
                conf_from_json = is_json
            else:
                raw_conf = qs.get("conf", qs.get("threshold", [None]))[0]

            if raw_conf is None:
                conf = 0.25
            elif isinstance(raw_conf, bool):
                raise ValueError("'conf' must be a number between 0.0 and 1.0")
            elif conf_from_json and not isinstance(raw_conf, (int, float)):
                raise ValueError("'conf' must be a number between 0.0 and 1.0")
            else:
                try:
                    conf = float(raw_conf)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError("'conf' must be a number between 0.0 and 1.0") from exc
            if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
                raise ValueError("'conf' must be between 0.0 and 1.0")

            top_k_from_json = False
            if opts.get("top_k") is not None:
                raw_top_k = opts["top_k"]
                top_k_from_json = is_json
            else:
                raw_top_k = qs.get("top_k", [None])[0]

            if raw_top_k is None:
                top_k = 5
            elif isinstance(raw_top_k, bool):
                raise ValueError("'top_k' must be a positive integer")
            elif top_k_from_json:
                if not isinstance(raw_top_k, int):
                    raise ValueError("'top_k' must be a positive integer")
                top_k = raw_top_k
            else:
                try:
                    top_k = int(raw_top_k)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError("'top_k' must be a positive integer") from exc
            if top_k < 1:
                raise ValueError("'top_k' must be >= 1")
            top_k = min(top_k, 20)

            inc_from_json = False
            if opts.get("include_embedding") is not None:
                raw_inc = opts["include_embedding"]
                inc_from_json = is_json
            else:
                raw_inc = qs.get("include_embedding", [None])[0]

            if raw_inc is None:
                include_embedding = True
            elif isinstance(raw_inc, bool):
                include_embedding = raw_inc
            elif isinstance(raw_inc, str) and not inc_from_json:
                low = raw_inc.strip().lower()
                if low in ("true", "1", "yes"):
                    include_embedding = True
                elif low in ("false", "0", "no"):
                    include_embedding = False
                else:
                    raise ValueError("'include_embedding' must be a boolean")
            else:
                raise ValueError("'include_embedding' must be a boolean")

            return conf, top_k, include_embedding

        def _handle_vision_scene(self, body: bytes, qs: dict):
            t_total0 = time.perf_counter()
            is_json = (self.headers.get("Content-Type") or "").lower().startswith("application/json")
            img, opts = self._extract_image(body, max_bytes=_VISION_MAX_IMAGE_BYTES)
            conf, top_k, include_embedding = self._parse_scene_opts(opts, qs, is_json=is_json)

            # Decode & resize once on CPU: 640x640 letterbox for YOLOv8s, 224x224 crop for ResNet-50 + CLIP.
            rgb = img if img.mode == "RGB" else img.convert("RGB")
            raw_640, lb = letterbox_rgb(rgb, size=640)
            raw_224 = center_crop_rgb(rgb, size=224)
            decode_ms = (time.perf_counter() - t_total0) * 1000.0

            tasks: list[tuple[str, bytes]] = [("yolov8s", raw_640), ("resnet50", raw_224)]
            if include_embedding:
                tasks.append(("clip_image", raw_224))

            def _run_slot(slot_name: str, payload: bytes) -> tuple[bytes | None, float | None, dict | None]:
                t0 = time.perf_counter()
                try:
                    out, infer_us = state.hub.infer(slot_name, payload)
                except HailoHubError as exc:
                    return None, None, {"slot": slot_name, "status": exc.status, "error": exc.message}
                except Exception as exc:
                    return None, None, {"slot": slot_name, "status": None, "error": str(exc)}
                wall_ms = (time.perf_counter() - t0) * 1000.0
                ms = (infer_us / 1000.0) if infer_us > 0 else wall_ms
                return out, round(ms, 3), None

            futures = {name: state._scene_pool.submit(_run_slot, name, buf) for name, buf in tasks}
            results = {name: fut.result() for name, fut in futures.items()}

            slot_errors = [err for _, _, err in results.values() if err is not None]
            if len(slot_errors) == len(tasks):
                all_unavailable = all(err["status"] in (2, 5) for err in slot_errors)
                hub_status = next((err["status"] for err in slot_errors if err["status"] is not None), None)
                if all_unavailable:
                    self._send_json(503, {
                        "error": "all requested vision slots unavailable in hailo-hub-core",
                        "hub_status": hub_status,
                        "slot_errors": slot_errors,
                    })
                else:
                    self._send_json(502, {
                        "error": "all requested vision slots failed in hailo-hub-core",
                        "hub_status": hub_status,
                        "slot_errors": slot_errors,
                    })
                return

            yolo_raw, yolo_ms, _ = results["yolov8s"]
            detections = parse_hailo_nms_by_class(yolo_raw, 80, conf, lb) if yolo_raw is not None else None

            res_raw, res_ms, _ = results["resnet50"]
            if res_raw is not None:
                probs = np.frombuffer(res_raw, dtype="<f4")
                top_idx = np.argsort(probs)[::-1][:top_k]
                classifications: list[dict] | None = [
                    {
                        "class_id": int(i),
                        "label": _imagenet_label(int(i), state.imagenet_labels),
                        "score": round(float(probs[i]), 5),
                    }
                    for i in top_idx
                ]
            else:
                classifications = None

            embedding: list[float] | None = None
            embedding_dim: int | None = None
            clip_ms: float | None = None
            if include_embedding:
                clip_raw, clip_ms, _ = results["clip_image"]
                if clip_raw is not None:
                    vec = _normalize_embedding(clip_raw)
                    embedding = [round(float(x), 6) for x in vec]
                    embedding_dim = int(vec.size)

            total_ms = (time.perf_counter() - t_total0) * 1000.0
            resp: dict = {
                "detections": detections,
                "classifications": classifications,
                "embedding": embedding,
                "embedding_dim": embedding_dim,
                "summary": _build_scene_summary(detections, classifications),
                "timings_ms": {
                    "decode_ms": round(decode_ms, 3),
                    "yolov8s_ms": yolo_ms,
                    "resnet50_ms": res_ms,
                    "clip_image_ms": clip_ms,
                    "total_ms": round(total_ms, 3),
                },
            }
            if slot_errors:
                resp["slot_errors"] = slot_errors
            self._send_json(200, resp)

        def _handle_embeddings(self, body: bytes):
            j = json.loads(body.decode("utf-8"))
            if not isinstance(j, dict):
                raise ValueError("request body must be a JSON object")
            if j.get("model") == _LOCAL_EMBEDDINGS_MODEL:
                if state.local_embedding_client is None:
                    raise LocalEmbeddingError(503, "local embeddings backend is not configured")
                self._send_json(200, state.local_embedding_client.embed(j))
                return
            embedder, backend = state.get_embedder(j.get("model"))
            if embedder is None:
                hint = "--siglip2-tok-dir" if backend == "siglip2" else "--tok-dir"
                self._send_json(503, {"error": f"{backend} embedder tokenizer/weights not configured ({hint})"})
                return
            inp = j.get("input")
            if isinstance(inp, str):
                texts = [inp]
            elif isinstance(inp, list) and all(isinstance(x, str) for x in inp) and len(inp) > 0:
                texts = inp
            else:
                raise ValueError("'input' must be a string or non-empty list of strings")

            try:
                vecs, tok_counts, total_us, cache_hits = embedder.embed_batch(texts)
            except HailoHubError as exc:
                if exc.status == 2:
                    self._send_json(
                        503,
                        {
                            "error": (
                                f"slot '{embedder.slot}' is not loaded in hailo-hub-core; "
                                f"load {embedder.model_id}.hef or select another embedding model"
                            ),
                            "hub_status": exc.status,
                        },
                    )
                    return
                raise

            data = [
                {
                    "object": "embedding",
                    "index": idx,
                    "embedding": [round(float(x), 6) for x in vecs[idx]],
                }
                for idx in range(len(texts))
            ]
            total_toks = sum(tok_counts)
            self._send_json(200, {
                "object": "list",
                "model": embedder.model_id,
                "dim": embedder.dim,
                "data": data,
                "usage": {"prompt_tokens": total_toks, "total_tokens": total_toks},
                "infer_ms": round(total_us / 1000.0, 3),
                "cache_hits": cache_hits,
            })

        def _handle_rerank(self, body: bytes):
            t_total0 = time.perf_counter()
            j = json.loads(body.decode("utf-8"))
            if not isinstance(j, dict):
                raise ValueError("request body must be a JSON object")

            req_model = str(j.get("model") or "hailo-rerank").strip()
            mode = RERANK_MODEL_ALIASES.get(req_model.lower())
            if mode is None:
                raise ValueError(
                    f"unsupported rerank model {req_model!r}; expected hailo-rerank, siglip2-rerank, or tinyclip-rerank"
                )

            query = j.get("query")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("'query' must be a non-empty string")

            raw_docs = j.get("documents")
            if not isinstance(raw_docs, list) or len(raw_docs) == 0:
                raise ValueError("'documents' must be a non-empty list of strings or {'text': ...} objects")

            doc_texts: list[str] = []
            doc_payloads: list[dict] = []
            for idx, item in enumerate(raw_docs):
                if isinstance(item, str):
                    doc_texts.append(item)
                    doc_payloads.append({"text": item})
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    doc_texts.append(item["text"])
                    doc_payloads.append(dict(item))
                else:
                    raise ValueError(f"documents[{idx}] must be a string or an object with a string 'text' field")

            top_n_raw = j.get("top_n")
            if top_n_raw is None:
                top_n = len(doc_texts)
            elif isinstance(top_n_raw, bool) or not isinstance(top_n_raw, int) or top_n_raw < 1:
                raise ValueError("'top_n' must be a positive integer")
            else:
                top_n = min(top_n_raw, len(doc_texts))

            return_documents = j.get("return_documents", True)
            if not isinstance(return_documents, bool):
                raise ValueError("'return_documents' must be a boolean")

            # Stage 1: Embed query + documents via NPU (auto-prefer tinyclip, fallback to siglip2).
            all_texts = [query] + doc_texts
            embed_t0 = time.perf_counter()
            embed_backend = ""
            embed_us = 0
            cache_hits = 0
            embs: np.ndarray | None = None

            if mode == "siglip2":
                if state.siglip2_embedder is None:
                    self._send_json(503, {"error": "siglip2 embedder not configured (--siglip2-tok-dir)"})
                    return
                try:
                    embs, _, embed_us, cache_hits = state.siglip2_embedder.embed_batch(all_texts)
                    embed_backend = "siglip2"
                except HailoHubError as exc:
                    if exc.status == 2:
                        self._send_json(503, {"error": "siglip2_text slot is not loaded in hailo-hub-core", "hub_status": exc.status})
                        return
                    raise
            elif mode == "tinyclip":
                if state.embedder is None:
                    self._send_json(503, {"error": "tinyclip embedder not configured (--tok-dir)"})
                    return
                try:
                    embs, _, embed_us, cache_hits = state.embedder.embed_batch(all_texts)
                    embed_backend = "tinyclip"
                except HailoHubError as exc:
                    if exc.status == 2:
                        self._send_json(503, {"error": "tinyclip_text slot is not loaded in hailo-hub-core", "hub_status": exc.status})
                        return
                    raise
            else:
                # Auto mode ("hailo-rerank"): try tinyclip first (empirically faster and higher
                # Top-1/MRR on technical RAG benchmarks), cleanly falling back to siglip2.
                if state.embedder is None and state.siglip2_embedder is None:
                    self._send_json(503, {"error": "no text embedder configured (--tok-dir or --siglip2-tok-dir)"})
                    return
                loaded_slots = set(state.hub.list_slots().get("slots", {}).keys())
                if state.embedder is not None and state.embedder.slot in loaded_slots:
                    try:
                        embs, _, embed_us, cache_hits = state.embedder.embed_batch(all_texts)
                        embed_backend = "tinyclip"
                    except HailoHubError as exc:
                        if exc.status != 2:
                            raise
                if embs is None and state.siglip2_embedder is not None and state.siglip2_embedder.slot in loaded_slots:
                    try:
                        embs, _, embed_us, cache_hits = state.siglip2_embedder.embed_batch(all_texts)
                        embed_backend = "siglip2"
                    except HailoHubError as exc:
                        if exc.status != 2:
                            raise
                if embs is None:
                    self._send_json(503, {"error": "no text embedding slot loaded in hailo-hub-core", "hub_status": 2})
                    return

            embed_wall_ms = (time.perf_counter() - embed_t0) * 1000.0
            embed_ms = (embed_us / 1000.0) if embed_us > 0 else embed_wall_ms

            # Stage 2: Extract (N, 16) hybrid semantic + lexical + identifier features.
            feats = extract_rerank_features(query, doc_texts, embs[0], embs[1:])

            # Stage 3: Score all N candidates in pipelined CMD_INFER_BATCH call(s) to rerank_fusion,
            # failing open to exact FP32 CPU MLP if rerank_fusion is not loaded.
            n_docs = len(doc_texts)
            fusion_backend = "cpu"
            fusion_ms = 0.0
            logits: np.ndarray | None = None
            try:
                chunk_logits: list[np.ndarray] = []
                fusion_us_total = 0
                for off in range(0, n_docs, _RERANK_MAX_BATCH):
                    chunk_feats = feats[off : off + _RERANK_MAX_BATCH]
                    raw_in = np.ascontiguousarray(chunk_feats, dtype="<f4").tobytes()
                    raw_out, chunk_us = state.hub.infer_batch(state.rerank_slot, raw_in, count=len(chunk_feats))
                    fusion_us_total += chunk_us
                    part = np.frombuffer(raw_out, dtype="<f4").copy()
                    if part.size != len(chunk_feats) or not np.isfinite(part).all():
                        chunk_logits = []
                        break
                    chunk_logits.append(part)
                if chunk_logits:
                    logits = np.concatenate(chunk_logits, axis=0)
                    fusion_backend = "npu"
                    fusion_ms = fusion_us_total / 1000.0
            except (HailoHubError, OSError, ValueError):
                logits = None

            if logits is None:
                ft0 = time.perf_counter()
                logits = score_rerank_cpu(feats)
                fusion_ms = (time.perf_counter() - ft0) * 1000.0
                fusion_backend = "cpu"

            scores = logits_to_scores(logits)
            ranked = sorted(range(n_docs), key=lambda idx: (-float(scores[idx]), idx))[:top_n]
            results = []
            for idx in ranked:
                entry: dict = {
                    "index": idx,
                    "relevance_score": round(float(scores[idx]), 6),
                }
                if return_documents:
                    entry["document"] = doc_payloads[idx]
                results.append(entry)

            total_ms = (time.perf_counter() - t_total0) * 1000.0
            self._send_json(200, {
                "id": f"rerank-{uuid.uuid4().hex[:16]}",
                "model": req_model,
                "results": results,
                "meta": {
                    "embed_backend": embed_backend,
                    "fusion_backend": fusion_backend,
                    "embed_ms": round(embed_ms, 3),
                    "fusion_ms": round(fusion_ms, 3),
                    "cache_hits": cache_hits,
                    "total_ms": round(total_ms, 3),
                },
            })

        def _handle_route(self, body: bytes):
            if state.router is None:
                self._send_json(503, {"error": "semantic router tokenizer/weights not configured (--tok-dir)"})
                return
            j = json.loads(body.decode("utf-8"))
            prompt = j.get("prompt")
            if not prompt and isinstance(j.get("messages"), list):
                parts = []
                for m in j["messages"]:
                    c = m.get("content", "")
                    if isinstance(c, str):
                        parts.append(c)
                prompt = "\n".join(parts).strip()
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("'prompt' (or non-empty 'messages') is required")
            res = state.router.route(prompt)
            self._send_json(200, res)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="hailo-hub HTTP/OpenAI API gateway")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8895)
    ap.add_argument("--sock", default="/tmp/hailo-hub.sock")
    ap.add_argument(
        "--tok-dir",
        default=os.environ.get("HAILO_HUB_TOK_DIR", os.path.expanduser("~/scratch/hailo-ugen300/models/tokenizers/tinyclip")),
    )
    ap.add_argument(
        "--siglip2-tok-dir",
        default=os.environ.get("HAILO_HUB_SIGLIP2_TOK_DIR", ""),
        help="SigLIP2 tokenizer directory (defaults to sibling 'siglip2' next to --tok-dir)",
    )
    ap.add_argument(
        "--embed-cache-size",
        type=int,
        default=int(os.environ.get("HAILO_HUB_EMBED_CACHE_SIZE", "2048")),
        help="Bounded LRU text-embedding cache capacity (0 disables)",
    )
    ap.add_argument(
        "--imagenet-labels",
        default=os.environ.get("HAILO_HUB_IMAGENET_LABELS", ""),
        help="Optional newline-delimited or JSON list of ImageNet-1k class labels for /v1/vision/scene",
    )
    ap.add_argument("--no-final-ln", action="store_true")
    local_group = ap.add_argument_group("optional local embeddings")
    local_group.add_argument(
        "--local-embeddings-endpoint",
        help="Direct http://127.0.0.1:PORT/v1/embeddings (or numeric IPv6 loopback) endpoint",
    )
    local_group.add_argument(
        "--local-embeddings-model",
        help="Fixed upstream model used for requests to --local-embeddings-endpoint",
    )
    local_group.add_argument(
        "--local-embeddings-timeout",
        type=float,
        default=_LOCAL_EMBEDDINGS_DEFAULT_TIMEOUT_S,
        help="Local embeddings socket timeout in seconds (default: 30)",
    )
    local_group.add_argument(
        "--local-embeddings-max-response-bytes",
        type=int,
        default=_LOCAL_EMBEDDINGS_DEFAULT_MAX_RESPONSE_BYTES,
        help="Local embeddings response byte limit (default: 16777216)",
    )
    args = ap.parse_args()

    if bool(args.local_embeddings_endpoint) != bool(args.local_embeddings_model):
        ap.error("--local-embeddings-endpoint and --local-embeddings-model must be specified together")
    local_embedding_client = None
    if args.local_embeddings_endpoint:
        try:
            local_embedding_client = LocalEmbeddingClient(
                args.local_embeddings_endpoint,
                args.local_embeddings_model,
                timeout_s=args.local_embeddings_timeout,
                max_response_bytes=args.local_embeddings_max_response_bytes,
            )
        except ValueError as exc:
            ap.error(str(exc))

    siglip2_dir = args.siglip2_tok_dir or os.path.join(os.path.dirname(os.path.abspath(args.tok_dir)), "siglip2")
    state = HubGatewayState(
        args.sock,
        args.tok_dir,
        use_final_ln=not args.no_final_ln,
        siglip2_tok_dir=siglip2_dir,
        embed_cache_size=args.embed_cache_size,
        imagenet_labels_path=args.imagenet_labels or None,
        local_embedding_client=local_embedding_client,
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    srv.daemon_threads = True
    print(f"[hailo-hub-api] Listening on http://{args.host}:{args.port} -> {args.sock}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        state.close()


if __name__ == "__main__":
    main()
