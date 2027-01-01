#!/usr/bin/env python3
"""Unit & mock HTTP integration tests for SigLIP2-B/16 embeddings + /v1/rerank."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "scripts"))

from hailo_hub_api import (  # noqa: E402
    HubGatewayState,
    Siglip2BPETokenizer,
    Siglip2Embedder,
    TextEmbeddingCache,
    make_handler,
)
from hailo_hub_client import HailoHubClient  # noqa: E402
from rerank_fusion import (  # noqa: E402
    default_rerank_weights,
    extract_rerank_features,
    logits_to_scores,
    pack_weights_b64,
    score_rerank_cpu,
    unpack_weights_b64,
)
import prepare_siglip2_tokenizer  # noqa: E402


def _write_synthetic_siglip2_dir(dirpath: Path, vocab_size: int = 256) -> None:
    """Create a minimal deterministic SigLIP2 tokenizer.json + mmap token_embedding.npy."""
    dirpath.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3}
    idx = 4
    for b in range(256):
        tok = f"<0x{b:02X}>"
        if tok not in vocab:
            vocab[tok] = idx
            idx += 1
    for ch in "▁abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-:.,!?/\"'()":
        if ch not in vocab:
            vocab[ch] = idx
            idx += 1
    # Multi-char merges for common test words so BPE merge loop is exercised.
    merges = [
        ["c", "a"],
        ["ca", "t"],
        ["▁", "cat"],
        ["d", "o"],
        ["do", "g"],
        ["▁", "dog"],
        ["s", "o"],
        ["so", "f"],
        ["sof", "a"],
        ["▁", "sofa"],
    ]
    for a, b_tok in merges:
        merged = a + b_tok
        if merged not in vocab:
            vocab[merged] = idx
            idx += 1

    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": {
            "strategy": {"Fixed": 64},
            "direction": "Right",
            "pad_to_multiple_of": None,
            "pad_id": 0,
            "pad_type_id": 0,
            "pad_token": "<pad>",
        },
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<eos>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "<bos>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 3, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": None,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<eos>", "type_id": 0}},
            ],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<eos>", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
                {"SpecialToken": {"id": "<eos>", "type_id": 1}},
            ],
            "special_tokens": {"<eos>": {"id": "<eos>", "ids": [1], "tokens": ["<eos>"]}},
        },
        "decoder": None,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": True,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    (dirpath / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")

    rng = np.random.default_rng(12345)
    n_rows = max(vocab_size, len(vocab) + 8)
    emb = rng.normal(0.0, 0.25, (n_rows, 768)).astype(np.float16)
    emb[0] = 0.0  # <pad>
    np.save(dirpath / "token_embedding.npy", emb)


def _write_synthetic_tinyclip_dir(dirpath: Path) -> None:
    dirpath.mkdir(parents=True, exist_ok=True)
    vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1}
    idx = 2
    for ch in "abcdefghijklmnopqrstuvwxyz0123456789_-:.,!?/":
        vocab[ch] = idx
        idx += 1
        vocab[ch + "</w>"] = idx
        idx += 1
    tok_json = {"model": {"vocab": vocab, "merges": []}}
    (dirpath / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    rng = np.random.default_rng(54321)
    n_rows = idx + 16
    np.savez(
        dirpath / "weights.npz",
        token_embedding=rng.normal(0.0, 0.2, (n_rows, 512)).astype(np.float16),
        final_ln_weight=np.ones(512, dtype=np.float32),
        final_ln_bias=np.zeros(512, dtype=np.float32),
        text_projection=np.eye(512, dtype=np.float32),
    )


def test_lru_cache_collision_free_and_eviction() -> None:
    cache = TextEmbeddingCache(max_entries=2)
    v1 = np.ones(4, dtype=np.float32)
    v2 = np.full(4, 2.0, dtype=np.float32)
    v3 = np.full(4, 3.0, dtype=np.float32)

    cache.put("tinyclip", "hello", v1, 3)
    cache.put("siglip2", "hello", v2, 2)
    # Same text under different models must never collide.
    got_tc = cache.get("tinyclip", "hello")
    got_sg = cache.get("siglip2", "hello")
    assert got_tc is not None and np.allclose(got_tc[0], v1) and got_tc[1] == 3
    assert got_sg is not None and np.allclose(got_sg[0], v2) and got_sg[1] == 2

    # Adding third entry evicts LRU ("tinyclip", "hello") because "siglip2" was touched more recently.
    cache.put("siglip2", "world", v3, 2)
    assert cache.get("tinyclip", "hello") is None
    assert cache.get("siglip2", "hello") is not None
    assert cache.get("siglip2", "world") is not None
    st = cache.stats()
    assert st["size"] == 2 and st["hits"] == 4 and st["misses"] == 1
    print("PASS: TextEmbeddingCache LRU eviction & model-namespaced keys")


def test_siglip2_tokenizer() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "siglip2"
        _write_synthetic_siglip2_dir(d)
        tok = Siglip2BPETokenizer(str(d / "tokenizer.json"), max_length=64, force_pure_python=True)

        ids, n_toks = tok.encode("a cat on sofa")
        assert ids.shape == (64,) and ids.dtype == np.int64
        assert int(ids[n_toks - 1]) == 1, f"expected EOS(1) at {n_toks - 1}, got {ids[:n_toks]}"
        assert all(int(x) == 0 for x in ids[n_toks:]), "trailing pad must be <pad>(0)"
        assert tok.vocab["▁cat"] in ids.tolist(), "BPE merge '▁cat' should be applied"
        assert tok.vocab["▁sofa"] in ids.tolist(), "BPE merge '▁sofa' should be applied"

        # Truncation > 63 tokens keeps exact length 64 with EOS at position 63,
        # including inputs longer than 2048 chars (no arbitrary pre-truncation).
        long_text = ("a " * 1500) + "cat"
        long_ids, long_n = tok.encode(long_text)
        assert long_ids.shape == (64,) and long_n == 64 and int(long_ids[-1]) == 1

        # Byte fallback for unknown UTF-8 character (emoji).
        emo_ids, emo_n = tok.encode("🚀")
        assert emo_n == 5 and int(emo_ids[4]) == 1  # 4 UTF-8 bytes + EOS

        # Special/added tokens embedded in text must split cleanly (parity with native HF tokenizers).
        sp_ids, sp_n = tok.encode("cat<eos>dog")
        assert sp_n == 4 and sp_ids[:4].tolist() == [tok.vocab["cat"], 1, tok.vocab["dog"], 1], (sp_n, sp_ids[:6])

        # When native HF tokenizers is installed, synthetic fixture loads cleanly and matches pure-Python bit-for-bit.
        import importlib.util

        tok_auto = Siglip2BPETokenizer(str(d / "tokenizer.json"), max_length=64, force_pure_python=False)
        if importlib.util.find_spec("tokenizers") is not None:
            assert tok_auto._fast is not None, "native HF tokenizers failed to load synthetic tokenizer.json"
        for sample in ("", "a cat on sofa", "a dog and cat!", "cat<eos>dog", "<pad>cat", "a <bos> b", "🚀", long_text):
            a_ids, a_n = tok_auto.encode(sample)
            b_ids, b_n = tok.encode(sample)
            assert list(a_ids) == list(b_ids) and a_n == b_n, (
                f"native vs pure mismatch on {sample[:32]!r}: ({a_n}, {list(a_ids[:8])}) != ({b_n}, {list(b_ids[:8])})"
            )
    print("PASS: Siglip2BPETokenizer merges, padding, truncation, byte fallback, and native parity")


def test_rerank_fusion_accuracy_and_weights() -> None:
    w = default_rerank_weights()
    rt = unpack_weights_b64(pack_weights_b64(w))
    assert np.array_equal(w.w1, rt.w1) and np.array_equal(w.w3, rt.w3)

    # 1. Semantic zero-overlap paraphrase beats unrelated distractor.
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    docs_sem = [
        "Kubernetes horizontal pod autoscaler adjusts replicas on CPU load.",
        "A small domestic cat is peacefully napping on a plush couch.",
        "PostgreSQL vacuum freeze reclaims old transaction IDs.",
    ]
    d_embs_sem = np.array(
        [
            [0.12, 0.99, 0.0, 0.0],
            [0.88, 0.47, 0.0, 0.0],
            [0.15, 0.98, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    feats_sem = extract_rerank_features("feline sleeping on a sofa", docs_sem, q, d_embs_sem)
    scores_sem = logits_to_scores(score_rerank_cpu(feats_sem, w))
    assert int(np.argmax(scores_sem)) == 1, f"expected semantic match idx=1, got {scores_sem}"
    assert scores_sem[1] > scores_sem[0] + 0.35

    # 2. Exact code/error identifier beats higher-cosine generic decoy.
    docs_id = [
        "USB 3.2 Gen 2 accelerator throughput guide for edge inference pipelines.",
        "Opening one Hailo-10H dongle from two processes fails with HAILO_DEVICE_IN_USE (73); multiplex via hailo-hub.",
        "Error 73 can also occur in unrelated network file systems.",
    ]
    d_embs_id = np.array(
        [
            [0.74, 0.67, 0.0, 0.0],
            [0.64, 0.77, 0.0, 0.0],
            [0.52, 0.85, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    feats_id = extract_rerank_features("HAILO_DEVICE_IN_USE error 73 fix", docs_id, q, d_embs_id)
    scores_id = logits_to_scores(score_rerank_cpu(feats_id, w))
    assert int(np.argmax(scores_id)) == 1, f"expected exact-identifier doc idx=1, got {scores_id}"
    assert scores_id[1] > scores_id[0] + 0.25

    # 3. Single-document batch (N=1) stays finite and well-behaved.
    feats_one = extract_rerank_features("cat", ["a cat"], q, np.array([[0.9, 0.4, 0.0, 0.0]], dtype=np.float32))
    s_one = logits_to_scores(score_rerank_cpu(feats_one, w))
    assert s_one.shape == (1,) and np.isfinite(s_one).all() and 0.0 < float(s_one[0]) < 1.0

    # 4. Tie-safe cosine percentile ranking: two identical documents MUST get identical features & scores.
    dup_doc = "Identical candidate document about Hailo-10H NPU multiplexing."
    dup_embs = np.array(
        [
            [0.65, 0.76, 0.0, 0.0],
            [0.65, 0.76, 0.0, 0.0],
            [0.20, 0.98, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    feats_dup = extract_rerank_features("Hailo-10H NPU", [dup_doc, dup_doc, "unrelated"], q, dup_embs)
    assert np.array_equal(feats_dup[0], feats_dup[1]), f"duplicate docs got different features: {feats_dup[0]} vs {feats_dup[1]}"
    s_dup = logits_to_scores(score_rerank_cpu(feats_dup, w))
    assert float(s_dup[0]) == float(s_dup[1]), f"duplicate docs got different scores: {s_dup[0]} != {s_dup[1]}"

    # 5. Unicode/CJK lexical matching & boundary-safe identifier matching ('404' must NOT match '4040').
    cjk_docs = [
        "東京の天気予報と週末の気温",
        "PostgreSQL database vacuum maintenance",
    ]
    cjk_embs = np.array([[0.5, 0.866, 0.0, 0.0], [0.5, 0.866, 0.0, 0.0]], dtype=np.float32)
    feats_cjk = extract_rerank_features("東京の天気", cjk_docs, q, cjk_embs)
    assert feats_cjk[0, 5] > 0.8 and feats_cjk[0, 7] > 0.5, f"expected CJK overlap+bigram: {feats_cjk[0]}"
    assert feats_cjk[1, 5] == 0.0
    s_cjk = logits_to_scores(score_rerank_cpu(feats_cjk, w))
    assert s_cjk[0] > s_cjk[1] + 0.25

    bound_docs = [
        "Server returned error 4040 on port 8080.",
        "Server returned HTTP 404 Not Found.",
        "Code 404é and 404β are Unicode-adjacent non-matches.",
    ]
    bound_embs = np.array([[0.6, 0.8, 0.0, 0.0], [0.6, 0.8, 0.0, 0.0], [0.6, 0.8, 0.0, 0.0]], dtype=np.float32)
    feats_bound = extract_rerank_features("HTTP 404 error", bound_docs, q, bound_embs)
    assert feats_bound[0, 8] == 0.0, f"'404' falsely matched '4040': ident_ratio={feats_bound[0, 8]}"
    assert feats_bound[1, 8] == 1.0, f"'404' should match 'HTTP 404': ident_ratio={feats_bound[1, 8]}"
    assert feats_bound[2, 8] == 0.0, f"'404' falsely matched '404é'/'404β': ident_ratio={feats_bound[2, 8]}"
    s_bound = logits_to_scores(score_rerank_cpu(feats_bound, w))
    assert s_bound[1] > s_bound[0] + 0.35 and s_bound[1] > s_bound[2] + 0.35
    print("PASS: rerank_fusion semantic, identifier, tie-safe, Unicode/CJK, and boundary matching")


def test_prepare_siglip2_script_offline() -> None:
    """Verify local multi-tensor safetensors extraction clamps reads for F32, F16, and BF16."""
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        for st_code, make_bytes in (
            ("F32", lambda m: m.astype("<f4").tobytes()),
            ("F16", lambda m: m.astype("<f2").tobytes()),
            ("BF16", lambda m: (m.astype("<f4").view("<u4") >> 16).astype("<u2").tobytes()),
        ):
            st_path = p / f"multi_{st_code.lower()}.safetensors"
            mat = rng.normal(0.0, 0.5, (16, 768)).astype(np.float32)
            lead_raw = np.ones((4, 768), dtype="<f4").tobytes()
            target_raw = make_bytes(mat)
            tail_raw = np.full((32, 768), 99.0, dtype="<f4").tobytes()
            t_start = len(lead_raw)
            t_end = t_start + len(target_raw)
            hdr = json.dumps({
                "leading.weight": {"dtype": "F32", "shape": [4, 768], "data_offsets": [0, t_start]},
                prepare_siglip2_tokenizer.EMBED_TENSOR_KEY: {
                    "dtype": st_code,
                    "shape": [16, 768],
                    "data_offsets": [t_start, t_end],
                },
                "trailing.weight": {
                    "dtype": "F32",
                    "shape": [32, 768],
                    "data_offsets": [t_end, t_end + len(tail_raw)],
                },
            }).encode("utf-8")
            with open(st_path, "wb") as f:
                f.write(struct.pack("<Q", len(hdr)))
                f.write(hdr)
                f.write(lead_raw)
                f.write(target_raw)
                f.write(tail_raw)

            out_npy = p / f"token_embedding_{st_code.lower()}.npy"
            info = prepare_siglip2_tokenizer.extract_token_embedding(st_path, out_npy, out_dtype="float16")
            assert info["shape"] == [16, 768] and info["dtype"] == "float16"
            loaded = np.load(out_npy, mmap_mode="r")
            assert loaded.shape == (16, 768) and loaded.dtype == np.float16
            atol = 2e-2 if st_code == "BF16" else 1e-3
            assert np.allclose(loaded.astype(np.float32), mat, atol=atol), f"parity mismatch for {st_code}"
    print("PASS: prepare_siglip2_tokenizer multi-tensor F32/F16/BF16 bounded extraction")


class _SemanticFakeHub:
    """In-process fake HailoHubClient for deterministic semantic & batched rerank HTTP tests."""

    def __init__(self, *, has_tinyclip: bool = True, has_siglip2: bool = True, has_rerank_fusion: bool = True):
        self.has_tinyclip = has_tinyclip
        self.has_siglip2 = has_siglip2
        self.has_rerank_fusion = has_rerank_fusion
        self.batch_calls: list[tuple[str, int]] = []
        self.infer_calls: list[str] = []

    def list_slots(self) -> dict:
        slots = {}
        if self.has_tinyclip:
            slots["tinyclip_text"] = {"in_bytes": 77 * 512 * 4, "out_bytes": 77 * 512 * 4}
        if self.has_siglip2:
            slots["siglip2_text"] = {"in_bytes": 64 * 768 * 4, "out_bytes": 768 * 4}
        if self.has_rerank_fusion:
            slots["rerank_fusion"] = {"in_bytes": 16 * 4, "out_bytes": 4}
        return {"device_id": "fake-npu", "scheduler": "ROUND_ROBIN", "whisper": {"loaded": False}, "slots": slots, "temp_c": None}

    def infer(self, slot: str, raw_input: bytes) -> tuple[bytes, int]:
        self.infer_calls.append(slot)
        return self.infer_batch(slot, [raw_input])

    def infer_batch(self, slot: str, frames, count: int | None = None) -> tuple[bytes, int]:
        from hailo_hub_client import HailoHubError

        if slot == "tinyclip_text" and not self.has_tinyclip:
            raise HailoHubError(2, "unknown slot: tinyclip_text")
        if slot == "siglip2_text" and not self.has_siglip2:
            raise HailoHubError(2, "unknown slot: siglip2_text")
        if slot == "rerank_fusion" and not self.has_rerank_fusion:
            raise HailoHubError(2, "unknown slot: rerank_fusion")

        if isinstance(frames, (bytes, bytearray, memoryview)):
            assert count is not None
            n = int(count)
            buf = bytes(frames)
            step = len(buf) // n
            frame_list = [buf[i * step : (i + 1) * step] for i in range(n)]
        else:
            frame_list = [bytes(f) for f in frames]
            n = len(frame_list)

        self.batch_calls.append((slot, n))
        if slot == "siglip2_text":
            outs = []
            for f in frame_list:
                arr = np.frombuffer(f, dtype="<f4").reshape(64, 768)
                outs.append(arr.mean(axis=0).astype("<f4").tobytes())
            return b"".join(outs), 900 * n
        if slot == "tinyclip_text":
            outs = []
            for f in frame_list:
                arr = np.frombuffer(f, dtype="<f4").reshape(77, 512)
                outs.append((arr * 0.5).astype("<f4").tobytes())
            return b"".join(outs), 700 * n
        if slot == "rerank_fusion":
            feats = np.frombuffer(b"".join(frame_list), dtype="<f4").reshape(n, 16)
            logits = score_rerank_cpu(feats).astype("<f4")
            return logits.tobytes(), 350
        raise HailoHubError(2, f"unknown slot: {slot}")


def _http_json(base: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    hdrs = {} if payload is None else {"Content-Type": "application/json"}
    req = urllib.request.Request(f"{base}{path}", data=data, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_http_embeddings_and_rerank_integration() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tc_dir = root / "tinyclip"
        sg_dir = root / "siglip2"
        _write_synthetic_tinyclip_dir(tc_dir)
        _write_synthetic_siglip2_dir(sg_dir)

        state = HubGatewayState("/tmp/unused.sock", str(tc_dir), siglip2_tok_dir=str(sg_dir), embed_cache_size=64)
        fake_hub = _SemanticFakeHub(has_siglip2=True, has_rerank_fusion=True)
        state.hub = fake_hub  # type: ignore[assignment]
        assert state.embedder is not None and state.siglip2_embedder is not None
        state.embedder.hub = fake_hub  # type: ignore[assignment]
        state.siglip2_embedder.hub = fake_hub  # type: ignore[assignment]

        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{port}"
        try:
            # 1. /health and /v1/models advertise siglip2 + /v1/rerank.
            code, health = _http_json(base, "/health")
            assert code == 200 and "POST /v1/rerank" in health["endpoints"]
            assert "siglip2" in health["embed_models"] and health["rerank_fusion_loaded"] is True

            code, models = _http_json(base, "/v1/models")
            assert code == 200
            model_ids = {m["id"] for m in models["data"]}
            assert {"tinyclip", "siglip2", "hailo-rerank"} <= model_ids

            # 2. SigLIP2 768-dim embeddings + alias handling + LRU cache hits.
            for alias in ("siglip2", "siglip2-b-16", "siglip2_text"):
                code, emb = _http_json(base, "/v1/embeddings", {"model": alias, "input": ["a cat on sofa", "a dog"]})
                assert code == 200, (alias, code, emb)
                assert emb["dim"] == 768 and len(emb["data"]) == 2 and len(emb["data"][0]["embedding"]) == 768
                norm = float(np.linalg.norm(emb["data"][0]["embedding"]))
                assert abs(norm - 1.0) < 1e-3, f"expected unit norm, got {norm}"
                if alias != "siglip2":
                    assert emb["cache_hits"] == 2 and emb["infer_ms"] == 0.0

            # Unknown embedding model -> 400.
            code, err = _http_json(base, "/v1/embeddings", {"model": "unknown-model", "input": "hi"})
            assert code == 400 and "unsupported" in err["error"]

            # 3. POST /v1/rerank with NPU batched rerank_fusion, mixed str/dict docs, top_n, return_documents.
            fake_hub.batch_calls.clear()
            docs = [
                "Kubernetes cluster networking and pod autoscaling guide.",
                {"text": "Fix HAILO_DEVICE_IN_USE (73) by running hailo-hub shared VDevice daemon.", "id": "doc-73"},
                "Banana bread baking instructions with cinnamon.",
                {"text": "General USB 3.2 Gen 2 throughput tuning.", "id": "doc-usb"},
            ]
            code, rr = _http_json(base, "/v1/rerank", {
                "model": "hailo-rerank",
                "query": "HAILO_DEVICE_IN_USE error 73 fix",
                "documents": docs,
                "top_n": 2,
                "return_documents": True,
            })
            assert code == 200, (code, rr)
            assert rr["id"].startswith("rerank-") and rr["model"] == "hailo-rerank"
            assert len(rr["results"]) == 2
            assert rr["results"][0]["index"] == 1, f"expected exact-id doc #1 first, got {rr['results']}"
            assert rr["results"][0]["document"]["id"] == "doc-73"
            assert rr["results"][0]["relevance_score"] > rr["results"][1]["relevance_score"]
            assert rr["meta"]["embed_backend"] == "tinyclip"
            assert rr["meta"]["fusion_backend"] == "npu"
            assert ("rerank_fusion", 4) in fake_hub.batch_calls, f"expected single batched fusion call: {fake_hub.batch_calls}"

            # Explicit siglip2-rerank still selects SigLIP2 cleanly.
            code, rr_sg = _http_json(base, "/v1/rerank", {
                "model": "siglip2-rerank",
                "query": "HAILO_DEVICE_IN_USE error 73 fix",
                "documents": docs,
                "top_n": 2,
                "return_documents": False,
            })
            assert code == 200 and rr_sg["meta"]["embed_backend"] == "siglip2"
            assert rr_sg["results"][0]["index"] == 1

            # Second identical call hits embedding cache (all 5 strings: 1 query + 4 docs) + return_documents=False.
            code, rr2 = _http_json(base, "/v1/rerank", {
                "model": "siglip2-rerank",
                "query": "HAILO_DEVICE_IN_USE error 73 fix",
                "documents": docs,
                "top_n": 3,
                "return_documents": False,
            })
            assert code == 200 and rr2["meta"]["cache_hits"] == 5
            assert all("document" not in r for r in rr2["results"])

            # 4. Semantic zero-overlap test with controlled semantic embeddings (explicit siglip2-rerank).
            sem_map = {
                "feline sleeping on a sofa": np.array([1.0, 0.0] + [0.0] * 766, dtype=np.float32),
                "A small domestic cat is peacefully napping on a plush couch.": np.array([0.92, 0.39] + [0.0] * 766, dtype=np.float32),
                "PostgreSQL vacuum freeze reclaims old transaction IDs.": np.array([0.10, 0.995] + [0.0] * 766, dtype=np.float32),
            }
            for txt, vec in sem_map.items():
                state.embed_cache.put("siglip2", txt, vec, 6)
            code, rr_sem = _http_json(base, "/v1/rerank", {
                "model": "siglip2-rerank",
                "query": "feline sleeping on a sofa",
                "documents": [
                    "PostgreSQL vacuum freeze reclaims old transaction IDs.",
                    "A small domestic cat is peacefully napping on a plush couch.",
                ],
            })
            assert code == 200 and rr_sem["results"][0]["index"] == 1
            assert rr_sem["results"][0]["relevance_score"] > rr_sem["results"][1]["relevance_score"] + 0.35

            # 5. Chunked CMD_INFER_BATCH for >128 unique texts (keeps every IPC payload well under 64 MiB).
            fake_hub.batch_calls.clear()
            many_texts = [f"unique embedding prompt number {i}" for i in range(140)]
            code, emb_big = _http_json(base, "/v1/embeddings", {"model": "siglip2", "input": many_texts})
            assert code == 200 and len(emb_big["data"]) == 140
            sg_chunks = [n for slot, n in fake_hub.batch_calls if slot == "siglip2_text"]
            assert sg_chunks == [64, 64, 12], f"expected chunked siglip2 batches [64, 64, 12], got {sg_chunks}"

            fake_hub.batch_calls.clear()
            code, emb_tc_big = _http_json(base, "/v1/embeddings", {"model": "tinyclip", "input": many_texts})
            assert code == 200 and len(emb_tc_big["data"]) == 140
            tc_chunks = [n for slot, n in fake_hub.batch_calls if slot == "tinyclip_text"]
            assert tc_chunks == [64, 64, 12], f"expected chunked tinyclip batches [64, 64, 12], got {tc_chunks}"

            # 6. CPU fallback when rerank_fusion slot is NOT loaded, and siglip2 fallback when tinyclip_text is NOT loaded.
            fake_hub.has_rerank_fusion = False
            fake_hub.has_tinyclip = False
            code, rr_fb = _http_json(base, "/v1/rerank", {
                "model": "hailo-rerank",
                "query": "fresh query not in cache",
                "documents": ["fresh doc one", "fresh query not in cache exact"],
            })
            assert code == 200, (code, rr_fb)
            assert rr_fb["meta"]["embed_backend"] == "siglip2"
            assert rr_fb["meta"]["fusion_backend"] == "cpu"
            assert rr_fb["results"][0]["index"] == 1

            fake_hub.has_tinyclip = True
            fake_hub.has_siglip2 = False
            code, rr_fb2 = _http_json(base, "/v1/rerank", {
                "model": "hailo-rerank",
                "query": "another fresh query not in cache",
                "documents": ["unrelated doc", "another fresh query not in cache exact"],
            })
            assert code == 200, (code, rr_fb2)
            assert rr_fb2["meta"]["embed_backend"] == "tinyclip"
            assert rr_fb2["meta"]["fusion_backend"] == "cpu"
            assert rr_fb2["results"][0]["index"] == 1

            # Both slots unloaded returns 503 even when embeddings are warm in LRU cache.
            fake_hub.has_tinyclip = False
            fake_hub.has_siglip2 = False
            code, err503_both = _http_json(base, "/v1/rerank", {
                "model": "hailo-rerank",
                "query": "another fresh query not in cache",
                "documents": ["unrelated doc", "another fresh query not in cache exact"],
            })
            assert code == 503 and "no text embedding slot loaded" in err503_both["error"]

            # Both embedders unconfigured returns 503 cleanly.
            saved_tc, saved_sg = state.embedder, state.siglip2_embedder
            state.embedder, state.siglip2_embedder = None, None
            try:
                code, err503_cfg = _http_json(base, "/v1/rerank", {
                    "model": "hailo-rerank",
                    "query": "unconfigured query",
                    "documents": ["doc a"],
                })
                assert code == 503 and "no text embedder configured" in err503_cfg["error"]
            finally:
                state.embedder, state.siglip2_embedder = saved_tc, saved_sg
                fake_hub.has_tinyclip = True

            # Explicit siglip2 when siglip2_text slot is unloaded returns clean 503.
            code, err503 = _http_json(base, "/v1/embeddings", {"model": "siglip2", "input": "uncached prompt"})
            assert code == 503 and "siglip2_text" in err503["error"]

            code, err503_rr = _http_json(base, "/v1/rerank", {
                "model": "siglip2-rerank",
                "query": "uncached rerank query",
                "documents": ["uncached doc"],
            })
            assert code == 503 and "siglip2_text" in err503_rr["error"]

            # 6. Invalid /v1/rerank inputs -> 400.
            bad_payloads = [
                {"query": "", "documents": ["a"]},
                {"query": "ok", "documents": []},
                {"query": "ok", "documents": [123]},
                {"query": "ok", "documents": [{"no_text": 1}]},
                {"query": "ok", "documents": ["a"], "top_n": 0},
                {"query": "ok", "documents": ["a"], "top_n": True},
                {"query": "ok", "documents": ["a"], "return_documents": "yes"},
                {"model": "bogus-rerank", "query": "ok", "documents": ["a"]},
            ]
            for bad in bad_payloads:
                code, _ = _http_json(base, "/v1/rerank", bad)
                assert code == 400, f"expected 400 for {bad}, got {code}"
        finally:
            srv.shutdown()
            srv.server_close()
    print("PASS: HTTP /v1/embeddings (siglip2 + LRU) & /v1/rerank (NPU batch + CPU fallback + validation)")


def test_mock_cpp_core_siglip2_and_rerank_slots() -> None:
    core_bin = os.environ.get("HAILO_HUB_CORE_BIN", os.path.join(_HERE, "hailo_hub_core"))
    if not os.path.isfile(core_bin):
        print(f"SKIP: C++ mock core siglip2/rerank ({core_bin} not built)")
        return
    with tempfile.TemporaryDirectory() as td:
        sock = os.path.join(td, "mock.sock")
        cfg = os.path.join(td, "slots.conf")
        Path(cfg).write_text(
            "tinyclip_text /tmp/tinyclip.hef float32 float32\n"
            "siglip2_text /tmp/siglip2.hef float32 float32\n"
            "rerank_fusion /tmp/rerank_fusion.hef float32 float32\n",
            encoding="utf-8",
        )
        core = subprocess.Popen(
            [core_bin, "--sock", sock, "--config", cfg, "--mock"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            for _ in range(50):
                if os.path.exists(sock):
                    break
                time.sleep(0.05)
            assert os.path.exists(sock), "mock core failed to bind socket"

            with HailoHubClient(sock) as cli:
                slots = cli.list_slots()["slots"]
                assert slots["siglip2_text"]["in_bytes"] == 64 * 768 * 4
                assert slots["siglip2_text"]["out_bytes"] == 768 * 4
                assert slots["rerank_fusion"]["in_bytes"] == 16 * 4
                assert slots["rerank_fusion"]["out_bytes"] == 4

                # Batched SigLIP2_text over real C++ mock core.
                f1 = np.ones((64, 768), dtype="<f4").tobytes()
                f2 = np.full((64, 768), 2.0, dtype="<f4").tobytes()
                raw_out, _ = cli.infer_batch("siglip2_text", [f1, f2])
                out_arr = np.frombuffer(raw_out, dtype="<f4").reshape(2, 768)
                assert np.allclose(out_arr[0], 1.0) and np.allclose(out_arr[1], 2.0)

                # Batched HailoHubClient.rerank_scores over real C++ mock core.
                q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                feats = extract_rerank_features(
                    "HAILO_DEVICE_IN_USE error 73",
                    [
                        "Unrelated recipe text.",
                        "HAILO_DEVICE_IN_USE error 73 is solved by hailo-hub.",
                    ],
                    q,
                    np.array([[0.1, 0.99, 0.0, 0.0], [0.85, 0.52, 0.0, 0.0]], dtype=np.float32),
                )
                logits, _ = cli.rerank_scores(feats.tolist())
                assert len(logits) == 2 and logits[1] > logits[0] + 2.0

                # >1024 rows (1,025) must chunk cleanly under max_batch<=512.
                big_rows = [feats[i % 2].tolist() for i in range(1025)]
                big_logits, _ = cli.rerank_scores(big_rows)
                assert len(big_logits) == 1025
                assert abs(big_logits[0] - logits[0]) < 1e-5 and abs(big_logits[1] - logits[1]) < 1e-5
                assert abs(big_logits[1024] - logits[0]) < 1e-5

                # max_batch > 512 must be rejected cleanly.
                for bad_mb in (0, -1, 513, 1024):
                    try:
                        cli.rerank_scores(feats.tolist(), max_batch=bad_mb)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError(f"expected ValueError for max_batch={bad_mb}")
        finally:
            core.terminate()
            core.wait(timeout=5)
    print("PASS: C++ hailo_hub_core --mock siglip2_text & rerank_fusion CMD_INFER_BATCH")


if __name__ == "__main__":
    test_lru_cache_collision_free_and_eviction()
    test_siglip2_tokenizer()
    test_rerank_fusion_accuracy_and_weights()
    test_prepare_siglip2_script_offline()
    test_http_embeddings_and_rerank_integration()
    test_mock_cpp_core_siglip2_and_rerank_slots()
