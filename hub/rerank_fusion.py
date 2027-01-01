"""Pure-NumPy 16-feature RAG rerank extractor and 16->32->16->1 ReLU fusion MLP.

Shared between ``hub/hailo_hub_api.py`` (CPU fallback + NPU feature prep) and
``scripts/train_rerank_fusion.py`` (deterministic training, ONNX export, and
Hailo-10H ``a16_w16`` DFC compilation) so training, HEF, and CPU fallback never
drift.
"""
from __future__ import annotations

import base64
import functools
import math
import re
import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

RERANK_FEAT_DIM = 16
RERANK_H1_DIM = 32
RERANK_H2_DIM = 16
RERANK_OUT_DIM = 1

RERANK_DFC_MODEL_SCRIPT = (
    "model_optimization_flavor(compression_level=0)\n"
    "model_optimization_config(calibration, batch_size=64, calibset_size=1024)\n"
    "quantization_param([input_layer1], precision_mode=a16_w16)\n"
    "quantization_param({conv*}, precision_mode=a16_w16)\n"
)

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "if", "in", "into",
    "is", "it", "its", "of", "on", "or", "our", "s", "so", "t", "that",
    "the", "their", "them", "then", "there", "these", "they", "this", "to",
    "was", "we", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "you", "your",
})

_CJK_RANGE = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
_WORD_RE = re.compile(rf"[{_CJK_RANGE}]|[^{_CJK_RANGE}\W]+", re.UNICODE)
_QUOTED_RE = re.compile(r'"([^"]{2,80})"|\'([^\']{2,80})\'|`([^`]{2,80})`')
_IDENT_RE = re.compile(
    r"\b(?:"
    r"[A-Z][A-Z0-9_]{2,}"                       # CONSTANT_CASE / ERROR_CODES
    r"|[a-z]+_[a-z0-9_]+"                       # snake_case
    r"|[a-z]+[A-Z][A-Za-z0-9]*"                 # camelCase
    r"|[A-Z][a-z]+[A-Z][A-Za-z0-9]*"            # PascalCase
    r"|[A-Za-z0-9]+(?:::[A-Za-z0-9_]+)+"        # C++/Rust :: path
    r"|[A-Za-z0-9]+-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*"  # kebab/flag/model-id
    r"|[0-9]+(?:\.[0-9]+)+"                     # versions / dotted numbers
    r"|[0-9]{2,}"                               # multi-digit numbers / ports / error codes
    r")\b"
)


def _tokenize_terms(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x30FF
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0xAC00 <= cp <= 0xD7AF
    )


def _ident_in_text(ident: str, doc_low: str) -> bool:
    """Unicode-aware boundary-safe identifier match ('404' != '4040', '404é', '404β')."""
    if not ident:
        return False
    prefix = r"(?<!\w)" if (ident[0].isalnum() or ident[0] == "_") else ""
    suffix = r"(?!\w)" if (ident[-1].isalnum() or ident[-1] == "_") else ""
    return re.search(prefix + re.escape(ident) + suffix, doc_low, re.UNICODE) is not None


def _extract_identifiers(query: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for m in _QUOTED_RE.finditer(query):
        val = (m.group(1) or m.group(2) or m.group(3) or "").strip()
        key = val.lower()
        if len(key) >= 2 and key not in seen:
            seen.add(key)
            out.append(key)
    for m in _IDENT_RE.finditer(query):
        val = m.group(0).strip()
        key = val.lower()
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return (arr / n) if n > 1e-12 else np.zeros_like(arr)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.where(norms > 1e-12, arr / np.maximum(norms, 1e-12), 0.0).astype(np.float32)


def extract_rerank_features(
    query: str,
    documents: Sequence[str],
    query_embedding: np.ndarray,
    doc_embeddings: np.ndarray,
) -> np.ndarray:
    """Build ``(N, 16)`` calibrated float32 features for ``N`` candidate documents.

    Feature layout:
      0: ``cos_raw``               — cosine similarity in ``[-1, 1]``
      1: ``cos_pos``               — ``max(0, cos_raw)``
      2: ``cos_z``                 — batch-normalized cosine z-score / 2.5 in ``[-1, 1]``
      3: ``cos_rank_pct``          — cosine rank percentile within batch in ``[0, 1]``
      4: ``cos_gap_to_top``        — ``cos_raw - max(cos_batch)`` in ``[-2, 0]``
      5: ``exact_term_overlap``    — unique query-term coverage in doc in ``[0, 1]``
      6: ``bm25_idf_cov``          — batch IDF-weighted BM25 normalized to ``[0, 1]``
      7: ``bigram_ratio``          — query bigram match ratio in ``[0, 1]``
      8: ``identifier_match_ratio``— exact match ratio for quoted/code/number tokens
      9: ``has_identifier_query``  — 1.0 if query has special identifiers else 0.0
     10: ``lead_coverage``         — query-term coverage in first 200 chars of doc
     11: ``doc_len_norm``          — ``min(1, log1p(doc_words) / log1p(256))``
     12: ``term_density``          — matched term count / max(1, doc_words) in ``[0, 1]``
     13: ``sem_lex_agreement``     — ``cos_pos * (0.5 * overlap + 0.5 * bm25)``
     14: ``sem_only_signal``       — ``max(0, cos_z) * (1 - exact_term_overlap)``
     15: ``id_mismatch_penalty``   — ``has_identifier_query * (1 - identifier_match_ratio)``
    """
    n_docs = len(documents)
    if n_docs == 0:
        return np.zeros((0, RERANK_FEAT_DIM), dtype=np.float32)

    q_vec = _l2_normalize_rows(np.asarray(query_embedding, dtype=np.float32).ravel())
    d_mat = _l2_normalize_rows(np.asarray(doc_embeddings, dtype=np.float32).reshape(n_docs, -1))
    cos = np.clip(d_mat @ q_vec, -1.0, 1.0).astype(np.float32)

    cos_max = float(np.max(cos))
    if n_docs > 1:
        cos_mean = float(np.mean(cos))
        cos_std = max(float(np.std(cos)), 0.05)
        cos_z = np.clip((cos - cos_mean) / cos_std, -2.5, 2.5) / 2.5
        # Tie-safe average rank normalized to [0, 1] so equal cosines get identical ranks.
        order = np.argsort(cos, kind="mergesort")
        sorted_cos = cos[order]
        ranks = np.empty(n_docs, dtype=np.float32)
        denom = float(n_docs - 1)
        start = 0
        while start < n_docs:
            end = start + 1
            while end < n_docs and abs(float(sorted_cos[end]) - float(sorted_cos[start])) <= 1e-7:
                end += 1
            avg_rank = 0.5 * (start + (end - 1)) / denom
            ranks[order[start:end]] = avg_rank
            start = end
    else:
        cos_z = np.zeros(1, dtype=np.float32)
        ranks = np.full(1, 0.5, dtype=np.float32)

    q_all_terms = _tokenize_terms(query)
    q_terms = [t for t in q_all_terms if t not in _STOPWORDS and (len(t) > 1 or _is_cjk_char(t))]
    if not q_terms:
        q_terms = q_all_terms
    q_unique = list(dict.fromkeys(q_terms))
    q_bigrams = [(q_all_terms[i], q_all_terms[i + 1]) for i in range(len(q_all_terms) - 1)]
    q_idents = _extract_identifiers(query)
    has_ident = 1.0 if q_idents else 0.0

    doc_tokens_list = [_tokenize_terms(d) for d in documents]
    doc_lens = [len(toks) for toks in doc_tokens_list]
    avgdl = max(1.0, sum(doc_lens) / float(n_docs))

    # Batch document frequencies for BM25-like IDF weighting.
    df: dict[str, int] = {}
    for toks in doc_tokens_list:
        for tok in set(toks):
            if tok in q_unique:
                df[tok] = df.get(tok, 0) + 1

    k1 = 1.2
    b = 0.75
    feats = np.zeros((n_docs, RERANK_FEAT_DIM), dtype=np.float32)
    log_len_denom = math.log1p(256.0)

    for i, (doc, toks, dlen) in enumerate(zip(documents, doc_tokens_list, doc_lens)):
        doc_low = doc.lower()
        tok_set = set(toks)
        tf: dict[str, int] = {}
        for t in toks:
            if t in q_unique:
                tf[t] = tf.get(t, 0) + 1

        if q_unique:
            matched = sum(1 for t in q_unique if t in tok_set)
            overlap = matched / float(len(q_unique))

            bm25_raw = 0.0
            bm25_max = 0.0
            for t in q_unique:
                idf = math.log(1.0 + (n_docs - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
                bm25_max += idf * (k1 + 1.0)
                f_td = tf.get(t, 0)
                if f_td > 0:
                    denom = f_td + k1 * (1.0 - b + b * (dlen / avgdl))
                    bm25_raw += idf * (f_td * (k1 + 1.0)) / max(denom, 1e-6)
            bm25_norm = (bm25_raw / max(bm25_max, 1e-6)) if bm25_max > 1e-6 else 0.0
            bm25_norm = min(1.0, max(0.0, bm25_norm * 1.4))

            lead_toks = set(_tokenize_terms(doc[:200]))
            lead_cov = sum(1 for t in q_unique if t in lead_toks) / float(len(q_unique))
            total_hits = sum(tf.values())
            density = min(1.0, total_hits / float(max(1, dlen)))
        else:
            overlap = 0.0
            bm25_norm = 0.0
            lead_cov = 0.0
            density = 0.0

        if q_bigrams:
            doc_bigrams = {(toks[j], toks[j + 1]) for j in range(len(toks) - 1)}
            bigram_ratio = sum(1 for bg in q_bigrams if bg in doc_bigrams) / float(len(q_bigrams))
        else:
            bigram_ratio = overlap

        if q_idents:
            id_hits = sum(1 for ident in q_idents if _ident_in_text(ident, doc_low))
            ident_ratio = id_hits / float(len(q_idents))
        else:
            ident_ratio = 0.0

        c_raw = float(cos[i])
        c_pos = max(0.0, c_raw)
        c_z = float(cos_z[i])
        len_norm = min(1.0, math.log1p(dlen) / log_len_denom)

        feats[i, 0] = c_raw
        feats[i, 1] = c_pos
        feats[i, 2] = c_z
        feats[i, 3] = float(ranks[i])
        feats[i, 4] = max(-2.0, min(0.0, c_raw - cos_max))
        feats[i, 5] = overlap
        feats[i, 6] = bm25_norm
        feats[i, 7] = bigram_ratio
        feats[i, 8] = ident_ratio
        feats[i, 9] = has_ident
        feats[i, 10] = lead_cov
        feats[i, 11] = len_norm
        feats[i, 12] = density
        feats[i, 13] = c_pos * (0.5 * overlap + 0.5 * bm25_norm)
        feats[i, 14] = max(0.0, c_z) * (1.0 - overlap)
        feats[i, 15] = has_ident * (1.0 - ident_ratio)

    return feats


@dataclass(frozen=True)
class RerankWeights:
    """Parameters for the 3-layer Conv 1x1 rerank fusion MLP (16 -> 32 -> 16 -> 1)."""

    w1: np.ndarray  # (32, 16, 1, 1) float32
    b1: np.ndarray  # (32,) float32
    w2: np.ndarray  # (16, 32, 1, 1) float32
    b2: np.ndarray  # (16,) float32
    w3: np.ndarray  # (1, 16, 1, 1) float32
    b3: np.ndarray  # (1,) float32

    def __post_init__(self) -> None:
        if self.w1.shape != (RERANK_H1_DIM, RERANK_FEAT_DIM, 1, 1):
            raise ValueError(f"w1 shape mismatch: {self.w1.shape}")
        if self.b1.shape != (RERANK_H1_DIM,):
            raise ValueError(f"b1 shape mismatch: {self.b1.shape}")
        if self.w2.shape != (RERANK_H2_DIM, RERANK_H1_DIM, 1, 1):
            raise ValueError(f"w2 shape mismatch: {self.w2.shape}")
        if self.b2.shape != (RERANK_H2_DIM,):
            raise ValueError(f"b2 shape mismatch: {self.b2.shape}")
        if self.w3.shape != (RERANK_OUT_DIM, RERANK_H2_DIM, 1, 1):
            raise ValueError(f"w3 shape mismatch: {self.w3.shape}")
        if self.b3.shape != (RERANK_OUT_DIM,):
            raise ValueError(f"b3 shape mismatch: {self.b3.shape}")


def pack_weights_b64(w: RerankWeights) -> str:
    """Pack all 1,089 float32 parameters into a compact deterministic base64 blob."""
    flat = np.concatenate([
        w.w1.astype("<f4").ravel(),
        w.b1.astype("<f4").ravel(),
        w.w2.astype("<f4").ravel(),
        w.b2.astype("<f4").ravel(),
        w.w3.astype("<f4").ravel(),
        w.b3.astype("<f4").ravel(),
    ])
    return base64.b64encode(zlib.compress(flat.tobytes(), level=9)).decode("ascii")


def unpack_weights_b64(blob: str) -> RerankWeights:
    raw = zlib.decompress(base64.b64decode(blob.encode("ascii")))
    arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    idx = 0

    def take(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal idx
        n = int(np.prod(shape))
        out = arr[idx : idx + n].reshape(shape).copy()
        idx += n
        return out

    w = RerankWeights(
        w1=take((RERANK_H1_DIM, RERANK_FEAT_DIM, 1, 1)),
        b1=take((RERANK_H1_DIM,)),
        w2=take((RERANK_H2_DIM, RERANK_H1_DIM, 1, 1)),
        b2=take((RERANK_H2_DIM,)),
        w3=take((RERANK_OUT_DIM, RERANK_H2_DIM, 1, 1)),
        b3=take((RERANK_OUT_DIM,)),
    )
    if idx != arr.size:
        raise ValueError(f"unexpected weight buffer length: {arr.size} != {idx}")
    return w


# Frozen deterministic 16->32->16->1 FP32 weights produced by scripts/train_rerank_fusion.py.
FROZEN_WEIGHTS_B64 = (
    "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"
)


@functools.lru_cache(maxsize=1)
def default_rerank_weights() -> RerankWeights:
    if not FROZEN_WEIGHTS_B64:
        raise RuntimeError("FROZEN_WEIGHTS_B64 not populated; run scripts/train_rerank_fusion.py")
    return unpack_weights_b64(FROZEN_WEIGHTS_B64)


def score_rerank_cpu(features: np.ndarray, weights: RerankWeights | None = None) -> np.ndarray:
    """Pure NumPy FP32 forward pass for Conv1x1(16->32)->ReLU->Conv1x1(32->16)->ReLU->Conv1x1(16->1).

    Returns raw logits of shape ``(N,)`` (or scalar ``()`` for 1-D input ``(16,)``).
    """
    w = weights or default_rerank_weights()
    arr = np.asarray(features, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        if arr.shape != (RERANK_FEAT_DIM,):
            raise ValueError(f"expected shape ({RERANK_FEAT_DIM},), got {arr.shape}")
        x = arr[None, :]
    elif arr.ndim == 2:
        if arr.shape[1] != RERANK_FEAT_DIM:
            raise ValueError(f"expected shape (N, {RERANK_FEAT_DIM}), got {arr.shape}")
        x = arr
    elif arr.ndim == 4 and arr.shape[1:] == (1, 1, RERANK_FEAT_DIM):
        x = arr.reshape(arr.shape[0], RERANK_FEAT_DIM)
    else:
        raise ValueError(f"unsupported rerank feature shape {arr.shape}")

    h1 = np.maximum(x @ w.w1[:, :, 0, 0].T + w.b1, 0.0)
    h2 = np.maximum(h1 @ w.w2[:, :, 0, 0].T + w.b2, 0.0)
    logits = (h2 @ w.w3[:, :, 0, 0].T + w.b3).reshape(-1).astype(np.float32)
    return logits[0] if single else logits


def logits_to_scores(logits: np.ndarray) -> np.ndarray:
    """Monotonic sigmoid mapping from raw MLP logits to Cohere/Jina ``(0, 1)`` relevance scores."""
    arr = np.clip(np.asarray(logits, dtype=np.float64), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-arr))).astype(np.float32)
