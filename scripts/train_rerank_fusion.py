#!/usr/bin/env python3
"""Train, ONNX-export, verify, and compile ``rerank_fusion.hef`` (Hailo-10H a16_w16).

Architecture:
  Input:  ``(1, 16, 1, 1)`` NCHW float32 (``NHWC (1, 1, 1, 16)`` on Hailo-10H)
  Layers: ``Conv1x1(16->32) -> ReLU -> Conv1x1(32->16) -> ReLU -> Conv1x1(16->1)``
  Output: ``(1, 1, 1, 1)`` raw relevance logit (host applies sigmoid -> ``(0, 1)``)

Usage:
  # Train frozen FP32 weights + export ONNX + verify ORT parity
  python3 scripts/train_rerank_fusion.py --out-dir ./build/rerank --print-b64

  # Also compile rerank_fusion.hef via Hailo Dataflow Compiler 5.3.0 (HAILO10H, a16_w16)
  python3 scripts/train_rerank_fusion.py --out-dir ./build/rerank --compile-hef
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "hub"))

from rerank_fusion import (  # noqa: E402
    FROZEN_WEIGHTS_B64,
    RERANK_DFC_MODEL_SCRIPT,
    RERANK_FEAT_DIM,
    RERANK_H1_DIM,
    RERANK_H2_DIM,
    RERANK_OUT_DIM,
    RerankWeights,
    default_rerank_weights,
    extract_rerank_features,
    logits_to_scores,
    pack_weights_b64,
    score_rerank_cpu,
)


def _teacher_logit(x: np.ndarray) -> np.ndarray:
    """Calibrated smooth target relevance logit over the 16 query-document features.

    Encodes RAG ranking priors:
      - Semantic cosine + batch-relative cosine z-score & rank drive zero-overlap recall
      - Exact-identifier matches strongly separate code/error/number RAG queries
      - BM25 IDF + bigram + lead coverage boost crisp lexical matches
      - Synergy interaction boosts dual semantic+lexical agreement
      - Missing requested identifiers and sprawling keyword spam are penalized
    """
    cos_raw = x[:, 0]
    cos_pos = x[:, 1]
    cos_z = x[:, 2]
    cos_rank = x[:, 3]
    cos_gap = x[:, 4]
    overlap = x[:, 5]
    bm25 = x[:, 6]
    bigram = x[:, 7]
    ident_ratio = x[:, 8]
    has_ident = x[:, 9]
    lead_cov = x[:, 10]
    len_norm = x[:, 11]
    density = x[:, 12]
    sem_lex = x[:, 13]
    sem_only = x[:, 14]
    id_miss = x[:, 15]

    logit = (
        2.15 * cos_pos
        + 0.45 * cos_raw
        + 1.35 * cos_z
        + 0.55 * (cos_rank - 0.5)
        + 0.80 * cos_gap
        + 1.10 * overlap
        + 1.30 * bm25
        + 0.70 * bigram
        + 2.35 * (has_ident * ident_ratio)
        + 0.55 * lead_cov
        + 0.30 * density
        + 1.45 * sem_lex
        + 1.25 * sem_only
        - 2.40 * id_miss
        - 0.25 * len_norm * (1.0 - overlap)
        - 2.05
    )
    return np.clip(logit, -5.0, 5.0).astype(np.float32)


def generate_training_and_calib_data(
    n_samples: int = 2048,
    *,
    seed: int = 2026123109,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate diverse, well-conditioned (N, 16) feature rows + target logits."""
    rng = np.random.default_rng(seed)
    rows: list[np.ndarray] = []

    # 1. Real feature-extractor batches covering semantic paraphrases, exact identifiers,
    #    mixed technical RAG, single-doc batches, and noisy distractors.
    scenarios = [
        (
            "feline sleeping on a sofa",
            [
                "A small domestic cat is peacefully napping on a plush living room couch.",
                "Kubernetes horizontal pod autoscaler adjusts replicas based on CPU utilization.",
                "A fluffy kitten curled up asleep on a soft grey armchair in afternoon light.",
                "PostgreSQL vacuum freeze reclaims transaction IDs to prevent wraparound.",
            ],
            [0.86, 0.14, 0.79, 0.11],
        ),
        (
            "HAILO_DEVICE_IN_USE error 73 fix",
            [
                "Opening a Hailo-10H USB dongle from two processes returns HAILO_DEVICE_IN_USE (73); run hailo-hub to multiplex one shared VDevice.",
                "USB accelerator throughput improves with async pipelining and batched frames.",
                "Error 73 in storage drivers can happen when a mount point is already busy.",
                "General guide to troubleshooting Linux USB 3.2 Gen 2 enumeration issues.",
            ],
            [0.64, 0.72, 0.58, 0.67],
        ),
        (
            'how does "CMD_INFER_BATCH" work in hailo_hub_core',
            [
                "In hailo_hub_core, CMD_INFER_BATCH (opcode 5) packs N fixed-size frames and pipelines run_async calls over a single Unix socket round-trip.",
                "Unix domain sockets reduce IPC overhead compared to loopback TCP connections.",
                "hailo_hub_core supports hot-loading HEF models with SHA-256 verification.",
                "Batching neural network requests amortizes host-to-device DMA launch latency.",
            ],
            [0.71, 0.45, 0.69, 0.74],
        ),
        (
            "siglip2 768 dim embeddings latency",
            [
                "SigLIP2-B/16 produces 768-dim L2-normalized text embeddings with 64-token context.",
                "TinyCLIP produces 512-dim text embeddings with 77-token context in 14 ms.",
                "Banana bread recipe with ripe bananas, butter, sugar, flour, and walnuts.",
            ],
            [0.83, 0.66, 0.08],
        ),
    ]

    for query, docs, target_cos in scenarios:
        for _ in range(16):
            q_emb = np.zeros(8, dtype=np.float32)
            q_emb[0] = 1.0
            d_embs = np.zeros((len(docs), 8), dtype=np.float32)
            for idx, c in enumerate(target_cos):
                c_j = float(np.clip(c + rng.normal(0.0, 0.04), -0.3, 0.99))
                d_embs[idx, 0] = c_j
                d_embs[idx, 1] = float(np.sqrt(max(0.0, 1.0 - c_j * c_j)))
            rows.append(extract_rerank_features(query, docs, q_emb, d_embs))

    # 2. Synthetic batch manifold spanning all 16 dimensions smoothly (including N=1 and extremes).
    n_rem = max(256, n_samples - sum(r.shape[0] for r in rows))
    idx_built = 0
    while idx_built < n_rem:
        bsz = 1 if (idx_built % 17 == 0) else int(rng.integers(3, 12))
        bsz = min(bsz, n_rem - idx_built)
        has_id = 1.0 if (rng.random() < 0.45) else 0.0
        cos = rng.uniform(-0.15, 0.96, size=bsz).astype(np.float32)
        cos_max = float(np.max(cos))
        if bsz > 1:
            cos_z = np.clip((cos - float(np.mean(cos))) / max(float(np.std(cos)), 0.05), -2.5, 2.5) / 2.5
            order = np.argsort(cos, kind="mergesort")
            ranks = np.empty(bsz, dtype=np.float32)
            ranks[order] = np.linspace(0.0, 1.0, bsz, dtype=np.float32)
        else:
            cos_z = np.zeros(1, dtype=np.float32)
            ranks = np.full(1, 0.5, dtype=np.float32)

        batch = np.zeros((bsz, RERANK_FEAT_DIM), dtype=np.float32)
        for j in range(bsz):
            c_raw = float(cos[j])
            c_pos = max(0.0, c_raw)
            mode = int(rng.integers(0, 5))
            if mode == 0:
                # Semantic paraphrase (high cos, zero/low lexical overlap)
                overlap = float(rng.uniform(0.0, 0.15))
                bm25 = float(rng.uniform(0.0, 0.18))
                bigram = 0.0
                ident = float(rng.uniform(0.0, 0.2)) if has_id else 0.0
            elif mode == 1:
                # Exact identifier hit
                overlap = float(rng.uniform(0.4, 1.0))
                bm25 = float(rng.uniform(0.45, 1.0))
                bigram = float(rng.uniform(0.2, 1.0))
                ident = float(rng.uniform(0.75, 1.0)) if has_id else 0.0
            elif mode == 2:
                # Semantic decoy missing requested identifier
                overlap = float(rng.uniform(0.2, 0.6))
                bm25 = float(rng.uniform(0.15, 0.5))
                bigram = float(rng.uniform(0.0, 0.35))
                ident = 0.0
            elif mode == 3:
                # Keyword-stuffed long doc with weak semantics
                c_raw = float(rng.uniform(-0.1, 0.35))
                c_pos = max(0.0, c_raw)
                overlap = float(rng.uniform(0.5, 0.9))
                bm25 = float(rng.uniform(0.2, 0.55))
                bigram = float(rng.uniform(0.0, 0.2))
                ident = float(rng.uniform(0.0, 0.4)) if has_id else 0.0
            else:
                # Uniformly distributed general candidate
                overlap = float(rng.uniform(0.0, 1.0))
                bm25 = float(rng.uniform(0.0, 1.0))
                bigram = float(rng.uniform(0.0, overlap + 0.05))
                ident = float(rng.uniform(0.0, 1.0)) if has_id else 0.0

            lead = float(np.clip(overlap * rng.uniform(0.3, 1.25), 0.0, 1.0))
            len_norm = float(rng.uniform(0.15, 1.0))
            density = float(np.clip(overlap * rng.uniform(0.05, 0.6), 0.0, 1.0))
            c_z = float(cos_z[j])

            batch[j, 0] = c_raw
            batch[j, 1] = c_pos
            batch[j, 2] = c_z
            batch[j, 3] = float(ranks[j])
            batch[j, 4] = max(-2.0, min(0.0, c_raw - cos_max))
            batch[j, 5] = overlap
            batch[j, 6] = bm25
            batch[j, 7] = min(1.0, bigram)
            batch[j, 8] = ident
            batch[j, 9] = has_id
            batch[j, 10] = lead
            batch[j, 11] = len_norm
            batch[j, 12] = density
            batch[j, 13] = c_pos * (0.5 * overlap + 0.5 * bm25)
            batch[j, 14] = max(0.0, c_z) * (1.0 - overlap)
            batch[j, 15] = has_id * (1.0 - ident)

        rows.append(batch)
        idx_built += bsz

    x = np.concatenate(rows, axis=0)[:n_samples].astype(np.float32)
    y = _teacher_logit(x)
    return x, y


def train_rerank_weights(
    n_samples: int = 2048,
    steps: int = 1200,
    lr: float = 0.015,
    seed: int = 2026123109,
) -> tuple[RerankWeights, dict]:
    """Deterministically train the 16->32->16->1 ReLU MLP in pure NumPy (Adam)."""
    x, y = generate_training_and_calib_data(n_samples=n_samples, seed=seed)
    rng = np.random.default_rng(seed + 1)

    # He initialization with well-conditioned scales for crisp a16_w16 quantization.
    w1 = (rng.normal(0.0, np.sqrt(2.0 / RERANK_FEAT_DIM), (RERANK_H1_DIM, RERANK_FEAT_DIM))).astype(np.float32)
    b1 = np.full(RERANK_H1_DIM, 0.05, dtype=np.float32)
    w2 = (rng.normal(0.0, np.sqrt(2.0 / RERANK_H1_DIM), (RERANK_H2_DIM, RERANK_H1_DIM))).astype(np.float32)
    b2 = np.full(RERANK_H2_DIM, 0.05, dtype=np.float32)
    w3 = (rng.normal(0.0, np.sqrt(2.0 / RERANK_H2_DIM), (RERANK_OUT_DIM, RERANK_H2_DIM))).astype(np.float32)
    b3 = np.zeros(RERANK_OUT_DIM, dtype=np.float32)

    params = [w1, b1, w2, b2, w3, b3]
    m_state = [np.zeros_like(p) for p in params]
    v_state = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    wd = 1e-4

    y_col = y[:, None]
    n = float(x.shape[0])

    for step in range(1, steps + 1):
        # Cosine LR decay
        cur_lr = lr * 0.5 * (1.0 + float(np.cos(np.pi * (step - 1) / steps)))
        cur_lr = max(cur_lr, lr * 0.05)

        z1 = x @ params[0].T + params[1]
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ params[2].T + params[3]
        h2 = np.maximum(z2, 0.0)
        pred = h2 @ params[4].T + params[5]

        # Huber-like MSE loss on calibrated logits + small L2 weight decay for tight dynamic range.
        diff = pred - y_col
        d_pred = (2.0 / n) * diff

        g_w3 = d_pred.T @ h2 + wd * params[4]
        g_b3 = np.sum(d_pred, axis=0)

        d_h2 = d_pred @ params[4]
        d_z2 = d_h2 * (z2 > 0.0)
        g_w2 = d_z2.T @ h1 + wd * params[2]
        g_b2 = np.sum(d_z2, axis=0)

        d_h1 = d_z2 @ params[2]
        d_z1 = d_h1 * (z1 > 0.0)
        g_w1 = d_z1.T @ x + wd * params[0]
        g_b1 = np.sum(d_z1, axis=0)

        grads = [g_w1, g_b1, g_w2, g_b2, g_w3, g_b3]
        b1_corr = 1.0 - beta1**step
        b2_corr = 1.0 - beta2**step
        for idx, g in enumerate(grads):
            m_state[idx] = beta1 * m_state[idx] + (1.0 - beta1) * g
            v_state[idx] = beta2 * v_state[idx] + (1.0 - beta2) * (g * g)
            m_hat = m_state[idx] / b1_corr
            v_hat = v_state[idx] / b2_corr
            params[idx] = (params[idx] - cur_lr * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)

    weights = RerankWeights(
        w1=params[0][:, :, None, None].copy(),
        b1=params[1].copy(),
        w2=params[2][:, :, None, None].copy(),
        b2=params[3].copy(),
        w3=params[4][:, :, None, None].copy(),
        b3=params[5].copy(),
    )
    preds = score_rerank_cpu(x, weights)
    mae = float(np.mean(np.abs(preds - y)))
    max_err = float(np.max(np.abs(preds - y)))
    corr = float(np.corrcoef(preds, y)[0, 1])
    metrics = {
        "n_samples": int(n_samples),
        "steps": int(steps),
        "logit_mae": round(mae, 5),
        "logit_max_err": round(max_err, 5),
        "pearson_r": round(corr, 6),
        "param_count": int(
            weights.w1.size + weights.b1.size + weights.w2.size + weights.b2.size + weights.w3.size + weights.b3.size
        ),
    }
    return weights, metrics


def export_rerank_onnx(path: str | Path, weights: RerankWeights) -> Path:
    """Export ``16->32->16->1`` Conv1x1 ReLU MLP as opset-13, ir_version=8 ONNX."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    in_edge = helper.make_tensor_value_info("rerank_features", TensorProto.FLOAT, [1, RERANK_FEAT_DIM, 1, 1])
    out_edge = helper.make_tensor_value_info("rerank_logit", TensorProto.FLOAT, [1, RERANK_OUT_DIM, 1, 1])
    inits = [
        numpy_helper.from_array(np.ascontiguousarray(weights.w1, dtype=np.float32), "w1"),
        numpy_helper.from_array(np.ascontiguousarray(weights.b1, dtype=np.float32), "b1"),
        numpy_helper.from_array(np.ascontiguousarray(weights.w2, dtype=np.float32), "w2"),
        numpy_helper.from_array(np.ascontiguousarray(weights.b2, dtype=np.float32), "b2"),
        numpy_helper.from_array(np.ascontiguousarray(weights.w3, dtype=np.float32), "w3"),
        numpy_helper.from_array(np.ascontiguousarray(weights.b3, dtype=np.float32), "b3"),
    ]
    nodes = [
        helper.make_node("Conv", ["rerank_features", "w1", "b1"], ["c1"], kernel_shape=[1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("Conv", ["r1", "w2", "b2"], ["c2"], kernel_shape=[1, 1]),
        helper.make_node("Relu", ["c2"], ["r2"]),
        helper.make_node("Conv", ["r2", "w3", "b3"], ["rerank_logit"], kernel_shape=[1, 1]),
    ]
    graph = helper.make_graph(nodes, "rerank_fusion", [in_edge], [out_edge], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, os.fspath(out_path))
    return out_path


def validate_rerank_onnx(onnx_path: str | Path, weights: RerankWeights, sample_x: np.ndarray, *, atol: float = 1e-4) -> dict:
    import onnx

    path = Path(onnx_path)
    model = onnx.load(os.fspath(path))
    onnx.checker.check_model(model, full_check=True)

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(os.fspath(path), providers=["CPUExecutionProvider"])
        evaluator = f"onnxruntime-{ort.__version__}"

        def _run(x_nchw: np.ndarray) -> float:
            return float(np.asarray(sess.run(None, {"rerank_features": x_nchw})[0], dtype=np.float32).ravel()[0])
    except ImportError:
        from onnx.reference import ReferenceEvaluator

        ref = ReferenceEvaluator(os.fspath(path))
        evaluator = "onnx-reference"

        def _run(x_nchw: np.ndarray) -> float:
            return float(np.asarray(ref.run(None, {"rerank_features": x_nchw})[0], dtype=np.float32).ravel()[0])

    errs = []
    for row in sample_x[:32]:
        x_nchw = row.reshape(1, RERANK_FEAT_DIM, 1, 1).astype(np.float32, copy=False)
        got = _run(x_nchw)
        exp = float(score_rerank_cpu(row, weights))
        errs.append(abs(got - exp))

    max_err = max(errs)
    if max_err > atol:
        raise ValueError(f"ONNX FP32 parity failed: max_abs_err={max_err:.6g} > {atol}")
    return {
        "evaluator": evaluator,
        "samples": len(errs),
        "max_abs_err": max_err,
        "mean_abs_err": sum(errs) / len(errs),
        "passed": True,
    }


def compile_rerank_hef(
    onnx_path: str | Path,
    calib_nhwc: np.ndarray,
    out_hef: str | Path,
    *,
    hw_arch: str = "hailo10h",
    model_name: str = "rerank_fusion",
) -> dict:
    from hailo_sdk_client import ClientRunner

    onnx_file = Path(onnx_path)
    out_file = Path(out_hef)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    calib_arr = np.ascontiguousarray(calib_nhwc, dtype=np.float32)
    if calib_arr.ndim == 2 and calib_arr.shape[1] == RERANK_FEAT_DIM:
        calib_arr = calib_arr.reshape(-1, 1, 1, RERANK_FEAT_DIM)

    runner = ClientRunner(hw_arch=hw_arch)
    runner.translate_onnx_model(os.fspath(onnx_file), model_name)
    runner.load_model_script(RERANK_DFC_MODEL_SCRIPT)
    runner.optimize(calib_arr)
    hef_bytes = bytes(runner.compile())
    out_file.write_bytes(hef_bytes)

    return {
        "model_name": model_name,
        "hw_arch": hw_arch,
        "precision": "a16_w16",
        "calib_samples": int(calib_arr.shape[0]),
        "hef_path": os.fspath(out_file),
        "hef_bytes": len(hef_bytes),
        "hef_sha256": hashlib.sha256(hef_bytes).hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & compile Hailo-10H rerank_fusion.hef (a16_w16)")
    ap.add_argument("--out-dir", default="./build/rerank", help="Output directory for ONNX/calib/HEF artifacts")
    ap.add_argument("--calib-samples", type=int, default=1024)
    ap.add_argument("--compile-hef", action="store_true", help="Compile rerank_fusion.hef via Hailo DFC")
    ap.add_argument("--retrain", action="store_true", help="Retrain weights from scratch instead of using frozen weights")
    ap.add_argument("--hw-arch", default="hailo10h")
    ap.add_argument("--print-b64", action="store_true", help="Print base64 frozen weights for hub/rerank_fusion.py")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.retrain or not FROZEN_WEIGHTS_B64:
        weights, metrics = train_rerank_weights()
    else:
        weights = default_rerank_weights()
        eval_x, eval_y = generate_training_and_calib_data(n_samples=2048, seed=2026123109)
        preds = score_rerank_cpu(eval_x, weights)
        metrics = {
            "source": "frozen",
            "n_samples": int(eval_x.shape[0]),
            "logit_mae": round(float(np.mean(np.abs(preds - eval_y))), 5),
            "logit_max_err": round(float(np.max(np.abs(preds - eval_y))), 5),
            "pearson_r": round(float(np.corrcoef(preds, eval_y)[0, 1]), 6),
            "param_count": int(
                weights.w1.size + weights.b1.size + weights.w2.size + weights.b2.size + weights.w3.size + weights.b3.size
            ),
        }
    calib_x, _ = generate_training_and_calib_data(n_samples=args.calib_samples, seed=2026123110)
    calib_nhwc = calib_x.reshape(-1, 1, 1, RERANK_FEAT_DIM)
    calib_path = out_dir / "rerank_fusion_calib.npy"
    np.save(calib_path, calib_nhwc)

    report: dict = {"train": metrics, "calib_path": os.fspath(calib_path)}

    # Quick sanity check on semantic paraphrase & exact-identifier scenarios.
    q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    f_sem = extract_rerank_features(
        "feline sleeping on a sofa",
        ["A cat napping on a couch.", "Kubernetes pod eviction policy."],
        q_emb,
        np.array([[0.88, 0.47, 0.0, 0.0], [0.12, 0.99, 0.0, 0.0]], dtype=np.float32),
    )
    s_sem = logits_to_scores(score_rerank_cpu(f_sem, weights))
    assert s_sem[0] > s_sem[1] + 0.35, f"semantic sanity check failed: {s_sem}"

    f_id = extract_rerank_features(
        "HAILO_DEVICE_IN_USE error 73 fix",
        [
            "General USB accelerator troubleshooting guide.",
            "Opening one dongle from two processes raises HAILO_DEVICE_IN_USE (73); use hailo-hub.",
        ],
        q_emb,
        np.array([[0.72, 0.69, 0.0, 0.0], [0.65, 0.76, 0.0, 0.0]], dtype=np.float32),
    )
    s_id = logits_to_scores(score_rerank_cpu(f_id, weights))
    assert s_id[1] > s_id[0] + 0.20, f"identifier sanity check failed: {s_id}"
    report["sanity"] = {
        "semantic_scores": [round(float(v), 4) for v in s_sem],
        "identifier_scores": [round(float(v), 4) for v in s_id],
    }

    try:
        onnx_path = export_rerank_onnx(out_dir / "rerank_fusion.onnx", weights)
        val = validate_rerank_onnx(onnx_path, weights, calib_x)
        report["onnx"] = {
            "path": os.fspath(onnx_path),
            "bytes": onnx_path.stat().st_size,
            "sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
            "validation": val,
        }
    except ImportError as exc:
        report["onnx"] = {"skipped": str(exc)}

    if args.compile_hef:
        hef_info = compile_rerank_hef(
            out_dir / "rerank_fusion.onnx",
            calib_nhwc,
            out_dir / "rerank_fusion.hef",
            hw_arch=args.hw_arch,
        )
        report["hef"] = hef_info

    (out_dir / "rerank_fusion_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.print_b64:
        print("\nFROZEN_WEIGHTS_B64:")
        print(pack_weights_b64(weights))


if __name__ == "__main__":
    main()
