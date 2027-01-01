#!/usr/bin/env python3
"""Prepare local SigLIP2-B/16 tokenizer assets and mmap-ready token embeddings.

Downloads ``tokenizer.json`` and ``tokenizer_config.json`` from Hugging Face
(``google/siglip2-base-patch16-224`` by default) and extracts ONLY the
``text_model.embeddings.token_embedding.weight`` tensor (``[256000, 768]``) via
HTTP Range request (or a local ``model.safetensors`` file) into a compact,
mmap-friendly ``token_embedding.npy`` (float16, ~393 MB).

Zero PyTorch / Transformers dependency — requires only Python stdlib + NumPy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np

DEFAULT_REPO = "google/siglip2-base-patch16-224"
EMBED_TENSOR_KEY = "text_model.embeddings.token_embedding.weight"
_CHUNK_BYTES = 8 * 1024 * 1024


def _hf_resolve_url(repo_id: str, filename: str) -> str:
    return f"https://huggingface.co/{repo_id}/resolve/main/{filename}"


def _auth_headers() -> dict[str, str]:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    hdrs = {"User-Agent": "hailo-usb-hub/prepare_siglip2_tokenizer"}
    if tok:
        hdrs["Authorization"] = f"Bearer {tok.strip()}"
    return hdrs


def _download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers=_auth_headers())
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while True:
            buf = resp.read(_CHUNK_BYTES)
            if not buf:
                break
            out.write(buf)
    os.replace(tmp, dest)


def _read_safetensors_header(source: Path | str) -> tuple[dict, int]:
    if isinstance(source, Path):
        with open(source, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        return hdr, 8 + hdr_len

    # Remote HTTP Range probe for safetensors header (first 8 bytes, then exact header).
    req0 = urllib.request.Request(source, headers={**_auth_headers(), "Range": "bytes=0-7"})
    with urllib.request.urlopen(req0, timeout=60) as resp:
        hdr_len = struct.unpack("<Q", resp.read(8))[0]
    if hdr_len <= 0 or hdr_len > 32 * 1024 * 1024:
        raise ValueError(f"Unexpected safetensors header size: {hdr_len}")
    req1 = urllib.request.Request(
        source, headers={**_auth_headers(), "Range": f"bytes=8-{8 + hdr_len - 1}"}
    )
    with urllib.request.urlopen(req1, timeout=60) as resp:
        hdr = json.loads(resp.read(hdr_len).decode("utf-8"))
    return hdr, 8 + hdr_len


def _dtype_from_safetensors(code: str) -> np.dtype:
    mapping = {"F32": np.dtype("<f4"), "F16": np.dtype("<f2"), "BF16": np.dtype("<u2")}
    if code not in mapping:
        raise ValueError(f"Unsupported safetensors dtype {code!r}")
    return mapping[code]


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def extract_token_embedding(
    source: Path | str,
    dest_npy: Path,
    *,
    out_dtype: str = "float16",
    tensor_key: str = EMBED_TENSOR_KEY,
) -> dict:
    hdr, data_base = _read_safetensors_header(source)
    if tensor_key not in hdr:
        raise KeyError(f"Tensor {tensor_key!r} not found in safetensors header")
    meta = hdr[tensor_key]
    st_dtype = str(meta["dtype"])
    shape = tuple(int(x) for x in meta["shape"])
    if len(shape) != 2 or shape[1] != 768:
        raise ValueError(f"Expected 2-D (*, 768) embedding matrix, got shape={shape}")
    start_off, end_off = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    total_bytes = end_off - start_off
    src_np_dtype = _dtype_from_safetensors(st_dtype)
    row_bytes = shape[1] * src_np_dtype.itemsize
    if total_bytes != shape[0] * row_bytes:
        raise ValueError(f"Byte size mismatch: {total_bytes} != {shape[0] * row_bytes}")

    target_dtype = np.float16 if out_dtype == "float16" else np.float32
    out_arr = np.empty(shape, dtype=target_dtype)

    def _consume_stream(stream) -> None:
        leftover = b""
        row_idx = 0
        remaining = total_bytes
        while row_idx < shape[0] and remaining > 0:
            chunk = stream.read(min(_CHUNK_BYTES, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            buf = leftover + chunk
            n_rows = len(buf) // row_bytes
            take_bytes = n_rows * row_bytes
            leftover = buf[take_bytes:]
            if n_rows == 0:
                continue
            raw_rows = np.frombuffer(buf[:take_bytes], dtype=src_np_dtype).reshape(n_rows, shape[1])
            if st_dtype == "BF16":
                raw_rows = _bf16_to_f32(raw_rows)
            out_arr[row_idx : row_idx + n_rows] = raw_rows.astype(target_dtype, copy=False)
            row_idx += n_rows
        if row_idx != shape[0] or leftover:
            raise EOFError(
                f"Truncated tensor stream: read {row_idx}/{shape[0]} rows (leftover={len(leftover)}B)"
            )

    if isinstance(source, Path):
        with open(source, "rb") as f:
            f.seek(data_base + start_off)
            _consume_stream(f)
    else:
        abs_start = data_base + start_off
        abs_end = data_base + end_off - 1
        req = urllib.request.Request(
            source,
            headers={**_auth_headers(), "Range": f"bytes={abs_start}-{abs_end}"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            _consume_stream(resp)

    if not np.isfinite(out_arr).all():
        raise ValueError("Extracted token_embedding contains non-finite values")

    dest_npy.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_npy.with_suffix(".tmp.npy")
    np.save(tmp, out_arr)
    os.replace(tmp, dest_npy)

    h = hashlib.sha256()
    with open(dest_npy, "rb") as f:
        while True:
            b = f.read(_CHUNK_BYTES)
            if not b:
                break
            h.update(b)
    return {
        "path": os.fspath(dest_npy),
        "shape": list(shape),
        "dtype": str(out_arr.dtype),
        "bytes": dest_npy.stat().st_size,
        "sha256": h.hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare SigLIP2-B/16 tokenizer + token_embedding.npy")
    ap.add_argument(
        "--out-dir",
        default=os.environ.get("HAILO_SIGLIP2_TOK_DIR", "./models/tokenizers/siglip2"),
        help="Target directory for tokenizer.json, tokenizer_config.json, and token_embedding.npy",
    )
    ap.add_argument("--repo-id", default=DEFAULT_REPO, help="Hugging Face repo ID")
    ap.add_argument("--safetensors", default="", help="Optional local model.safetensors path")
    ap.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    ap.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("tokenizer.json", "tokenizer_config.json"):
        dest = out_dir / fname
        if args.force or not dest.is_file():
            print(f"[prepare_siglip2] Downloading {fname} -> {dest}", file=sys.stderr)
            _download_file(_hf_resolve_url(args.repo_id, fname), dest)

    emb_npy = out_dir / "token_embedding.npy"
    if args.force or not emb_npy.is_file():
        src: Path | str = Path(args.safetensors) if args.safetensors else _hf_resolve_url(args.repo_id, "model.safetensors")
        print(f"[prepare_siglip2] Extracting {EMBED_TENSOR_KEY} ({args.dtype}) -> {emb_npy}", file=sys.stderr)
        info = extract_token_embedding(src, emb_npy, out_dtype=args.dtype)
    else:
        arr = np.load(emb_npy, mmap_mode="r")
        info = {
            "path": os.fspath(emb_npy),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "bytes": emb_npy.stat().st_size,
            "cached": True,
        }
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
