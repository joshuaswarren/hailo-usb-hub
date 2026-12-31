#!/usr/bin/env python3
"""Offline & live verification tests for hailo-hub."""
import base64
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave

import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
for _cand in (os.path.join(_HERE, "scripts"), os.path.join(_HERE, "..", "scripts")):
    if os.path.isdir(_cand):
        sys.path.insert(0, _cand)
from hailo_hub_api import ClipBPETokenizer, decode_audio_to_16k_f32, parse_hailo_nms_by_class
from hailo_hub_client import CMD_INFER_BATCH, HailoHubClient, HailoHubError
import hailo_usb_reset_if_wedged as usb_reset


def test_tokenizer_parity():
    tok_path = os.environ.get(
        "HAILO_HUB_TOK_JSON",
        os.path.expanduser("~/scratch/hailo-ugen300/models/tokenizers/tinyclip/tokenizer.json"),
    )
    if not os.path.isfile(tok_path):
        print(f"SKIP: tokenizer parity ({tok_path} not present)")
        return
    ours = ClipBPETokenizer(tok_path, max_length=77)
    samples = [
        "a photo of a cat",
        "Write a C++20 lock-free ring buffer",
        "Hello, world! 123",
        "Analyze the trade-offs of distributed consensus protocols",
        "What's the weather in Austin, TX? It's 72F!",
        "a cute golden retriever puppy playing on grass",
    ]
    ref_py = os.environ.get("HAILO_HUB_TOK_REF_PY", sys.executable)
    ref_code = (
        "import json, sys; from tokenizers import Tokenizer; "
        f"t = Tokenizer.from_file({tok_path!r}); "
        "print(json.dumps([t.encode(s).ids for s in json.loads(sys.argv[1])]))"
    )
    proc = subprocess.run([ref_py, "-c", ref_code, json.dumps(samples)], text=True, capture_output=True)
    if proc.returncode != 0:
        print("SKIP: tokenizer parity (reference tokenizers package not installed)")
        return
    refs = json.loads(proc.stdout)
    for s, ref_ids in zip(samples, refs):
        got_ids, last_tok = ours.encode(s)
        assert got_ids.shape == (77,), f"bad shape {got_ids.shape}"
        assert list(got_ids[: len(ref_ids)]) == ref_ids, f"mismatch on {s!r}: {list(got_ids[:len(ref_ids)])} != {ref_ids}"
        assert last_tok == len(ref_ids) - 1, f"bad last_tok {last_tok} != {len(ref_ids) - 1}"
        assert all(int(x) == 49407 for x in got_ids[len(ref_ids) :]), "padding must be EOS(49407)"
    print(f"PASS: tokenizer parity ({len(samples)} prompts exact match with HF tokenizers)")


def test_audio_and_nms():
    # Generate 0.5s 48kHz stereo 16-bit WAV -> verify resample to 16kHz mono f32.
    buf = io.BytesIO()
    sr = 48000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    sig = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    stereo = np.stack([sig, sig], axis=1).reshape(-1)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    pcm_bytes, dur = decode_audio_to_16k_f32(buf.getvalue())
    assert abs(dur - 0.5) < 0.01, f"bad resampled dur={dur}"
    assert len(pcm_bytes) == 8000 * 4, f"bad pcm len={len(pcm_bytes)}"

    # Synthetic HAILO_NMS_BY_CLASS payload: class 0 has 1 box, class 16 (dog) has 1 box.
    arr = []
    for c in range(80):
        if c == 0:
            arr.extend([1.0, 0.1, 0.2, 0.8, 0.9, 0.92])
        elif c == 16:
            arr.extend([1.0, 0.3, 0.4, 0.7, 0.8, 0.65])
        else:
            arr.append(0.0)
    raw = np.asarray(arr, dtype="<f4").tobytes()
    dets = parse_hailo_nms_by_class(
        raw, 80, 0.25, {"orig_w": 640, "orig_h": 640, "scale": 1.0, "pad_x": 0, "pad_y": 0, "size": 640}
    )
    assert len(dets) == 2 and dets[0]["label"] == "person" and dets[1]["label"] == "dog", dets
    print("PASS: WAV 48kHz->16kHz resample & HAILO_NMS_BY_CLASS parser")


def test_mock_end_to_end():
    hub_dir = os.path.dirname(os.path.abspath(__file__))
    core_bin = os.environ.get("HAILO_HUB_CORE_BIN", os.path.join(hub_dir, "hailo_hub_core"))
    if not os.path.isfile(core_bin):
        print(f"SKIP: mock end-to-end ({core_bin} not built)")
        return
    with tempfile.TemporaryDirectory() as td:
        sock = os.path.join(td, "mock.sock")
        cfg = os.path.join(td, "slots.conf")
        with open(cfg, "w") as f:
            f.write(
                "whisper /tmp/Whisper-Base.hef\n"
                "tinyclip_text /tmp/tinyclip.hef float32 float32\n"
                "clip_image /tmp/clip_image.hef uint8 float32\n"
                "yolov8s /tmp/yolov8s.hef uint8 auto\n"
                "resnet50 /tmp/resnet50.hef uint8 float32\n"
                "mobilenet_v2 /tmp/mobilenet_v2.hef auto auto\n"
            )
        port = 18895
        core = subprocess.Popen(
            [core_bin, "--sock", sock, "--config", cfg, "--mock"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        api = None
        try:
            for _ in range(50):
                if os.path.exists(sock):
                    break
                time.sleep(0.05)
            assert os.path.exists(sock), "mock core failed to create socket"

            cli = HailoHubClient(sock)
            info = cli.list_slots()
            assert set(info["slots"].keys()) >= {"tinyclip_text", "clip_image", "yolov8s", "resnet50", "mobilenet_v2"}

            # Concurrent CMD_INFER + CMD_WHISPER + CMD_LOAD stress check.
            errs = []
            def worker(idx):
                try:
                    c = HailoHubClient(sock)
                    out, _ = c.infer("mobilenet_v2", bytes(224 * 224 * 3))
                    assert len(out) == 1001
                    txt, _ = c.whisper(bytes(16000 * 4))
                    assert "mock transcription" in txt
                except Exception as e:
                    errs.append(e)
            ts = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
            for t in ts: t.start()
            for t in ts: t.join()
            assert not errs, f"concurrent mock errors: {errs}"

            # Hot-load check.
            loaded = cli.load_slot("tile_slot", "/tmp/fake_tile.hef")
            assert loaded["in_bytes"] > 0

            # Persistent keep-alive fd reuse + transparent 1-shot reconnect + persistent=False.
            with HailoHubClient(sock, persistent=True) as pcli:
                pcli.list_slots()
                fd1 = pcli._local.sock.fileno()
                pcli.list_slots()
                fd2 = pcli._local.sock.fileno()
                assert fd1 == fd2, f"persistent socket did not reuse fd ({fd1} != {fd2})"
                # Simulate dropped peer socket -> next call must transparently reconnect.
                pcli._local.sock.close()
                info_reconn = pcli.list_slots()
                assert "slots" in info_reconn
                assert pcli._local.sock is not None

            with HailoHubClient(sock, persistent=False) as ocli:
                assert "slots" in ocli.list_slots()
                assert getattr(ocli._local, "sock", None) is None

            # CMD_INFER_BATCH = 5 parity vs N x CMD_INFER (list & packed forms).
            rng = np.random.default_rng(42)
            frames = [rng.standard_normal(77 * 512).astype("<f4").tobytes() for _ in range(4)]
            ref_outs = b"".join(cli.infer("tinyclip_text", f)[0] for f in frames)
            batch_list_out, _ = cli.infer_batch("tinyclip_text", frames)
            assert batch_list_out == ref_outs, "CMD_INFER_BATCH list form mismatch vs CMD_INFER"
            batch_packed_out, _ = cli.infer_batch("tinyclip_text", b"".join(frames), count=4)
            assert batch_packed_out == ref_outs, "CMD_INFER_BATCH packed form mismatch vs CMD_INFER"

            # Batch error paths: bad size, unknown slot, zero count (raw wire + client check).
            try:
                cli.infer_batch("tinyclip_text", b"short", count=2)
                raise AssertionError("expected size mismatch on CMD_INFER_BATCH")
            except HailoHubError as e:
                assert e.status == 3, e
            try:
                cli.infer_batch("nonexistent_slot", [b"1234"])
                raise AssertionError("expected not found on CMD_INFER_BATCH")
            except HailoHubError as e:
                assert e.status == 2, e
            try:
                cli._call(CMD_INFER_BATCH, "tinyclip_text", struct.pack("<I", 0))
                raise AssertionError("expected bad request on count=0")
            except HailoHubError as e:
                assert e.status == 1, e

            # Error path check.
            try:
                cli.infer("nonexistent_slot", b"123")
                raise AssertionError("expected error on nonexistent slot")
            except HailoHubError as e:
                assert e.status == 2
            cli.close()

            api = subprocess.Popen(
                [sys.executable, os.path.join(hub_dir, "hailo_hub_api.py"), "--port", str(port), "--sock", sock],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            base = f"http://127.0.0.1:{port}"
            for _ in range(50):
                try:
                    with urllib.request.urlopen(f"{base}/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.05)

            def req_json(path, payload=None):
                data = None if payload is None else json.dumps(payload).encode()
                hdrs = {} if payload is None else {"Content-Type": "application/json"}
                r = urllib.request.Request(f"{base}{path}", data=data, headers=hdrs)
                with urllib.request.urlopen(r, timeout=10) as resp:
                    return json.loads(resp.read().decode())

            assert req_json("/health")["status"] == "ok"
            status_doc = req_json("/v1/status")
            assert "slots" in status_doc
            if status_doc.get("text_embedder", {}).get("loaded", True):
                emb = req_json("/v1/embeddings", {"input": ["hello world", "write rust code"]})
                assert len(emb["data"]) == 2 and len(emb["data"][0]["embedding"]) == 512
                rt = req_json("/v1/route", {"prompt": "Write a C++17 lock-free ring buffer"})
                assert rt["route"] in ("Qwen4-35B-A3B", "Inkling-2-Mini", "selfforge-35b")

            # Test image endpoints with a synthetic PNG.
            ibuf = io.BytesIO()
            Image.new("RGB", (320, 240), (80, 120, 200)).save(ibuf, format="PNG")
            b64_img = base64.b64encode(ibuf.getvalue()).decode()
            assert req_json("/v1/vision/detect", {"image_b64": b64_img})["model"] == "yolov8s"
            cls = req_json("/v1/vision/classify", {"image_b64": b64_img})
            assert cls["predictions"][0]["class_id"] == 281
            vemb = req_json("/v1/vision/embed", {"image_b64": b64_img})
            assert vemb["dim"] == 512

            # Test audio endpoint with synthetic f32 PCM.
            ab64 = base64.b64encode(np.zeros(16000, dtype="<f4").tobytes()).decode()
            aud = req_json("/v1/audio/transcriptions", {"audio_b64": ab64, "format": "f32"})
            assert "mock transcription" in aud["text"]
            print("PASS: full mock C++ core + Python API end-to-end suite")
        finally:
            if api: api.terminate(); api.wait(timeout=5)
            core.terminate(); core.wait(timeout=5)


def test_usb_reset_policy():
    # Clean systemd exit must NEVER reset.
    do, _ = usb_reset.should_reset(
        from_systemd=True,
        env={"SERVICE_RESULT": "success", "EXIT_CODE": "exited", "EXIT_STATUS": "0"},
        scan_fn=lambda: False,
    )
    assert not do, "clean systemd exit must never reset"

    # Exit 74 (HAILO_OUT_OF_PHYSICAL_DEVICES) or OOM/SIGKILL must reset.
    for env in (
        {"SERVICE_RESULT": "exit-code", "EXIT_CODE": "exited", "EXIT_STATUS": "74"},
        {"SERVICE_RESULT": "oom-kill", "EXIT_CODE": "killed", "EXIT_STATUS": "KILL"},
        {"SERVICE_RESULT": "signal", "EXIT_CODE": "killed", "EXIT_STATUS": "KILL"},
    ):
        do, _ = usb_reset.should_reset(from_systemd=True, env=env, scan_fn=lambda: True)
        assert do, f"expected reset for {env}"

    # Generic non-zero exit must NOT reset if hailortcli scan is healthy.
    do, _ = usb_reset.should_reset(
        from_systemd=True,
        env={"SERVICE_RESULT": "exit-code", "EXIT_CODE": "exited", "EXIT_STATUS": "1"},
        scan_fn=lambda: True,
    )
    assert not do, "healthy scan on generic exit=1 must not reset"

    # Generic non-zero exit MUST reset if hailortcli scan fails.
    do, _ = usb_reset.should_reset(
        from_systemd=True,
        env={"SERVICE_RESULT": "exit-code", "EXIT_CODE": "exited", "EXIT_STATUS": "1"},
        scan_fn=lambda: False,
    )
    assert do, "failed scan on exit=1 must reset"

    # Standalone mode checks scan_fn.
    assert not usb_reset.should_reset(scan_fn=lambda: True)[0]
    assert usb_reset.should_reset(scan_fn=lambda: False)[0]

    # Sysfs discovery matches ASUS UGen300 (0b05:1d6f) and Hailo (1e60:*), ignores others.
    with tempfile.TemporaryDirectory() as td:
        for name, vid, pid, bus, dev in (
            ("2-1", "0b05", "1d6f", "2", "5"),
            ("3-1", "1e60", "2864", "3", "7"),
            ("4-1", "04e8", "61f5", "4", "2"),
        ):
            d = os.path.join(td, name)
            os.makedirs(d)
            for fn, val in (("idVendor", vid), ("idProduct", pid), ("busnum", bus), ("devnum", dev)):
                with open(os.path.join(d, fn), "w") as f:
                    f.write(val + "\n")
        nodes = usb_reset.find_hailo_usb_nodes(sysfs_root=td)
        assert nodes == [
            ("/dev/bus/usb/002/005", "0b05", "1d6f"),
            ("/dev/bus/usb/003/007", "1e60", "2864"),
        ], nodes
    print("PASS: USB auto-reset policy & sysfs matcher")


if __name__ == "__main__":
    test_tokenizer_parity()
    test_audio_and_nms()
    test_usb_reset_policy()
    test_mock_end_to_end()
