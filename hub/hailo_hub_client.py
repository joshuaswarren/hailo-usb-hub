"""Thin thread-safe binary IPC client for hailo_hub_core (/tmp/hailo-hub.sock)."""
from collections.abc import Sequence
import json
import socket
import struct
import threading
import weakref

CMD_LIST        = 0
CMD_INFER       = 1
CMD_WHISPER     = 2
CMD_LOAD        = 3
CMD_INFER_BATCH = 5

REQ_HDR  = struct.Struct("<BHI")
RESP_HDR = struct.Struct("<BII")
BATCH_HDR = struct.Struct("<I")
_COALESCE_LIMIT = 65536


class HailoHubError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"hailo-hub error status={status}: {message}")
        self.status = status
        self.message = message


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:])
        if r == 0:
            raise ConnectionError("hailo-hub socket closed unexpectedly")
        got += r
    return bytes(buf)


class _ThreadSockGuard:
    """Sentinel stored on threading.local() so thread exit closes its socket via weakref.finalize."""

    __slots__ = ("__weakref__",)


def _cleanup_sock(
    sock: socket.socket, lock: threading.Lock, open_socks: set[socket.socket]
) -> None:
    with lock:
        open_socks.discard(sock)
    try:
        sock.close()
    except OSError:
        pass


class HailoHubClient:
    """Thread-safe Unix socket client for hailo_hub_core.

    When ``persistent=True`` (default), each thread reuses a keep-alive Unix
    socket with transparent 1-shot reconnect on broken pipe/EOF. When
    ``persistent=False``, each call uses a fresh 1-shot connection.
    """

    def __init__(
        self,
        sock_path: str = "/tmp/hailo-hub.sock",
        timeout: float = 60.0,
        persistent: bool = True,
    ):
        self.sock_path = sock_path
        self.timeout = timeout
        self.persistent = bool(persistent)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._open_socks: set[socket.socket] = set()

    def _connect(self) -> socket.socket:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self.sock_path)
        return s

    def _get_sock(self) -> socket.socket:
        s = getattr(self._local, "sock", None)
        if s is None:
            s = self._connect()
            with self._lock:
                self._open_socks.add(s)
            guard = _ThreadSockGuard()
            self._local.sock = s
            self._local._guard = guard
            self._local._fin = weakref.finalize(guard, _cleanup_sock, s, self._lock, self._open_socks)
        return s

    def _drop_sock(self) -> None:
        fin = getattr(self._local, "_fin", None)
        if fin is not None:
            self._local._fin = None
            fin.detach()
        self._local._guard = None
        s = getattr(self._local, "sock", None)
        if s is not None:
            self._local.sock = None
            _cleanup_sock(s, self._lock, self._open_socks)

    def close_thread_socket(self) -> None:
        """Close and release only the calling thread's persistent socket, if any."""
        self._drop_sock()

    def close(self) -> None:
        """Close all persistent sockets opened by this client."""
        self._drop_sock()
        with self._lock:
            socks = list(self._open_socks)
            self._open_socks.clear()
        for s in socks:
            try:
                s.close()
            except OSError:
                pass

    def __enter__(self) -> "HailoHubClient":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _send_and_recv(
        self, sock: socket.socket, frame: bytes, payload: bytes | bytearray | memoryview
    ) -> tuple[bytes, int]:
        if payload:
            if len(payload) <= _COALESCE_LIMIT:
                sock.sendall(frame + bytes(payload))
            else:
                sock.sendall(frame)
                sock.sendall(payload)
        else:
            sock.sendall(frame)
        chunk = sock.recv(65536)
        if not chunk:
            raise ConnectionError("hailo-hub socket closed unexpectedly")
        if len(chunk) < RESP_HDR.size:
            chunk += _recv_exact(sock, RESP_HDR.size - len(chunk))
        status, out_len, infer_us = RESP_HDR.unpack_from(chunk, 0)
        have = len(chunk) - RESP_HDR.size
        if have >= out_len:
            data = chunk[RESP_HDR.size : RESP_HDR.size + out_len]
        else:
            data = chunk[RESP_HDR.size :] + _recv_exact(sock, out_len - have)
        if status != 0:
            raise HailoHubError(status, data.decode("utf-8", errors="replace"))
        return data, infer_us

    def _call(
        self, cmd: int, name: str = "", payload: bytes | bytearray | memoryview = b""
    ) -> tuple[bytes, int]:
        name_b = name.encode("utf-8")
        frame = REQ_HDR.pack(cmd, len(name_b), len(payload)) + name_b
        if not self.persistent:
            s = self._connect()
            try:
                return self._send_and_recv(s, frame, payload)
            finally:
                try:
                    s.close()
                except OSError:
                    pass

        last_err: Exception | None = None
        for attempt in range(2):
            try:
                s = self._get_sock()
                return self._send_and_recv(s, frame, payload)
            except (BrokenPipeError, ConnectionResetError, ConnectionError, OSError) as exc:
                self._drop_sock()
                last_err = exc
                if attempt == 1:
                    raise
        assert last_err is not None
        raise last_err

    def list_slots(self) -> dict:
        data, _ = self._call(CMD_LIST)
        return json.loads(data.decode("utf-8"))

    def infer(self, slot: str, raw_input: bytes | bytearray | memoryview) -> tuple[bytes, int]:
        return self._call(CMD_INFER, slot, raw_input)

    def infer_batch(
        self,
        slot: str,
        frames: bytes | bytearray | memoryview | Sequence[bytes | bytearray | memoryview],
        count: int | None = None,
    ) -> tuple[bytes, int]:
        """Run N packed fixed-size frames in a single round-trip (CMD_INFER_BATCH=5)."""
        if isinstance(frames, (bytes, bytearray, memoryview)):
            if count is None:
                raise ValueError("count is required when frames is a packed buffer")
            n = int(count)
            body = bytes(frames)
        else:
            frame_list = [bytes(f) for f in frames]
            n = len(frame_list) if count is None else int(count)
            if n != len(frame_list):
                raise ValueError(f"count={n} does not match len(frames)={len(frame_list)}")
            body = b"".join(frame_list)
        if n <= 0:
            raise ValueError("infer_batch requires count >= 1")
        payload = BATCH_HDR.pack(n) + body
        return self._call(CMD_INFER_BATCH, slot, payload)

    def rerank_scores(
        self,
        feature_rows: Sequence[Sequence[float]],
        slot: str = "rerank_fusion",
        max_batch: int = 512,
    ) -> tuple[list[float], int]:
        """Score N 16-dim rerank feature rows in pipelined CMD_INFER_BATCH call(s)."""
        if not feature_rows:
            raise ValueError("rerank_scores requires at least one feature row")
        if max_batch <= 0 or max_batch > 512:
            raise ValueError(f"max_batch must be in [1, 512], got {max_batch}")
        row_struct = struct.Struct("<16f")
        logits: list[float] = []
        total_us = 0
        for off in range(0, len(feature_rows), max_batch):
            chunk = feature_rows[off : off + max_batch]
            packed = bytearray()
            for row in chunk:
                if len(row) != 16:
                    raise ValueError(f"rerank feature row must have length 16, got {len(row)}")
                packed.extend(row_struct.pack(*(float(v) for v in row)))
            n = len(chunk)
            raw_out, chunk_us = self.infer_batch(slot, packed, count=n)
            if len(raw_out) != n * 4:
                raise ValueError(f"unexpected rerank_fusion output length {len(raw_out)} != {n * 4}")
            logits.extend(struct.unpack(f"<{n}f", raw_out))
            total_us += chunk_us
        return logits, total_us

    def whisper(self, pcm_f32: bytes, language: str = "en") -> tuple[str, int]:
        data, infer_us = self._call(CMD_WHISPER, language, pcm_f32)
        return data.decode("utf-8", errors="replace"), infer_us

    def load_slot(
        self, slot: str, hef_path: str, in_fmt: str = "auto", out_fmt: str = "auto"
    ) -> dict:
        spec = f"{hef_path}|{in_fmt}|{out_fmt}".encode("utf-8")
        data, _ = self._call(CMD_LOAD, slot, spec)
        return json.loads(data.decode("utf-8"))
