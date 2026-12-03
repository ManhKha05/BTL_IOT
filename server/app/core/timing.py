"""Ghi mốc thời gian phía server cho từng request (phục vụ đo độ trễ end-to-end thật).

Bật bằng biến môi trường ``TIMING_LOG=1`` (mặc định tắt, không ảnh hưởng hành vi).
Mỗi request tới ``/api/process/*`` hoặc ``/api/audio/*`` được ghi thành một dòng JSON
trong ``TIMING_LOG_DIR`` (mặc định ``data/timing``), ví dụ::

    {"req_id": "1a2b3c4d-0007", "path": "/api/process/detect", "status": 200,
     "wall_start": 1764750000.123, "body_bytes": 71234,
     "marks_ms": {"body_done": 212.4, "decoded": 221.0, "yolo_done": 405.7,
                  "scene_done": 7950.2, "tts_done": 17480.9,
                  "resp_start": 17483.0, "resp_end": 17483.4},
     "extra": {"audio_id": "..."}}

Mọi mốc tính bằng ms kể từ lúc uvicorn nhận xong header HTTP (t=0, ``time.perf_counter``).
``req_id`` lấy từ header ``X-Req-Id`` do firmware (hw_probe.h) gửi lên; thiếu header thì rỗng.
Script ``tools/measure/aggregate_e2e.py`` ghép file này với log Serial của thiết bị.

Middleware viết dạng ASGI thuần (không dùng BaseHTTPMiddleware) để contextvar
được nhìn thấy trong endpoint và để bắt được thời điểm nhận xong body.
"""
from __future__ import annotations

import contextvars
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

_current: contextvars.ContextVar[Optional["RequestTiming"]] = contextvars.ContextVar(
    "request_timing", default=None
)

DEFAULT_PREFIXES = ("/api/process/", "/api/audio/")


def _env_enabled() -> bool:
    return os.getenv("TIMING_LOG", "false").strip().lower() in ("1", "true", "yes")


class RequestTiming:
    def __init__(self, req_id: str, method: str, path: str) -> None:
        self.t0 = time.perf_counter()
        self.wall_start = time.time()
        self.req_id = req_id
        self.method = method
        self.path = path
        self.status: Optional[int] = None
        self.body_bytes = 0
        self.resp_bytes = 0
        self.marks_ms: Dict[str, float] = {}
        self.extra: Dict[str, Any] = {}

    def mark(self, name: str) -> None:
        # Giữ mốc đầu tiên nếu bị gọi lặp (ví dụ body_first).
        if name not in self.marks_ms:
            self.marks_ms[name] = round((time.perf_counter() - self.t0) * 1000.0, 3)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "req_id": self.req_id,
            "method": self.method,
            "path": self.path,
            "status": self.status,
            "wall_start": round(self.wall_start, 6),
            "body_bytes": self.body_bytes,
            "resp_bytes": self.resp_bytes,
            "marks_ms": self.marks_ms,
            "extra": self.extra,
        }


def mark(name: str) -> None:
    """Đánh dấu một chặng xử lý trong request hiện tại (no-op nếu không đo)."""
    rt = _current.get()
    if rt is not None:
        rt.mark(name)


def note(**fields: Any) -> None:
    """Gắn thêm thông tin (audio_id, engine...) vào bản ghi của request hiện tại."""
    rt = _current.get()
    if rt is not None:
        rt.extra.update({k: v for k, v in fields.items() if v is not None})


class TimingMiddleware:
    def __init__(
        self,
        app,
        enabled: Optional[bool] = None,
        log_dir: Optional[Path] = None,
        prefixes: Iterable[str] = DEFAULT_PREFIXES,
    ) -> None:
        self.app = app
        self.enabled = _env_enabled() if enabled is None else enabled
        default_dir = Path(__file__).resolve().parent.parent.parent / "data" / "timing"
        self.log_dir = Path(log_dir or os.getenv("TIMING_LOG_DIR", "") or default_dir)
        self.prefixes = tuple(prefixes)
        self._lock = threading.Lock()

    async def __call__(self, scope, receive, send):
        if (
            not self.enabled
            or scope.get("type") != "http"
            or not scope.get("path", "").startswith(self.prefixes)
        ):
            await self.app(scope, receive, send)
            return

        req_id = ""
        for key, value in scope.get("headers", []):
            if key == b"x-req-id":
                req_id = value.decode("latin-1")[:64]
                break
        rt = RequestTiming(req_id, scope.get("method", ""), scope.get("path", ""))
        token = _current.set(rt)

        async def timed_receive():
            message = await receive()
            if message.get("type") == "http.request":
                rt.body_bytes += len(message.get("body", b""))
                rt.mark("body_first")
                if not message.get("more_body", False):
                    rt.mark("body_done")
            return message

        async def timed_send(message):
            mtype = message.get("type")
            if mtype == "http.response.start":
                rt.status = message.get("status")
                rt.mark("resp_start")
            elif mtype == "http.response.body":
                rt.resp_bytes += len(message.get("body", b""))
                if not message.get("more_body", False):
                    await send(message)
                    rt.mark("resp_end")
                    return
            await send(message)

        try:
            await self.app(scope, timed_receive, timed_send)
        finally:
            _current.reset(token)
            self._write(rt)

    def _write(self, rt: RequestTiming) -> None:
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            path = self.log_dir / f"timing_{datetime.now():%Y%m%d}.jsonl"
            line = json.dumps(rt.to_dict(), ensure_ascii=False)
            with self._lock, open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:  # đo đạc không bao giờ được làm hỏng request
            pass
