"""Kiểm tra TimingMiddleware ghi đúng mốc thời gian và req_id (không cần mô hình AI)."""
import json

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.core import timing
from app.core.timing import TimingMiddleware


def _make_app(tmp_path, enabled=True):
    app = FastAPI()

    @app.post("/api/process/detect")
    async def detect(request: Request):
        body = await request.body()
        timing.mark("decoded")
        timing.mark("yolo_done")
        timing.note(audio_id="abc123", ignored=None)
        return {"n": len(body)}

    @app.get("/health")
    async def health():
        return {"ok": True}

    app.add_middleware(TimingMiddleware, enabled=enabled, log_dir=tmp_path)
    return app


def _records(tmp_path):
    lines = []
    for f in tmp_path.glob("timing_*.jsonl"):
        lines += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x]
    return lines


def test_records_marks_and_req_id(tmp_path):
    client = TestClient(_make_app(tmp_path))
    r = client.post(
        "/api/process/detect",
        content=b"\xff\xd8" + b"x" * 5000,
        headers={"Content-Type": "image/jpeg", "X-Req-Id": "deadbeef-0001"},
    )
    assert r.status_code == 200
    client.get("/health")  # không thuộc prefix -> không ghi

    recs = _records(tmp_path)
    assert len(recs) == 1
    rec = recs[0]
    assert rec["req_id"] == "deadbeef-0001"
    assert rec["status"] == 200
    assert rec["body_bytes"] == 5002
    assert rec["extra"] == {"audio_id": "abc123"}
    m = rec["marks_ms"]
    for key in ("body_done", "decoded", "yolo_done", "resp_start", "resp_end"):
        assert key in m
    assert m["body_done"] <= m["decoded"] <= m["yolo_done"] <= m["resp_start"] <= m["resp_end"]


def test_disabled_writes_nothing(tmp_path):
    client = TestClient(_make_app(tmp_path, enabled=False))
    client.post("/api/process/detect", content=b"x", headers={"Content-Type": "image/jpeg"})
    assert _records(tmp_path) == []


def test_mark_outside_request_is_noop():
    timing.mark("x")
    timing.note(a=1)
