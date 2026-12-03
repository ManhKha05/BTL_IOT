#!/usr/bin/env python3
"""Raw-frame capture server for building the HN-ChestCam dataset.

The unmodified ESP32-CAM firmware POSTs a raw JPEG body (Content-Type: image/jpeg)
to ``SERVER_BASE + /api/process/detect`` (short press) or ``/api/process/ocr``
(long press). Run this script *instead of* the AI server, on the same host/port the
firmware points to, and every button press saves the untouched OV2640 JPEG plus a
JSON sidecar with session metadata.

Only the Python standard library is used, so it runs on any laptop.

Response behaviour
------------------
By default it answers ``{"success": false, ...}``. The firmware then logs
"Processing failed" and returns *without* deinitialising the camera or playing
audio, so captures can be taken back-to-back. With ``--confirm-mp3 FILE`` it
answers ``success: true`` and an ``audio_url`` pointing to that MP3 so the wearer
hears a confirmation (slower: the firmware deinit/reinits the camera around audio).

Privacy: raw frames contain faces and licence plates. Write ``--out`` to an
encrypted drive only, and never upload raw frames anywhere (see
collection_protocol.md §4).

Example
-------
    python capture_server.py --out data/raw --session S01 --route R03 \
        --operator A --operator-height-cm 168 --mount-height-cm 128 --pitch-deg -6 \
        --gait normal --time-slot T1 --weather sunny --lighting day
"""
from __future__ import annotations

import argparse
import json
import struct
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CAPTURE_PATHS = {"/api/process/detect", "/api/process/ocr"}
MAX_BODY = 8 * 1024 * 1024  # UXGA q10 frames are ~50-300 KB


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """Return (width, height) from a JPEG SOF marker, or None if not found."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seg_len = struct.unpack(">H", data[i + 2:i + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h
        i += 2 + seg_len
    return None


class CaptureState:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.out_dir = Path(args.out) / args.session
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        existing = sorted(self.out_dir.glob(f"{args.session}_{args.route}_*.jpg"))
        self.counter = len(existing)

    def next_id(self) -> str:
        with self.lock:
            self.counter += 1
            return f"{self.args.session}_{self.args.route}_{self.counter:04d}"


def make_handler(state: CaptureState):
    args = state.args
    confirm_bytes = Path(args.confirm_mp3).read_bytes() if args.confirm_mp3 else None

    class Handler(BaseHTTPRequestHandler):
        server_version = "HNChestCamCapture/1.0"

        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/confirm.mp3" and confirm_bytes:
                self.send_response(200)
                self.send_header("Content-Type", "audio/mpeg")
                self.send_header("Content-Length", str(len(confirm_bytes)))
                self.end_headers()
                self.wfile.write(confirm_bytes)
                return
            self._json(200, {"status": "capture server running", "session": args.session,
                             "route": args.route, "saved": state.counter})

        def do_POST(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path not in CAPTURE_PATHS:
                self._json(404, {"success": False, "description": "unknown endpoint"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY:
                self._json(400, {"success": False, "description": "bad body size"})
                return
            data = self.rfile.read(length)
            size = jpeg_size(data)
            if size is None:
                self._json(400, {"success": False, "description": "not a JPEG"})
                return

            image_id = state.next_id()
            (state.out_dir / f"{image_id}.jpg").write_bytes(data)
            meta = {
                "image_id": image_id,
                "session_id": args.session,
                "route_id": args.route,
                "time_slot": args.time_slot,
                "timestamp_local": datetime.now().isoformat(timespec="seconds"),
                "operator_id": args.operator,
                "operator_height_cm": args.operator_height_cm,
                "mount_height_cm": args.mount_height_cm,
                "pitch_deg": args.pitch_deg,
                "gait": args.gait,
                "capture_mode": args.capture_mode,
                "weather": args.weather,
                "lighting": args.lighting,
                "device_config_id": args.device_config_id,
                "trigger": "short_press_detect" if path.endswith("detect") else "long_press_ocr",
                "width": size[0],
                "height": size[1],
                "bytes": len(data),
                "exclusion_reason": "svga_no_psram" if size[0] < 1600 else "",
            }
            (state.out_dir / f"{image_id}.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            flag = "  [WARN: not UXGA -> will be excluded]" if meta["exclusion_reason"] else ""
            print(f"[saved] {image_id}.jpg  {size[0]}x{size[1]}  {len(data)/1024:.1f} KB{flag}",
                  flush=True)

            if confirm_bytes:
                self._json(200, {"success": True, "description": f"Saved {image_id}",
                                 "audio_url": "/confirm.mp3"})
            else:
                self._json(200, {"success": False, "description": f"Saved {image_id}",
                                 "audio_url": ""})

        def log_message(self, fmt, *a):  # quieter default logging
            pass

    return Handler


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output root (on an encrypted drive)")
    p.add_argument("--session", required=True, help="session id, e.g. S01")
    p.add_argument("--route", required=True, help="route id, e.g. R03")
    p.add_argument("--operator", default="", help="wearer code A/B/C (no names)")
    p.add_argument("--operator-height-cm", type=float, default=None)
    p.add_argument("--mount-height-cm", type=float, default=None)
    p.add_argument("--pitch-deg", type=float, default=None)
    p.add_argument("--gait", choices=["normal", "slow_stop"], default="normal")
    p.add_argument("--capture-mode", choices=["interval", "targeted", "mixed"], default="mixed",
                   help="set per run; refine per image later in metadata.csv")
    p.add_argument("--time-slot", choices=["T1", "T2", "T3", "T4"], default=None)
    p.add_argument("--weather", default="")
    p.add_argument("--lighting", choices=["day", "backlit", "dusk", "night_streetlight", ""], default="")
    p.add_argument("--device-config-id", type=int, default=1)
    p.add_argument("--confirm-mp3", default=None, help="optional MP3 played after each capture")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    state = CaptureState(args)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Capture server on http://{args.host}:{args.port}  ->  {state.out_dir}  "
          f"(already {state.counter} images). Ctrl+C to stop.", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print(f"\nStopped. {state.counter} images in {state.out_dir}")


if __name__ == "__main__":
    main()
