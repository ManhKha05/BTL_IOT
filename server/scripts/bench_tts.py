"""
Benchmark độ trễ TTS: Edge-TTS / gTTS (online) so với Piper (offline, CPU) và cache cụm từ.

Đo đúng đường đi của server: gọi tts_service.generate_speech() (gồm cả retry/fallback như khi chạy thật),
tắt cache để đo tổng hợp thực; thêm pha "cache" đo thời gian trả câu lặp lại.

Chạy từ thư mục server/:
    python scripts/bench_tts.py                          # edge, gtts, piper; 60 câu x 1 lần
    python scripts/bench_tts.py --engines piper edge --repeats 2 --out results/tts
    python scripts/bench_tts.py --engines piper --no-cache-pass

Xuất 2 file CSV trong --out:
    tts_bench_runs_<timestamp>.csv     mỗi dòng một lần tổng hợp
    tts_bench_summary_<timestamp>.csv  median / p95 / mean / max / số lỗi theo engine x chức năng
"""
import argparse
import asyncio
import csv
import os
import platform
import statistics
import sys
import time
import types
from datetime import datetime
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))
os.chdir(SERVER_DIR)

# app/services/__init__.py nạp YOLO/torch; benchmark TTS không cần, nên nạp thẳng module tts_service
import app  # noqa: E402

_pkg = types.ModuleType("app.services")
_pkg.__path__ = [str(SERVER_DIR / "app" / "services")]
sys.modules.setdefault("app.services", _pkg)

from app.core.config import settings  # noqa: E402
from app.services.tts_service import tts_service  # noqa: E402


# ---------------------------------------------------------------- MP3 duration
def mp3_duration_seconds(path: Path) -> float:
    """Đếm khung MPEG Layer III để tính thời lượng âm thanh (không cần thư viện ngoài)."""
    data = path.read_bytes()
    i, n, total = 0, len(data), 0.0
    if data[:3] == b"ID3" and n > 10:
        size = (data[6] << 21) | (data[7] << 14) | (data[8] << 7) | data[9]
        i = 10 + size
    br1 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
    br2 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]
    sr_tab = {3: [44100, 48000, 32000], 2: [22050, 24000, 16000], 0: [11025, 12000, 8000]}
    while i + 4 <= n:
        if data[i] != 0xFF or (data[i + 1] & 0xE0) != 0xE0:
            i += 1
            continue
        ver, layer = (data[i + 1] >> 3) & 3, (data[i + 1] >> 1) & 3
        bri, sri, pad = data[i + 2] >> 4, (data[i + 2] >> 2) & 3, (data[i + 2] >> 1) & 1
        if layer != 1 or ver not in sr_tab or sri > 2 or bri in (0, 15):
            i += 1
            continue
        sr = sr_tab[ver][sri]
        if ver == 3:
            flen, spf = 144 * br1[bri] * 1000 // sr + pad, 1152
        else:
            flen, spf = 72 * br2[bri] * 1000 // sr + pad, 576
        total += spf / sr
        i += max(flen, 1)
    return total


def percentile(values, q):
    """Percentile nội suy tuyến tính (giống numpy mặc định)."""
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def load_sentences(path: Path):
    with open(path, encoding="utf-8") as f:
        return [(row["function"], row["text"]) for row in csv.DictReader(f) if row["text"].strip()]


VOICE_FOR_ENGINE = {
    "edge": "vi-VN-HoaiMyNeural",
    "gtts": None,
    "piper": None,  # dùng settings.PIPER_VOICE
}


async def run(args):
    sentences = load_sentences(Path(args.sentences))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{args.label}_" if args.label else ""
    runs_csv = out_dir / f"tts_bench_runs_{tag}{stamp}.csv"
    summary_csv = out_dir / f"tts_bench_summary_{tag}{stamp}.csv"

    # Thư mục âm thanh riêng cho benchmark, không lẫn với data/audio của server
    bench_audio = out_dir / "audio_tmp"
    bench_audio.mkdir(parents=True, exist_ok=True)
    tts_service.output_dir = bench_audio
    tts_service.cache_dir = bench_audio / "cache"

    if "piper" in args.engines:
        t0 = time.perf_counter()
        await asyncio.to_thread(tts_service.warmup)
        print(f"Piper warm-up (load model + first synthesis): {(time.perf_counter() - t0):.2f}s")

    host = f"{platform.processor() or platform.machine()} | {os.cpu_count()} logical CPUs | {platform.platform()}"
    print(f"Host: {host}")
    print(f"{len(sentences)} câu x {args.repeats} lần x engines {args.engines}")

    rows = []

    async def one(engine, func, idx, text, rep, mode):
        use_cache = mode == "cache"
        t0 = time.perf_counter()
        try:
            audio_id, path, size, _, used = await tts_service.generate_speech(
                text, engine=engine, voice=VOICE_FOR_ENGINE.get(engine), use_cache=use_cache, return_engine=True
            )
            latency = (time.perf_counter() - t0) * 1000.0
            audio_s = mp3_duration_seconds(path)
            path.unlink(missing_ok=True)
            ok, err = True, ""
        except Exception as e:  # noqa: BLE001
            latency = (time.perf_counter() - t0) * 1000.0
            used, size, audio_s, ok, err = "", 0, 0.0, False, str(getattr(e, "detail", e))[:200]
        speech_s = max(audio_s - 0.8, 0.0)  # bỏ 0.8 s khoảng lặng chèn đầu file
        row = {
            "label": args.label,
            "engine": engine if mode == "synth" else f"{engine}+cache",
            "engine_used": used,
            "function": func,
            "sentence_idx": idx,
            "repeat": rep,
            "n_words": len(text.split()),
            "n_chars": len(text),
            "latency_ms": round(latency, 2),
            "audio_s": round(audio_s, 3),
            "rtf": round((latency / 1000.0) / speech_s, 4) if ok and speech_s > 0 else "",
            "bytes": size,
            "ok": ok,
            "error": err,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        rows.append(row)
        flag = "" if ok and used == engine else f"  [{used or 'FAIL'}]"
        print(f"{row['engine']:<12} {func:<12} #{idx:02d} r{rep} {latency:8.1f} ms  {audio_s:5.2f}s audio{flag}")

    # Xen kẽ engine theo từng câu để biến động mạng ảnh hưởng đều các engine online
    for rep in range(args.repeats):
        for idx, (func, text) in enumerate(sentences):
            for engine in args.engines:
                await one(engine, func, idx, text, rep, "synth")
                if args.pause > 0:
                    await asyncio.sleep(args.pause)

    # Pha cache: lần 1 ghi cache (không tính), lần 2 đo thời gian trả câu lặp lại
    if not args.no_cache_pass:
        for engine in args.engines:
            if engine != "piper" and not args.cache_all:
                continue
            for idx, (func, text) in enumerate(sentences):
                await tts_service.generate_speech(text, engine=engine, voice=VOICE_FOR_ENGINE.get(engine), use_cache=True)
                await one(engine, func, idx, text, 0, "cache")

    import shutil
    shutil.rmtree(bench_audio, ignore_errors=True)

    fields = list(rows[0].keys())
    with open(runs_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    summary = []
    groups = {}
    for r in rows:
        for func in (r["function"], "all"):
            groups.setdefault((r["engine"], func), []).append(r)
    for (engine, func), rs in sorted(groups.items()):
        lat = [r["latency_ms"] / 1000.0 for r in rs if r["ok"]]
        rtf = [r["rtf"] for r in rs if r["ok"] and r["rtf"] != ""]
        summary.append({
            "label": args.label,
            "engine": engine,
            "function": func,
            "n": len(rs),
            "n_fail": sum(1 for r in rs if not r["ok"]),
            "n_fallback": sum(1 for r in rs if r["ok"] and not r["engine_used"].endswith(engine.split("+")[0])),
            "median_s": round(statistics.median(lat), 3) if lat else "",
            "p95_s": round(percentile(lat, 0.95), 3) if lat else "",
            "mean_s": round(statistics.fmean(lat), 3) if lat else "",
            "max_s": round(max(lat), 3) if lat else "",
            "n_over_2s": sum(1 for x in lat if x > 2.0),
            "median_rtf": round(statistics.median(rtf), 4) if rtf else "",
            "host": host,
        })
    with open(summary_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print("\nengine        function      n  fail  median_s   p95_s   max_s  RTF")
    for s in summary:
        print(f"{s['engine']:<13} {s['function']:<12} {s['n']:>3} {s['n_fail']:>5} {s['median_s']!s:>8} "
              f"{s['p95_s']!s:>7} {s['max_s']!s:>7}  {s['median_rtf']}")
    print(f"\nĐã ghi: {runs_csv}\n        {summary_csv}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engines", nargs="+", default=["edge", "gtts", "piper"], choices=["edge", "gtts", "piper"])
    p.add_argument("--sentences", default=str(SERVER_DIR / "scripts" / "tts_bench_sentences.csv"))
    p.add_argument("--repeats", type=int, default=1, help="Số lần lặp toàn bộ bộ câu")
    p.add_argument("--pause", type=float, default=0.0, help="Nghỉ giữa các request (giây)")
    p.add_argument("--out", default=str(SERVER_DIR / "results" / "tts_bench"))
    p.add_argument("--no-cache-pass", action="store_true", help="Bỏ pha đo cache")
    p.add_argument("--label", default="", help="Nhãn lượt đo (ghi vào CSV và tên file), ví dụ edge-fixed")
    p.add_argument("--cache-all", action="store_true", help="Đo pha cache cho cả engine online")
    args = p.parse_args()
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
