import asyncio
import hashlib
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Optional, Tuple
import edge_tts
from fastapi import HTTPException, status

from app.core.config import settings
from app.core.logging import logger

# Regex to strictly validate hex UUID to prevent any path traversal attempt
UUID_REGEX = re.compile(r"^[a-fA-F0-9]{32}$")


def _prepend_silence_frames(file_path: Path, duration_seconds: float = 0.8) -> None:
    """
    Chèn trực tiếp các khung âm thanh im lặng (silent MP3 frames) vào đầu file MP3.
    Đảm bảo 100% phần cứng ESP32 / MAX98357A có thời gian bật bộ khuếch đại và đệm buffer,
    không phụ thuộc vào việc engine TTS có bỏ qua dấu câu hay không.
    """
    try:
        data = file_path.read_bytes()
        if len(data) < 4:
            return

        # Tìm sync word của MP3 (11 bit 1 liên tiếp)
        idx = 0
        while idx < len(data) - 4:
            if data[idx] == 0xFF and (data[idx + 1] & 0xE0) == 0xE0:
                break
            idx += 1

        if idx >= len(data) - 4:
            return

        b1, b2 = data[idx + 1], data[idx + 2]
        ver = (b1 >> 3) & 3
        layer = (b1 >> 1) & 3
        bitrate_idx = (b2 >> 4) & 15
        sr_idx = (b2 >> 2) & 3
        padding = (b2 >> 1) & 1

        # MPEG 1 Layer III
        if ver == 3 and layer == 1:
            sr_table = [44100, 48000, 32000]
            br_table = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
            if sr_idx < len(sr_table) and bitrate_idx < len(br_table):
                sr = sr_table[sr_idx]
                br = br_table[bitrate_idx] * 1000
                frame_len = int(144 * br / sr) + padding
                samples_per_frame = 1152
            else:
                return
        # MPEG 2 / 2.5 Layer III (gTTS phổ biến)
        elif ver in (0, 2) and layer == 1:
            sr_table = [22050, 24000, 16000] if ver == 2 else [11025, 12000, 8000]
            br_table = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]
            if sr_idx < len(sr_table) and bitrate_idx < len(br_table):
                sr = sr_table[sr_idx]
                br = br_table[bitrate_idx] * 1000
                frame_len = int(72 * br / sr) + padding
                samples_per_frame = 576
            else:
                return
        else:
            return

        frame_ms = samples_per_frame / sr
        num_frames = max(1, int(duration_seconds / frame_ms))

        # Tạo frame im lặng: giữ nguyên header 4 bytes hợp lệ, xoá sạch payload về 0
        silence_frame = bytearray(data[idx:idx + frame_len])
        for k in range(4, len(silence_frame)):
            silence_frame[k] = 0

        # Ghép các frame im lặng vào trước toàn bộ dữ liệu âm thanh
        new_data = bytes(silence_frame) * num_frames + data
        file_path.write_bytes(new_data)
        logger.info(f"Prepended {num_frames} silence MP3 frames (~{duration_seconds}s) for hardware anti-clip.")
    except Exception as e:
        logger.warning(f"Could not prepend silence frames to MP3: {e}")


# Edge voice mặc định khi engine khác cần dự phòng sang Edge-TTS
DEFAULT_EDGE_VOICE = "vi-VN-HoaiMyNeural"
# Khoảng lặng đầu file để MAX98357A / buffer I2S trên ESP32 kịp khởi động
LEAD_SILENCE_SECONDS = 0.8
_RATE_REGEX = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*%\s*$")


def _rate_to_length_scale(rate: Optional[str]) -> float:
    """Đổi tốc độ kiểu Edge-TTS ('+10%', '-20%') sang length_scale của Piper (nhỏ hơn = đọc nhanh hơn)."""
    m = _RATE_REGEX.match(rate or "")
    if not m:
        return 1.0
    speed = 1.0 + float(m.group(1)) / 100.0
    return 1.0 / max(speed, 0.25)


class PiperEngine:
    """
    TTS offline bằng Piper (VITS xuất ONNX, chạy onnxruntime trên CPU):
    - Nạp model một lần (lười hoặc lúc khởi động), dùng chung cho mọi request.
    - Tổng hợp PCM 16-bit, chèn sẵn khoảng lặng đầu câu ở miền PCM, rồi nén MP3 bằng lameenc
      (không cần ffmpeg) để firmware ESP32 vẫn nhận MP3 như với Edge-TTS/gTTS.
    """

    def __init__(self):
        self._voices: dict = {}
        self._lock = threading.Lock()

    def _resolve_model(self, voice: str) -> Path:
        p = Path(voice)
        if p.suffix == ".onnx" and p.is_file():
            return p
        candidate = settings.PIPER_MODEL_DIR / f"{voice}.onnx"
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(
            f"Không tìm thấy giọng Piper '{voice}' trong {settings.PIPER_MODEL_DIR}. "
            f"Tải bằng: python -m piper.download_voices {voice} --download-dir {settings.PIPER_MODEL_DIR}"
        )

    def load(self, voice: Optional[str] = None):
        voice = voice or settings.PIPER_VOICE
        with self._lock:
            if voice not in self._voices:
                from piper import PiperVoice  # import lười: server vẫn chạy khi chưa cài piper-tts
                model_path = self._resolve_model(voice)
                t0 = time.perf_counter()
                self._voices[voice] = PiperVoice.load(str(model_path))
                logger.info(f"Loaded Piper voice '{voice}' in {(time.perf_counter() - t0) * 1000:.0f}ms.")
            return self._voices[voice]

    def synthesize_mp3(self, text: str, voice: Optional[str] = None, rate: Optional[str] = None) -> bytes:
        """Chạy đồng bộ (gọi qua asyncio.to_thread). Trả về bytes MP3 đã có khoảng lặng đầu câu."""
        import lameenc
        from piper import SynthesisConfig

        pv = self.load(voice)
        cfg = SynthesisConfig(length_scale=_rate_to_length_scale(rate))
        pcm = bytearray()
        sample_rate = pv.config.sample_rate
        for chunk in pv.synthesize(text, syn_config=cfg):
            sample_rate = chunk.sample_rate
            pcm += chunk.audio_int16_bytes
        if not pcm:
            raise RuntimeError("Piper không sinh ra âm thanh.")

        silence = bytes(int(sample_rate * LEAD_SILENCE_SECONDS) * 2)
        enc = lameenc.Encoder()
        enc.set_bit_rate(settings.PIPER_MP3_BITRATE)
        enc.set_in_sample_rate(sample_rate)
        enc.set_channels(1)
        enc.set_quality(5)
        mp3 = enc.encode(silence + bytes(pcm)) + enc.flush()
        return bytes(mp3)


class TTSService:
    """
    Text-to-Speech service:
    - Engine chọn theo tham số `engine` (lấy từ TTS_ENGINE / OCR_TTS_ENGINE):
        "piper": Piper offline (CPU) -> dự phòng Edge-TTS -> gTTS
        "edge" : Edge-TTS            -> dự phòng gTTS -> Edge-TTS NamMinh
        khác   : gTTS                -> dự phòng Edge-TTS NamMinh
    - Cache theo (engine, giọng, tốc độ, văn bản): câu lặp lại (câu báo lỗi, câu template) trả ngay.
    - Manages concurrency using asyncio.Semaphore to prevent network/CPU spikes.
    - Generates atomic temporary files and cleans up partial files on failure.
    - Implements TTL-based automatic garbage collection of expired audio.
    """

    def __init__(self):
        self._semaphore: Optional[asyncio.Semaphore] = None
        self.output_dir: Path = settings.AUDIO_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Cache nằm trong thư mục con nên không bị cleanup_expired_files (chỉ quét cấp 1) xoá theo TTL
        self.cache_dir: Path = self.output_dir / "cache"
        self.piper = PiperEngine()

    def _get_semaphore(self) -> asyncio.Semaphore:
        """Lazily initialize semaphore inside the active event loop."""
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_TTS)
        return self._semaphore

    # ------------------------------------------------------------------ cache
    @staticmethod
    def _normalize_engine(engine: Optional[str]) -> str:
        eng = (engine or "").strip().lower()
        return eng if eng in ("piper", "edge") else "gtts"

    @staticmethod
    def _voice_for(engine: str, voice: Optional[str]) -> str:
        if engine == "piper":
            # TTS_VOICE mặc định là tên giọng Edge -> bỏ qua, dùng PIPER_VOICE
            if voice and (voice.endswith(".onnx") or voice.startswith("vi_VN-")):
                return voice
            return settings.PIPER_VOICE
        if engine == "edge":
            return voice or DEFAULT_EDGE_VOICE
        return "gtts-vi"

    def _cache_path(self, engine: str, voice: str, rate: str, text: str) -> Path:
        key = hashlib.sha256(f"{engine}|{voice}|{rate}|{text}".encode("utf-8")).hexdigest()[:32]
        return self.cache_dir / f"{key}.mp3"

    def _cache_store(self, cache_file: Path, src: Path) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_suffix(".part")
            shutil.copyfile(src, tmp)
            tmp.replace(cache_file)
            files = sorted(self.cache_dir.glob("*.mp3"), key=lambda p: p.stat().st_mtime)
            for old in files[: max(0, len(files) - settings.TTS_CACHE_MAX_ITEMS)]:
                old.unlink(missing_ok=True)
        except OSError as e:
            logger.warning(f"Could not store TTS cache entry: {e}")

    # ------------------------------------------------------------- engines
    async def _synth_piper(self, text: str, voice: str, rate: str, temp_file: Path) -> None:
        mp3 = await asyncio.wait_for(
            asyncio.to_thread(self.piper.synthesize_mp3, text, voice, rate),
            timeout=settings.TTS_TIMEOUT_SECONDS,
        )
        temp_file.write_bytes(mp3)

    async def _synth_edge(self, text: str, voice: str, rate: str, temp_file: Path, attempts: int) -> None:
        # Dịch vụ Edge-TTS đôi khi trả "No audio was received" ngẫu nhiên -> thử lại vài lần
        last_err: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
                await asyncio.wait_for(communicate.save(str(temp_file)), timeout=settings.TTS_TIMEOUT_SECONDS)
                if not temp_file.exists() or temp_file.stat().st_size == 0:
                    raise RuntimeError("Tệp âm thanh Edge-TTS sinh ra bị rỗng.")
                _prepend_silence_frames(temp_file, duration_seconds=LEAD_SILENCE_SECONDS)
                return
            except Exception as e:
                last_err = e
                temp_file.unlink(missing_ok=True)
                if attempt < attempts - 1:
                    await asyncio.sleep(0.3 * (attempt + 1))
        raise RuntimeError(f"Edge-TTS ({voice}) thất bại sau {attempts} lần: {last_err}")

    async def _synth_gtts(self, text: str, temp_file: Path, attempts: int = 3) -> None:
        from gtts import gTTS
        last_err: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                temp_file.unlink(missing_ok=True)
                tts = gTTS(text=text, lang="vi", slow=False)
                await asyncio.wait_for(
                    asyncio.to_thread(tts.save, str(temp_file)), timeout=settings.TTS_TIMEOUT_SECONDS
                )
                if not temp_file.exists() or temp_file.stat().st_size == 0:
                    raise RuntimeError("Tệp âm thanh sinh ra bị rỗng.")
                _prepend_silence_frames(temp_file, duration_seconds=LEAD_SILENCE_SECONDS)
                return
            except Exception as e:
                last_err = e
                temp_file.unlink(missing_ok=True)
                if attempt < attempts - 1:
                    await asyncio.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"gTTS thất bại sau {attempts} lần: {last_err}")

    def _build_chain(self, engine: str, voice: str, rate: str, text: str):
        """Danh sách (tên, coroutine factory) theo thứ tự ưu tiên của engine."""
        # gTTS: thêm '... ,' để có khoảng lặng nhẹ đầu câu (ngoài khung MP3 im lặng chèn sau).
        # KHÔNG dùng tiền tố này cho Edge-TTS: giọng vi-VN của Edge trả "No audio was received" mỗi khi
        # câu bắt đầu bằng '... ,' -> mất 3 lần thử (~10 s) rồi rơi xuống gTTS. Edge đã có 0.8 s khung im lặng.
        # Piper chèn khoảng lặng ở miền PCM.
        spoken = f"... , {text}"
        edge_voice = voice if engine == "edge" else DEFAULT_EDGE_VOICE
        if engine == "piper":
            return [
                ("piper", lambda f: self._synth_piper(text, voice, rate, f)),
                ("edge", lambda f: self._synth_edge(text, edge_voice, rate, f, attempts=2)),
                ("gtts", lambda f: self._synth_gtts(spoken, f)),
            ]
        if engine == "edge":
            return [
                ("edge", lambda f: self._synth_edge(text, edge_voice, rate, f, attempts=3)),
                ("gtts", lambda f: self._synth_gtts(spoken, f)),
                ("edge-namminh", lambda f: self._synth_edge(text, "vi-VN-NamMinhNeural", "+0%", f, attempts=1)),
            ]
        return [
            ("gtts", lambda f: self._synth_gtts(spoken, f)),
            ("edge-namminh", lambda f: self._synth_edge(text, "vi-VN-NamMinhNeural", "+0%", f, attempts=1)),
        ]

    # ------------------------------------------------------------ public API
    def warmup(self) -> None:
        """Nạp sẵn model Piper (đồng bộ, gọi qua asyncio.to_thread lúc khởi động)."""
        self.piper.synthesize_mp3("Xin chào.")

    async def prewarm_cache(self, phrases, engine: Optional[str] = None, voice: Optional[str] = None) -> int:
        """Tạo sẵn cache cho các câu cố định; trả về số câu đã có trong cache."""
        ok = 0
        for phrase in phrases:
            try:
                audio_id, path, _, _ = await self.generate_speech(phrase, voice=voice, engine=engine)
                path.unlink(missing_ok=True)  # chỉ cần bản trong cache
                ok += 1
            except Exception as e:
                logger.warning(f"TTS cache prewarm failed for '{phrase}': {e}")
        return ok

    async def generate_speech(
        self,
        text: str,
        voice: Optional[str] = None,
        rate: Optional[str] = None,
        engine: Optional[str] = None,
        use_cache: Optional[bool] = None,
        return_engine: bool = False,
    ):
        """
        Chuyển văn bản tiếng Việt thành file MP3.

        Args:
            text: Nội dung văn bản tiếng Việt cần đọc (tối đa 500 ký tự).
            voice: Giọng Edge-TTS (engine="edge") hoặc tên giọng Piper (vi_VN-...); giọng không hợp lệ
                   với engine đã chọn sẽ bị bỏ qua và dùng mặc định của engine đó.
            rate: Tốc độ đọc kiểu Edge-TTS (ví dụ "+0%"), mặc định settings.TTS_RATE; Piper đổi sang length_scale.
            engine: "piper" (offline), "edge", hoặc None/"gtts".
            use_cache: Bỏ qua/ghi cache hay không (mặc định settings.TTS_CACHE_ENABLED).
            return_engine: True thì trả thêm phần tử thứ 5: engine thực sự đã dùng ("cache:<engine>" nếu trúng cache).

        Returns:
            Tuple: (audio_id, file_path, file_size_bytes, duration_ms[, engine_used])
        """
        import unicodedata
        cleaned_text = unicodedata.normalize("NFC", text.strip())
        if not cleaned_text:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Nội dung văn bản không được để trống."
            )

        if len(cleaned_text) > 500:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Độ dài văn bản ({len(cleaned_text)} ký tự) vượt quá giới hạn cho phép (500 ký tự)."
            )

        eng = self._normalize_engine(engine)
        voice_id = self._voice_for(eng, voice)
        rate = rate or settings.TTS_RATE
        cache_on = settings.TTS_CACHE_ENABLED if use_cache is None else use_cache

        audio_id = uuid.uuid4().hex
        final_file = self.output_dir / f"{audio_id}.mp3"
        temp_file = self.output_dir / f"{audio_id}.tmp.mp3"
        start_time = time.perf_counter()

        def _result(used: str):
            duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            size = final_file.stat().st_size
            base = (audio_id, final_file, size, duration_ms)
            return base + (used,) if return_engine else base

        cache_file = self._cache_path(eng, voice_id, rate, cleaned_text)
        if cache_on and cache_file.is_file():
            try:
                shutil.copyfile(cache_file, final_file)
                os.utime(cache_file)  # LRU: làm mới thời điểm dùng
                logger.info(f"TTS cache hit ({eng}) for audio_id={audio_id}.")
                return _result(f"cache:{eng}")
            except OSError as e:
                logger.warning(f"TTS cache read failed, synthesizing instead: {e}")

        errors = []
        async with self._get_semaphore():
            for name, synth in self._build_chain(eng, voice_id, rate, cleaned_text):
                try:
                    logger.info(f"Synthesizing with {name} for audio_id={audio_id} ({len(cleaned_text)} chars)...")
                    await synth(temp_file)
                    temp_file.replace(final_file)
                    # Chỉ cache khi engine chính thành công, tránh "dính" giọng dự phòng vào cache
                    if cache_on and name == eng:
                        self._cache_store(cache_file, final_file)
                    result = _result(name)
                    logger.info(f"Speech created by {name}: audio_id={audio_id}, size={result[2]} bytes in {result[3]:.1f}ms.")
                    return result
                except Exception as e:
                    errors.append(f"{name}: {e}")
                    temp_file.unlink(missing_ok=True)
                    logger.warning(f"TTS engine {name} failed ({e}); trying next fallback...")

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Không thể tạo giọng nói: {'; '.join(errors)}"
        )

    def get_audio_file(self, audio_id: str) -> Optional[Path]:
        """
        Retrieve audio file Path for a given audio_id.
        Enforces strict alphanumeric validation to prevent directory traversal attacks.
        """
        # Strict validation: audio_id must be exactly 32-character hex
        if not UUID_REGEX.match(audio_id):
            return None

        target_file = self.output_dir / f"{audio_id}.mp3"
        try:
            # Ensure path is strictly inside output_dir
            resolved = target_file.resolve()
            if resolved.parent != self.output_dir.resolve():
                return None
            if resolved.is_file() and resolved.exists():
                return resolved
        except (ValueError, OSError):
            return None

        return None

    def cleanup_expired_files(self, ttl_minutes: Optional[int] = None) -> int:
        """
        Automatically remove audio files that have exceeded the TTL limit.
        Does not delete active temporary files (.tmp.mp3) or files modified within TTL.

        Returns:
            Number of removed files.
        """
        ttl = ttl_minutes if ttl_minutes is not None else settings.AUDIO_TTL_MINUTES
        cutoff_time = time.time() - (ttl * 60)
        deleted_count = 0

        try:
            for item in self.output_dir.iterdir():
                if item.is_file() and item.suffix.lower() == ".mp3":
                    # Skip temporary writing files
                    if item.name.endswith(".tmp.mp3"):
                        # If a .tmp.mp3 is older than 5 minutes, it's an abandoned artifact from a crash
                        if item.stat().st_mtime < (time.time() - 300):
                            try:
                                item.unlink()
                                deleted_count += 1
                            except OSError:
                                pass
                        continue

                    # Normal mp3 check
                    if item.stat().st_mtime < cutoff_time:
                        try:
                            item.unlink()
                            deleted_count += 1
                            logger.info(f"Cleaned up expired audio file: {item.name}")
                        except OSError as e:
                            logger.warning(f"Could not delete expired file {item.name}: {e}")
        except Exception as e:
            logger.error(f"Error during audio cleanup routine: {e}")

        return deleted_count


# Global singleton instance
tts_service = TTSService()
