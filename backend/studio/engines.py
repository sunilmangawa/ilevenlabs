import asyncio
import base64
import hashlib
import io
import json
import math
import os
import random
import re
import struct
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterator, List, Optional, Tuple

import edge_tts

SAMPLE_RATE = 24_000
NEUTTS_DEFAULT_SPACE = "https://neuphonic-neutts-mini-1.hf.space"

NEUTTS_LANG_MAP = {
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "it": "Italian",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
}

NEUTTS_STOCK_VOICES = {
    "Amelia", "Oscar", "Jonas", "Lucia", "Camille", "Wei", "Lena", "Felix",
    "Carmen", "Diego", "Chloe", "Louis", "Giulia", "Marco", "Haruka", "Kenji",
    "Minji", "Junho", "Rafael", "Beatriz", "Mei", "Hao",
}

# Bounded thread pool for scalable non-blocking background TTS / long-form jobs
JOB_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ileven-tts")


@dataclass
class SynthesisResult:
    audio_bytes: bytes
    ext: str
    content_type: str
    duration_ms: int
    rms_dbfs: float
    waveform_peaks: List[float]
    engine_used: str
    latency_ms: int
    word_timings: List[Dict[str, object]] = field(default_factory=list)
    cache_hit: bool = False


class _BoundedAudioCache:
    """Thread-safe LRU cache for synthesized speech clips (reduces latency & load)."""

    def __init__(self, max_items: int = 128, max_bytes: int = 32 * 1024 * 1024):
        self._lock = threading.Lock()
        self._items: "OrderedDict[str, SynthesisResult]" = OrderedDict()
        self._max_items = max_items
        self._max_bytes = max_bytes
        self._total_bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[SynthesisResult]:
        with self._lock:
            item = self._items.get(key)
            if not item:
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return SynthesisResult(
                audio_bytes=item.audio_bytes,
                ext=item.ext,
                content_type=item.content_type,
                duration_ms=item.duration_ms,
                rms_dbfs=item.rms_dbfs,
                waveform_peaks=list(item.waveform_peaks),
                engine_used=item.engine_used,
                latency_ms=1,
                word_timings=list(item.word_timings),
                cache_hit=True,
            )

    def put(self, key: str, result: SynthesisResult) -> None:
        size = len(result.audio_bytes)
        if size == 0 or size > 4 * 1024 * 1024:
            return
        with self._lock:
            if key in self._items:
                old = self._items.pop(key)
                self._total_bytes -= len(old.audio_bytes)
            while (len(self._items) >= self._max_items or self._total_bytes + size > self._max_bytes) and self._items:
                _, evicted = self._items.popitem(last=False)
                self._total_bytes -= len(evicted.audio_bytes)
            self._items[key] = result
            self._total_bytes += size

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._items),
                "bytes": self._total_bytes,
                "hits": self.hits,
                "misses": self.misses,
            }


SYNTHESIS_CACHE = _BoundedAudioCache()
_UPLOAD_REF_CACHE: Dict[str, str] = {}
_UPLOAD_LOCK = threading.Lock()


def cache_key(*parts: object) -> str:
    raw = "|".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def split_sentences(text: str, max_chunk_chars: int = 320) -> List[str]:
    """Split long-form text cleanly along sentence boundaries for scalable chunking."""
    clean = " ".join(text.strip().split())
    if len(clean) <= max_chunk_chars:
        return [clean] if clean else []
    raw_sents = re.split(r"(?<=[.!?।。！？])\s+", clean)
    chunks: List[str] = []
    cur = ""
    for sent in raw_sents:
        if not sent:
            continue
        if len(cur) + len(sent) + 1 <= max_chunk_chars:
            cur = f"{cur} {sent}".strip()
        else:
            if cur:
                chunks.append(cur)
            while len(sent) > max_chunk_chars:
                cut = sent.rfind(" ", 0, max_chunk_chars)
                if cut <= 40:
                    cut = max_chunk_chars
                chunks.append(sent[:cut].strip())
                sent = sent[cut:].strip()
            cur = sent
    if cur:
        chunks.append(cur)
    return chunks


def _soft_limit(x: float) -> float:
    x = max(-3.0, min(3.0, x))
    x2 = x * x
    return x * (27.0 + x2) / (27.0 + 9.0 * x2)


def _encode_wav_pcm16(samples: List[float], sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        pcm = struct.pack(
            f"<{len(samples)}h",
            *[max(-32767, min(32767, int(s * 32767.0))) for s in samples],
        )
        wf.writeframes(pcm)
    return buf.getvalue()


def _extract_peaks(samples: List[float], bar_count: int = 64) -> List[float]:
    n = len(samples)
    if n == 0:
        return [0.1] * bar_count
    step = n / float(bar_count)
    raw: List[float] = []
    max_v = 1e-4
    for i in range(bar_count):
        s = int(i * step)
        e = min(n, max(s + 1, int((i + 1) * step)))
        peak = 0.0
        sq = 0.0
        cnt = e - s
        for v in samples[s:e]:
            av = abs(v)
            if av > peak:
                peak = av
            sq += v * v
        rms = math.sqrt(sq / cnt)
        val = peak * 0.55 + rms * 0.45
        raw.append(val)
        if val > max_v:
            max_v = val
    return [round(max(0.06, min(1.0, v / max_v)), 3) for v in raw]


def _rms_dbfs(samples: List[float]) -> float:
    if not samples:
        return -96.0
    sq = sum(s * s for s in samples)
    rms = max(1e-5, math.sqrt(sq / len(samples)))
    return round(max(-96.0, min(0.0, 20.0 * math.log10(rms))), 2)


def _analyze_wav_bytes(wav_bytes: bytes, bar_count: int = 64) -> Tuple[int, float, List[float]]:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.getnframes()
            sr = wf.getframerate() or SAMPLE_RATE
            ch = wf.getnchannels() or 1
            raw = wf.readframes(frames)
            total_i16 = len(raw) // 2
            vals = struct.unpack(f"<{total_i16}h", raw[: total_i16 * 2])
            if ch > 1:
                vals = vals[::ch]
            samples = [v / 32768.0 for v in vals]
            dur_ms = max(200, int((frames / float(sr)) * 1000))
            return dur_ms, _rms_dbfs(samples), _extract_peaks(samples, bar_count)
    except Exception:
        return 2000, -14.5, [0.35] * bar_count


def _concat_wav_bytes(wav_list: List[bytes]) -> bytes:
    if len(wav_list) == 1:
        return wav_list[0]
    out_frames = bytearray()
    params = None
    for wb in wav_list:
        with wave.open(io.BytesIO(wb), "rb") as wf:
            if params is None:
                params = wf.getparams()
            out_frames.extend(wf.readframes(wf.getnframes()))
    if params is None:
        return b""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(params.nchannels)
        out.setsampwidth(params.sampwidth)
        out.setframerate(params.framerate)
        out.writeframes(bytes(out_frames))
    return buf.getvalue()


def _mp3_speech_peaks(mp3_bytes: bytes, bar_count: int = 64) -> List[float]:
    n = len(mp3_bytes)
    if n < bar_count:
        return [0.35] * bar_count
    step = n // bar_count
    peaks: List[float] = []
    for i in range(bar_count):
        chunk = mp3_bytes[i * step : (i + 1) * step]
        mean = sum(chunk) / len(chunk)
        dev = sum(abs(b - mean) for b in chunk) / len(chunk)
        peaks.append(dev)
    mx = max(peaks) or 1.0
    return [round(max(0.08, min(1.0, p / mx)), 3) for p in peaks]


def _estimate_mp3_duration_ms(mp3_bytes: bytes) -> int:
    if not mp3_bytes:
        return 0
    return max(350, int((len(mp3_bytes) / 6000.0) * 1000))


def _proportional_word_timings(text: str, duration_ms: int) -> List[Dict[str, object]]:
    words = text.strip().split()
    if not words or duration_ms <= 0:
        return []
    total_chars = sum(max(1, len(w)) for w in words)
    total_s = duration_ms / 1000.0
    cursor = 0.0
    out: List[Dict[str, object]] = []
    for w in words:
        span = (max(1, len(w)) / total_chars) * total_s
        out.append({"text": w, "start": round(cursor, 3), "end": round(cursor + span, 3)})
        cursor += span
    return out


# =========================================================================
# 1. NeuTTS Mini 1 On-Device Python Runtime (when `neutts` package installed)
# =========================================================================
@lru_cache(maxsize=1)
def _get_neutts_mini_instance():
    """Lazily loads a single shared NeuTTSMini instance across requests."""
    from neutts import NeuTTSMini  # type: ignore

    model_dir = os.environ.get("NEUTTS_MODEL_DIR", "").strip()
    n_threads = int(os.environ.get("NEUTTS_THREADS", "4"))
    return NeuTTSMini(model_dir, n_threads=n_threads) if model_dir else NeuTTSMini(n_threads=n_threads)


def neutts_local_available() -> bool:
    try:
        import neutts  # type: ignore  # noqa: F401
        return True
    except Exception:
        return False


def synthesize_neutts_local(
    text: str,
    *,
    speaker: str = "amelia",
    language_code: str = "en",
    ref_audio_path: Optional[str] = None,
    ref_text: str = "",
) -> Optional[SynthesisResult]:
    """Run local NeuTTSMini inference (CPU / Apple Neural Engine) if installed."""
    if not neutts_local_available():
        return None
    t0 = time.monotonic()
    try:
        tts = _get_neutts_mini_instance()
        chunks = split_sentences(text, 300)
        all_samples: List[float] = []
        timings: List[Dict[str, object]] = []
        offset_s = 0.0

        speaker_arg = (speaker or "amelia").lower()
        if speaker_arg.capitalize() not in NEUTTS_STOCK_VOICES:
            speaker_arg = "amelia"

        for chunk in chunks:
            if ref_audio_path and ref_text:
                wav_arr, words = tts.infer_with_words(
                    chunk, ref_audio=ref_audio_path, ref_text=ref_text, language=language_code
                )
            else:
                wav_arr, words = tts.infer_with_words(
                    chunk, speaker=speaker_arg, language=language_code
                )
            chunk_list = wav_arr.tolist()
            all_samples.extend(chunk_list)
            for w in words or []:
                timings.append(
                    {
                        "text": str(getattr(w, "text", "")),
                        "start": round(offset_s + float(getattr(w, "start", 0.0)), 3),
                        "end": round(offset_s + float(getattr(w, "end", 0.0)), 3),
                    }
                )
            offset_s += len(chunk_list) / float(getattr(tts, "sample_rate", SAMPLE_RATE))

        wav_bytes = _encode_wav_pcm16(all_samples, int(getattr(tts, "sample_rate", SAMPLE_RATE)))
        dur_ms, rms, peaks = _analyze_wav_bytes(wav_bytes, 64)
        return SynthesisResult(
            audio_bytes=wav_bytes,
            ext="wav",
            content_type="audio/wav",
            duration_ms=dur_ms,
            rms_dbfs=rms,
            waveform_peaks=peaks,
            engine_used="neutts_local",
            latency_ms=max(1, int((time.monotonic() - t0) * 1000)),
            word_timings=timings or _proportional_word_timings(text, dur_ms),
        )
    except Exception:
        return None


# =========================================================================
# 2. NeuTTS Mini 1 Space / Remote Gradio Adapter (Zero-dep HTTP + SSE)
# =========================================================================
def _upload_ref_to_space(space_url: str, sample_path: str) -> Optional[str]:
    if not sample_path or not os.path.isfile(sample_path):
        return None
    stat = os.stat(sample_path)
    ck = f"{space_url}|{sample_path}|{stat.st_mtime_ns}|{stat.st_size}"
    with _UPLOAD_LOCK:
        if ck in _UPLOAD_REF_CACHE:
            return _UPLOAD_REF_CACHE[ck]

    boundary = f"----ilevenlabs{uuid.uuid4().hex}"
    filename = os.path.basename(sample_path)
    with open(sample_path, "rb") as f:
        file_bytes = f.read(20 * 1024 * 1024)

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="files"; filename="{filename}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        f"{space_url}/gradio_api/upload",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            uploaded = json.loads(resp.read().decode("utf-8"))
            if isinstance(uploaded, list) and uploaded:
                remote_path = uploaded[0]
                with _UPLOAD_LOCK:
                    _UPLOAD_REF_CACHE[ck] = remote_path
                return remote_path
    except Exception:
        return None
    return None


def _call_neutts_space_chunk(
    space_url: str,
    text: str,
    lang_name: str,
    voice_name: str,
    remote_ref_path: Optional[str] = None,
    ref_text: str = "",
) -> Tuple[Optional[bytes], List[Dict[str, object]]]:
    use_clone = bool(remote_ref_path and ref_text.strip())
    source = "Clone from a recording" if use_clone else "Built-in voice"
    ref_payload = (
        {"path": remote_ref_path, "meta": {"_type": "gradio.FileData"}} if use_clone else None
    )
    payload = json.dumps(
        {
            "data": [
                text,
                lang_name,
                source,
                voice_name if voice_name in NEUTTS_STOCK_VOICES else "Amelia",
                ref_payload,
                ref_text if use_clone else "",
                "",
            ]
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{space_url}/gradio_api/call/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        event_id = json.loads(resp.read().decode("utf-8"))["event_id"]

    wav_url = None
    pcm_fallback = bytearray()
    word_timings: List[Dict[str, object]] = []
    seen_k = set()

    with urllib.request.urlopen(f"{space_url}/gradio_api/call/generate/{event_id}", timeout=45) as sse:
        for raw_line in sse:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            try:
                parsed = json.loads(line[6:])
            except Exception:
                continue
            if not isinstance(parsed, list):
                continue
            # Extract streaming PCM chunks & word timings deduplicated by cumulative Gradio frame key `k`
            if len(parsed) >= 1 and isinstance(parsed[0], list):
                for item in parsed[0]:
                    if isinstance(item, dict) and "k" in item:
                        k_id = item["k"]
                        if k_id in seen_k:
                            continue
                        seen_k.add(k_id)
                        if item.get("a"):
                            try:
                                pcm_fallback.extend(base64.b64decode(item["a"]))
                            except Exception:
                                pass
                        for w in item.get("w") or []:
                            if isinstance(w, dict) and "text" in w:
                                word_timings.append(w)
                            elif isinstance(w, list) and len(w) >= 3:
                                word_timings.append({"text": str(w[0]), "start": w[1], "end": w[2]})
            # Extract final complete WAV URL
            if len(parsed) >= 3 and isinstance(parsed[2], dict):
                val = parsed[2].get("value")
                if isinstance(val, dict) and val.get("url"):
                    wav_url = val["url"]

    if wav_url:
        with urllib.request.urlopen(wav_url, timeout=20) as f:
            return f.read(25 * 1024 * 1024), word_timings

    if pcm_fallback:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(bytes(pcm_fallback))
        return buf.getvalue(), word_timings

    return None, []


def synthesize_neutts_space(
    text: str,
    *,
    space_url: str = NEUTTS_DEFAULT_SPACE,
    neutts_voice: str = "Amelia",
    language_code: str = "en",
    sample_file_path: Optional[str] = None,
    ref_transcript: str = "",
) -> Optional[SynthesisResult]:
    """Synthesize 24 kHz WAV speech via NeuTTS Mini 1 Space (stock or zero-shot cloned)."""
    url = (space_url or NEUTTS_DEFAULT_SPACE).strip().rstrip("/")
    if not (url.startswith("http://") or url.startswith("https://")):
        return None
    t0 = time.monotonic()
    lang_name = NEUTTS_LANG_MAP.get((language_code or "en").lower()[:2], "English")
    stock_voice = neutts_voice if neutts_voice in NEUTTS_STOCK_VOICES else "Amelia"

    try:
        remote_ref = _upload_ref_to_space(url, sample_file_path) if sample_file_path and ref_transcript else None
        chunks = split_sentences(text, 300)
        wav_parts: List[bytes] = []
        all_words: List[Dict[str, object]] = []
        offset_s = 0.0

        for chunk in chunks:
            wb, words = _call_neutts_space_chunk(
                url, chunk, lang_name, stock_voice, remote_ref, ref_transcript
            )
            if not wb:
                return None
            wav_parts.append(wb)
            c_dur_ms, _, _ = _analyze_wav_bytes(wb, 16)
            if words:
                for w in words:
                    all_words.append(
                        {
                            "text": str(w.get("text", "")),
                            "start": round(offset_s + float(w.get("start", 0.0)), 3),
                            "end": round(offset_s + float(w.get("end", 0.0)), 3),
                        }
                    )
            else:
                for w in _proportional_word_timings(chunk, c_dur_ms):
                    all_words.append(
                        {
                            "text": w["text"],
                            "start": round(offset_s + float(w["start"]), 3),
                            "end": round(offset_s + float(w["end"]), 3),
                        }
                    )
            offset_s += c_dur_ms / 1000.0

        final_wav = _concat_wav_bytes(wav_parts)
        dur_ms, rms, peaks = _analyze_wav_bytes(final_wav, 64)
        label = "neutts_mini_clone" if remote_ref else "neutts_mini_space"
        return SynthesisResult(
            audio_bytes=final_wav,
            ext="wav",
            content_type="audio/wav",
            duration_ms=dur_ms,
            rms_dbfs=rms,
            waveform_peaks=peaks,
            engine_used=label,
            latency_ms=max(1, int((time.monotonic() - t0) * 1000)),
            word_timings=all_words or _proportional_word_timings(text, dur_ms),
        )
    except Exception:
        return None


# =========================================================================
# 3. Edge-TTS Neural Speech (37+ Male, Female, Kids + WordBoundaries)
# =========================================================================
def _run_coro(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    result_box = []
    err_box = []

    def _runner():
        try:
            result_box.append(asyncio.run(coro))
        except BaseException as exc:
            err_box.append(exc)

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join(timeout=35)
    if err_box:
        raise err_box[0]
    return result_box[0] if result_box else (b"", [])


async def _edge_tts_stream_chunk(text: str, voice: str, rate: str, pitch: str) -> Tuple[bytes, List[Dict[str, object]]]:
    kwargs = {"boundary": "WordBoundary"}
    if rate != "+0%":
        kwargs["rate"] = rate
    if pitch != "+0Hz":
        kwargs["pitch"] = pitch
    comm = edge_tts.Communicate(text, voice, **kwargs)
    buf = bytearray()
    words: List[Dict[str, object]] = []
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buf.extend(chunk["data"])
        elif chunk["type"] == "WordBoundary":
            words.append(
                {
                    "text": chunk["text"],
                    "start": round(chunk["offset"] / 1e7, 3),
                    "end": round((chunk["offset"] + chunk["duration"]) / 1e7, 3),
                }
            )
    return bytes(buf), words


async def _edge_tts_parallel(chunks: List[str], voice: str, rate: str, pitch: str) -> Tuple[bytes, List[Dict[str, object]]]:
    """Synthesize sentence chunks concurrently for scalable long-form speed."""
    sem = asyncio.Semaphore(4)

    async def _one(c: str):
        async with sem:
            return await _edge_tts_stream_chunk(c, voice, rate, pitch)

    parts = await asyncio.gather(*(_one(c) for c in chunks))
    merged = bytearray()
    timings: List[Dict[str, object]] = []
    offset_s = 0.0
    for mp3, wbs in parts:
        merged.extend(mp3)
        dur_s = _estimate_mp3_duration_ms(mp3) / 1000.0
        for w in wbs:
            timings.append(
                {
                    "text": w["text"],
                    "start": round(offset_s + float(w["start"]), 3),
                    "end": round(offset_s + float(w["end"]), 3),
                }
            )
        offset_s += dur_s
    return bytes(merged), timings


def resolve_neural_voice(gender: str = "female", age_group: str = "adult", language_code: str = "en") -> Tuple[str, int, str]:
    """Pick verified (edge_tts_voice, pitch_offset_hz, neutts_stock_voice)."""
    lang = (language_code or "en").lower()
    if age_group == "kids":
        return ("en-GB-OliverNeural", 42, "Oscar") if gender == "male" else ("en-US-AnaNeural", 4, "Amelia")
    by_lang = {
        "hi": ("hi-IN-MadhurNeural", 0, "Oscar") if gender == "male" else ("hi-IN-SwaraNeural", 0, "Amelia"),
        "es": ("es-ES-AlvaroNeural", 0, "Diego") if gender == "male" else ("es-ES-ElviraNeural", 0, "Lucia"),
        "fr": ("fr-FR-YvesNeural", 0, "Louis") if gender == "male" else ("fr-FR-YvetteNeural", 0, "Camille"),
        "de": ("de-DE-ChristophNeural", 0, "Jonas") if gender == "male" else ("de-DE-TanjaNeural", 0, "Lena"),
        "ja": ("ja-JP-KeitaNeural", 0, "Kenji") if gender == "male" else ("ja-JP-NanamiNeural", 0, "Haruka"),
        "ko": ("ko-KR-InJoonNeural", 0, "Junho") if gender == "male" else ("ko-KR-SunHiNeural", 0, "Minji"),
        "zh": ("zh-CN-YunxiaNeural", 0, "Wei") if gender == "male" else ("zh-CN-XiaoxiaoNeural", 0, "Mei"),
        "bn": ("bn-IN-BashkarNeural", 0, "Oscar") if gender == "male" else ("bn-IN-TanishaaNeural", 0, "Amelia"),
        "ta": ("ta-IN-ValluvarNeural", 0, "Oscar") if gender == "male" else ("ta-IN-PallaviNeural", 0, "Amelia"),
        "ar": ("ar-SA-HamedNeural", 0, "Oscar") if gender == "male" else ("ar-SA-ZariyahNeural", 0, "Amelia"),
        "pt": ("pt-BR-AntonioNeural", 0, "Rafael") if gender == "male" else ("pt-BR-FranciscaNeural", 0, "Beatriz"),
        "it": ("it-IT-DiegoNeural", 0, "Marco") if gender == "male" else ("it-IT-IsabellaNeural", 0, "Giulia"),
    }
    if lang in by_lang:
        return by_lang[lang]
    if gender == "male":
        return "en-US-ChristopherNeural", 0, "Oscar"
    if gender == "neutral":
        return "en-US-EmmaMultilingualNeural", 0, "Amelia"
    return "en-US-AvaMultilingualNeural", 0, "Amelia"


def synthesize_neural_speech(
    text: str,
    *,
    neural_voice: str = "en-US-AriaNeural",
    speed: float = 1.0,
    pitch_offset_hz: int = 0,
    pitch_shift_st: float = 0.0,
    style: float = 0.35,
    stability: float = 0.68,
    warmth: float = 0.25,
    clarity: float = 0.35,
    breathiness: float = 0.14,
    reverb: float = 0.08,
    pitch_hz: float = 155.0,
    voice_seed: str = "default",
    allow_offline_fallback: bool = True,
) -> SynthesisResult:
    t0 = time.monotonic()
    clean = " ".join(text.strip().split())
    rate_pct = max(-45, min(65, int(round((speed - 1.0) * 100))))
    rate_str = f"{rate_pct:+d}%"
    total_hz = max(-45, min(55, int(round(pitch_offset_hz + pitch_shift_st * 6.0))))
    pitch_str = f"{total_hz:+d}Hz"

    chunks = split_sentences(clean, 480)
    candidates = [neural_voice or "en-US-AriaNeural", "en-US-AriaNeural", "en-US-BrianNeural"]
    seen = set()
    ordered = [c for c in candidates if not (c in seen or seen.add(c))]

    for idx, v_name in enumerate(ordered):
        try:
            mp3, timings = _run_coro(_edge_tts_parallel(chunks, v_name, rate_str, pitch_str))
            if mp3 and len(mp3) > 256:
                dur_ms = _estimate_mp3_duration_ms(mp3)
                latency = max(1, int((time.monotonic() - t0) * 1000))
                return SynthesisResult(
                    audio_bytes=mp3,
                    ext="mp3",
                    content_type="audio/mpeg",
                    duration_ms=dur_ms,
                    rms_dbfs=-14.2,
                    waveform_peaks=_mp3_speech_peaks(mp3, 64),
                    engine_used="neural_tts" if idx == 0 else "neural_tts_fallback",
                    latency_ms=latency,
                    word_timings=timings or _proportional_word_timings(clean, dur_ms),
                )
        except Exception:
            continue

    if not allow_offline_fallback:
        raise RuntimeError("Neural TTS service unavailable.")

    return synthesize_voice_wav(
        clean,
        pitch_hz=pitch_hz,
        speed=speed,
        stability=stability,
        style=style,
        warmth=warmth,
        clarity=clarity,
        breathiness=breathiness,
        reverb=reverb,
        voice_seed=voice_seed,
        engine_label="local_dsp_offline",
    )


# =========================================================================
# 4. Unified Scalable Synthesis Entrypoint + Streaming Generator
# =========================================================================
def synthesize_speech_scalable(
    text: str,
    *,
    engine_mode: str = "auto",
    model_id: str = "ileven_multilingual_v2",
    language_code: str = "en",
    voice_id: str = "default",
    voice_name: str = "Aria",
    neural_voice: str = "en-US-AriaNeural",
    neutts_voice: str = "Amelia",
    neutts_space_url: str = NEUTTS_DEFAULT_SPACE,
    remote_voicestudio_url: str = "",
    sample_file_path: Optional[str] = None,
    ref_transcript: str = "",
    speed: float = 1.0,
    pitch_offset_hz: int = 0,
    pitch_shift_st: float = 0.0,
    pitch_hz: float = 155.0,
    stability: float = 0.68,
    style: float = 0.35,
    warmth: float = 0.25,
    clarity: float = 0.35,
    breathiness: float = 0.14,
    reverb: float = 0.08,
    use_cache: bool = True,
    auto_fallback: bool = True,
) -> SynthesisResult:
    """Scalable multi-tier TTS orchestrator with SHA-256 caching and fallback:
    1. Cache lookup
    2. Remote VoiceStudio GPU server (if selected/configured)
    3. NeuTTS Mini 1 (local Python or Hugging Face Space — especially for neutts_mini_1 model or zero-shot cloning)
    4. Neural TTS (edge-tts 37+ voices with parallel sentence chunking)
    5. Offline Local DSP WAV fallback
    """
    clean = " ".join(text.strip().split())
    wants_neutts = (
        model_id == "neutts_mini_1"
        or engine_mode in ("neutts_mini", "neutts_space", "neutts_local")
        or (bool(sample_file_path and ref_transcript) and engine_mode == "auto")
    )

    ck = cache_key(
        engine_mode, model_id, language_code, voice_id, neural_voice, neutts_voice,
        round(speed, 2), pitch_offset_hz, round(pitch_shift_st, 1),
        bool(sample_file_path and ref_transcript), clean,
    )
    if use_cache:
        cached = SYNTHESIS_CACHE.get(ck)
        if cached:
            return cached

    res: Optional[SynthesisResult] = None

    # Tier A: Remote VoiceStudio GPU bridge
    if engine_mode in ("remote_voicestudio", "auto") and remote_voicestudio_url:
        t0 = time.monotonic()
        rdata, rlabel = try_remote_voicestudio(remote_voicestudio_url, clean, voice_name, model_id, speed)
        if rdata:
            dur_ms, rms, peaks = _analyze_wav_bytes(rdata, 64)
            res = SynthesisResult(
                audio_bytes=rdata,
                ext="wav",
                content_type="audio/wav",
                duration_ms=dur_ms,
                rms_dbfs=rms,
                waveform_peaks=peaks,
                engine_used=rlabel,
                latency_ms=max(1, int((time.monotonic() - t0) * 1000)),
                word_timings=_proportional_word_timings(clean, dur_ms),
            )
        elif engine_mode == "remote_voicestudio" and not auto_fallback:
            raise RuntimeError(rlabel)

    # Tier B: NeuTTS Mini 1 (Local first, then HF Space)
    if res is None and wants_neutts:
        if engine_mode in ("neutts_local", "neutts_mini", "auto"):
            res = synthesize_neutts_local(
                clean,
                speaker=neutts_voice,
                language_code=language_code,
                ref_audio_path=sample_file_path,
                ref_text=ref_transcript,
            )
        if res is None and engine_mode != "neutts_local":
            res = synthesize_neutts_space(
                clean,
                space_url=neutts_space_url,
                neutts_voice=neutts_voice,
                language_code=language_code,
                sample_file_path=sample_file_path,
                ref_transcript=ref_transcript,
            )
        if res is None and engine_mode in ("neutts_space", "neutts_local") and not auto_fallback:
            raise RuntimeError("NeuTTS Mini 1 engine unavailable.")

    # Tier C: Neural TTS (37+ Male, Female & Kids voices) + Offline DSP fallback
    if res is None:
        res = synthesize_neural_speech(
            clean,
            neural_voice=neural_voice,
            speed=speed,
            pitch_offset_hz=pitch_offset_hz,
            pitch_shift_st=pitch_shift_st,
            style=style,
            stability=stability,
            warmth=warmth,
            clarity=clarity,
            breathiness=breathiness,
            reverb=reverb,
            pitch_hz=pitch_hz,
            voice_seed=voice_id,
            allow_offline_fallback=auto_fallback or engine_mode in ("auto", "local_dsp"),
        )

    if use_cache and res and res.engine_used != "local_dsp_offline":
        SYNTHESIS_CACHE.put(ck, res)
    return res


def stream_synthesis_sse(text: str, **kwargs) -> Iterator[bytes]:
    """Yield Server-Sent Events per sentence chunk for scalable low-latency streaming."""
    sentences = split_sentences(text, 240)
    total = max(1, len(sentences))
    for idx, sent in enumerate(sentences):
        res = synthesize_speech_scalable(sent, **kwargs)
        event = {
            "chunk_index": idx,
            "total_chunks": total,
            "text": sent,
            "engine_used": res.engine_used,
            "content_type": res.content_type,
            "duration_ms": res.duration_ms,
            "word_timings": res.word_timings,
            "audio_base64": base64.b64encode(res.audio_bytes).decode("ascii"),
        }
        yield f"event: chunk\ndata: {json.dumps(event)}\n\n".encode("utf-8")
    yield b"event: done\ndata: {}\n\n"


# =========================================================================
# 5. Offline DSP Fallback & Procedural SFX
# =========================================================================
def synthesize_voice_wav(
    text: str,
    *,
    pitch_hz: float = 155.0,
    speed: float = 1.0,
    stability: float = 0.68,
    style: float = 0.35,
    warmth: float = 0.25,
    clarity: float = 0.35,
    breathiness: float = 0.14,
    reverb: float = 0.08,
    voice_seed: str = "default",
    engine_label: str = "local_dsp",
) -> SynthesisResult:
    t0 = time.monotonic()
    clean = " ".join(text.strip().split())
    words = max(1, len(clean.split()))
    speed_c = max(0.65, min(1.65, speed))
    duration_s = max(1.2, min(14.0, (words * 0.36 + len(clean) * 0.014) / speed_c))
    n_samples = int(duration_s * SAMPLE_RATE)

    seed_int = int(hashlib.sha256(f"{voice_seed}:{clean[:64]}".encode()).hexdigest()[:8], 16)
    rng = random.Random(seed_int)
    formants = [
        (730.0, 1090.0, 2440.0),
        (530.0, 1840.0, 2480.0),
        (270.0, 2290.0, 3010.0),
        (570.0, 840.0, 2410.0),
        (300.0, 870.0, 2240.0),
    ]
    syllables = max(3, min(32, int(words * 1.45)))
    f0_base = max(75.0, min(340.0, pitch_hz))
    two_pi = 2.0 * math.pi
    inv_sr = 1.0 / SAMPLE_RATE
    samples: List[float] = [0.0] * n_samples
    phase = p1 = p2 = p3 = breath_lp = warm_lp = prev = 0.0
    seq = [formants[(ord(ch) + seed_int) % len(formants)] for ch in clean[:48]] or formants

    for i in range(n_samples):
        t = i * inv_sr
        norm_t = t / duration_s
        syl_pos = norm_t * syllables
        syl_idx = int(syl_pos)
        syl_f = syl_pos - syl_idx
        pause = 0.08 if (syl_idx > 0 and syl_idx % 7 == 0) else 1.0
        att = min(1.0, syl_f / 0.14)
        rel = min(1.0, (1.0 - syl_f) / 0.24)
        env = ((att * rel) ** 0.85) * pause
        fade = min(1.0, t / 0.03) * min(1.0, (duration_s - t) / 0.08)
        f0 = f0_base * (1.0 - 0.12 * norm_t + math.sin(t * two_pi * 5.1) * 0.013 * (0.3 + style))
        phase = (phase + f0 * inv_sr) % 1.0
        glottal = math.sin(two_pi * phase) * 0.56 + math.sin(2.0 * two_pi * phase) * 0.27
        va, vb = seq[syl_idx % len(seq)], seq[(syl_idx + 1) % len(seq)]
        p1 = (p1 + (va[0] + (vb[0] - va[0]) * syl_f) * inv_sr) % 1.0
        p2 = (p2 + (va[1] + (vb[1] - va[1]) * syl_f) * inv_sr) % 1.0
        p3 = (p3 + (va[2] + (vb[2] - va[2]) * syl_f) * inv_sr) % 1.0
        formant_mix = math.sin(two_pi * p1) * 0.44 + math.sin(two_pi * p2) * 0.30 + math.sin(two_pi * p3) * 0.11
        breath_lp += 0.18 * (rng.uniform(-1.0, 1.0) - breath_lp)
        sig = (glottal * 0.55 + formant_mix * (0.45 + glottal * 0.32)) * (0.58 + style * 0.42) + breath_lp * breathiness * 0.34
        warm_lp += 0.08 * (sig - warm_lp)
        diff = sig - prev
        prev = sig
        samples[i] = _soft_limit((sig + warm_lp * (warmth * 0.32) + diff * (clarity * 0.38)) * env * fade * 0.82)

    wav_bytes = _encode_wav_pcm16(samples, SAMPLE_RATE)
    dur_ms = int(duration_s * 1000)
    return SynthesisResult(
        audio_bytes=wav_bytes,
        ext="wav",
        content_type="audio/wav",
        duration_ms=dur_ms,
        rms_dbfs=_rms_dbfs(samples),
        waveform_peaks=_extract_peaks(samples, 64),
        engine_used=engine_label,
        latency_ms=max(1, int((time.monotonic() - t0) * 1000)),
        word_timings=_proportional_word_timings(clean, dur_ms),
    )


def synthesize_sfx_wav(prompt: str, duration_s: float = 3.0, loopable: bool = False) -> SynthesisResult:
    t0 = time.monotonic()
    dur = max(1.0, min(8.0, duration_s))
    n = int(dur * SAMPLE_RATE)
    p_low = prompt.lower()
    seed = int(hashlib.sha256(p_low.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    two_pi = 2.0 * math.pi
    inv_sr = 1.0 / SAMPLE_RATE

    samples: List[float] = [0.0] * n
    lp1 = lp2 = phase = phase2 = 0.0
    is_rain = any(k in p_low for k in ("rain", "water", "storm", "ocean", "wave", "wind"))
    is_whoosh = any(k in p_low for k in ("whoosh", "swoosh", "sweep", "transition", "riser", "cinematic"))
    is_chime = any(k in p_low for k in ("chime", "bell", "sparkle", "ping", "notification", "crystal"))

    for i in range(n):
        t = i * inv_sr
        nt = t / dur
        env = (0.85 + 0.15 * math.sin(nt * two_pi)) if loopable else (min(1.0, t / 0.08) * min(1.0, (dur - t) / 0.25))
        noise = rng.uniform(-1.0, 1.0)
        if is_chime:
            decay = math.exp(-t * 2.2) if not loopable else (0.5 + 0.5 * math.sin(nt * two_pi))
            sig = (math.sin(two_pi * 880.0 * t) * 0.42 + math.sin(two_pi * 1318.5 * t) * 0.28 + math.sin(two_pi * 1760.0 * t) * 0.16) * decay
        elif is_whoosh:
            sweep_f = 120.0 + 1800.0 * (math.sin(nt * math.pi) ** 1.7)
            lp1 += min(0.85, two_pi * sweep_f * inv_sr) * (noise - lp1)
            phase += sweep_f * 0.22 * inv_sr
            sig = lp1 * 0.72 + math.sin(two_pi * phase) * 0.28 * math.sin(nt * math.pi)
        elif is_rain:
            lp1 += (0.06 + 0.14 * (0.5 + 0.5 * math.sin(two_pi * 0.35 * t))) * (noise - lp1)
            lp2 += 0.38 * (noise - lp2)
            sig = lp1 * 0.65 + (lp2 - lp1) * 0.32 + (noise * 0.9 if rng.random() > 0.996 else 0.0) * 0.25
        else:
            phase += 110.0 * inv_sr
            phase2 += 164.81 * inv_sr
            lp1 += 0.03 * (noise - lp1)
            sig = math.sin(two_pi * phase) * 0.34 + math.sin(two_pi * phase2) * 0.22 + lp1 * 0.28
        samples[i] = _soft_limit(sig * env * 0.85)

    wav_bytes = _encode_wav_pcm16(samples, SAMPLE_RATE)
    return SynthesisResult(
        audio_bytes=wav_bytes,
        ext="wav",
        content_type="audio/wav",
        duration_ms=int(dur * 1000),
        rms_dbfs=_rms_dbfs(samples),
        waveform_peaks=_extract_peaks(samples, 64),
        engine_used="local_dsp_sfx",
        latency_ms=max(1, int((time.monotonic() - t0) * 1000)),
    )


def try_remote_voicestudio(
    base_url: str,
    text: str,
    voice_name: str,
    model_id: str,
    speed: float,
) -> Tuple[Optional[bytes], str]:
    url = base_url.strip().rstrip("/")
    if not url or not (url.startswith("http://") or url.startswith("https://")):
        return None, "Invalid remote VoiceStudio URL"
    payload = json.dumps(
        {
            "model": model_id or "tts-1",
            "input": text,
            "voice": voice_name,
            "speed": speed,
            "response_format": "wav",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/v1/audio/speech",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            if resp.status == 200:
                data = resp.read(25 * 1024 * 1024)
                if data[:4] == b"RIFF":
                    return data, "remote_voicestudio"
    except (urllib.error.URLError, TimeoutError, OSError):
        pass
    return None, "Remote VoiceStudio unreachable"
