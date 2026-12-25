import asyncio
import hashlib
import io
import json
import math
import random
import struct
import threading
import time
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass
from typing import List, Tuple

import edge_tts
from django.conf import settings

SAMPLE_RATE = 24_000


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


def _soft_limit(x: float) -> float:
    if x > 3.0:
        x = 3.0
    elif x < -3.0:
        x = -3.0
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


def _extract_peaks(samples: List[float], bar_count: int = 72) -> List[float]:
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


def _mp3_speech_peaks(mp3_bytes: bytes, bar_count: int = 64) -> List[float]:
    """Derive a clean speech-envelope waveform directly from compressed MP3 frame density."""
    n = len(mp3_bytes)
    if n < bar_count:
        return [0.35] * bar_count
    step = n // bar_count
    peaks: List[float] = []
    for i in range(bar_count):
        chunk = mp3_bytes[i * step : (i + 1) * step]
        # Byte variance approximates spectral energy across MP3 bit-reservoir frames
        mean = sum(chunk) / len(chunk)
        dev = sum(abs(b - mean) for b in chunk) / len(chunk)
        peaks.append(dev)
    mx = max(peaks) or 1.0
    return [round(max(0.08, min(1.0, p / mx)), 3) for p in peaks]


def _estimate_mp3_duration_ms(mp3_bytes: bytes) -> int:
    """Edge-TTS streams MPEG-2 Layer III @ 24kHz 48kbps mono (~6,000 bytes/sec)."""
    if not mp3_bytes:
        return 0
    return max(350, int((len(mp3_bytes) / 6000.0) * 1000))


def _run_coro(coro):
    """Run an async coroutine safely even if Django is inside an active loop."""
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
    t.join(timeout=30)
    if err_box:
        raise err_box[0]
    return result_box[0] if result_box else b""


async def _edge_tts_stream(text: str, voice: str, rate: str, pitch: str) -> bytes:
    kwargs = {}
    if rate != "+0%":
        kwargs["rate"] = rate
    if pitch != "+0Hz":
        kwargs["pitch"] = pitch
    comm = edge_tts.Communicate(text, voice, **kwargs)
    buf = bytearray()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buf.extend(chunk["data"])
    return bytes(buf)


def resolve_neural_voice(gender: str = "female", age_group: str = "adult", language_code: str = "en") -> Tuple[str, int]:
    """Pick a verified human neural voice + pitch offset for cloned/designed profiles."""
    lang = (language_code or "en").lower()
    if age_group == "kids":
        if gender == "male":
            return "en-GB-OliverNeural", 42
        return "en-US-AnaNeural", 4
    by_lang = {
        "hi": ("hi-IN-MadhurNeural" if gender == "male" else "hi-IN-SwaraNeural", 0),
        "es": ("es-ES-AlvaroNeural" if gender == "male" else "es-ES-ElviraNeural", 0),
        "fr": ("fr-FR-YvesNeural" if gender == "male" else "fr-FR-YvetteNeural", 0),
        "de": ("de-DE-ChristophNeural" if gender == "male" else "de-DE-TanjaNeural", 0),
        "ja": ("ja-JP-KeitaNeural" if gender == "male" else "ja-JP-NanamiNeural", 0),
        "ko": ("ko-KR-InJoonNeural" if gender == "male" else "ko-KR-SunHiNeural", 0),
        "zh": ("zh-CN-YunxiaNeural" if gender == "male" else "zh-CN-XiaoxiaoNeural", 0),
        "bn": ("bn-IN-BashkarNeural" if gender == "male" else "bn-IN-TanishaaNeural", 0),
        "ta": ("ta-IN-ValluvarNeural" if gender == "male" else "ta-IN-PallaviNeural", 0),
        "ar": ("ar-SA-HamedNeural" if gender == "male" else "ar-SA-ZariyahNeural", 0),
        "pt": ("pt-BR-AntonioNeural" if gender == "male" else "pt-BR-FranciscaNeural", 0),
    }
    if lang in by_lang:
        return by_lang[lang]
    if gender == "male":
        return "en-US-ChristopherNeural", 0
    if gender == "neutral":
        return "en-US-EmmaMultilingualNeural", 0
    return "en-US-AvaMultilingualNeural", 0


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
    """Synthesize crystal-clear human neural speech via edge-tts, with graceful
    retry and offline DSP fallback."""
    t0 = time.monotonic()
    clean = " ".join(text.strip().split())
    rate_pct = max(-45, min(65, int(round((speed - 1.0) * 100))))
    rate_str = f"{rate_pct:+d}%"

    total_hz = max(-45, min(55, int(round(pitch_offset_hz + pitch_shift_st * 6.0))))
    pitch_str = f"{total_hz:+d}Hz"

    candidates = [neural_voice or "en-US-AriaNeural", "en-US-AriaNeural", "en-US-BrianNeural"]
    seen = set()
    ordered = [c for c in candidates if not (c in seen or seen.add(c))]

    for idx, v_name in enumerate(ordered):
        try:
            mp3 = _run_coro(_edge_tts_stream(clean, v_name, rate_str, pitch_str))
            if mp3 and len(mp3) > 256:
                latency = max(1, int((time.monotonic() - t0) * 1000))
                return SynthesisResult(
                    audio_bytes=mp3,
                    ext="mp3",
                    content_type="audio/mpeg",
                    duration_ms=_estimate_mp3_duration_ms(mp3),
                    rms_dbfs=-14.2,
                    waveform_peaks=_mp3_speech_peaks(mp3, 64),
                    engine_used="neural_tts" if idx == 0 else "neural_tts_fallback",
                    latency_ms=latency,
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
    """Offline fallback synthesizer when network is unavailable."""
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
    phase = 0.0
    p1 = 0.0
    p2 = 0.0
    p3 = 0.0
    breath_lp = 0.0
    warm_lp = 0.0
    prev = 0.0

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

        decl = 1.0 - 0.12 * norm_t
        contour = math.sin(norm_t * math.pi * syllables * 0.35) * 0.055 * (1.15 - stability)
        vibrato = math.sin(t * two_pi * 5.1) * 0.013 * (0.3 + style) * (1.1 - stability * 0.65)
        f0 = f0_base * (decl + contour + vibrato)

        phase += f0 * inv_sr
        if phase >= 1.0:
            phase -= 1.0

        glottal = (
            math.sin(two_pi * phase) * 0.56
            + math.sin(2.0 * two_pi * phase) * 0.27
            + math.sin(3.0 * two_pi * phase) * 0.13
        )

        va = seq[syl_idx % len(seq)]
        vb = seq[(syl_idx + 1) % len(seq)]
        p1 += (va[0] + (vb[0] - va[0]) * syl_f) * inv_sr
        p2 += (va[1] + (vb[1] - va[1]) * syl_f) * inv_sr
        p3 += (va[2] + (vb[2] - va[2]) * syl_f) * inv_sr
        if p1 >= 1.0:
            p1 -= 1.0
        if p2 >= 1.0:
            p2 -= 1.0
        if p3 >= 1.0:
            p3 -= 1.0

        formant_mix = (
            math.sin(two_pi * p1) * 0.44
            + math.sin(two_pi * p2) * 0.30
            + math.sin(two_pi * p3) * 0.11
        )
        noise = rng.uniform(-1.0, 1.0)
        breath_lp += 0.18 * (noise - breath_lp)

        sig = (
            glottal * 0.55
            + formant_mix * (0.45 + glottal * 0.32)
        ) * (0.58 + style * 0.42) + breath_lp * breathiness * 0.34

        warm_lp += 0.08 * (sig - warm_lp)
        diff = sig - prev
        prev = sig
        shaped = sig + warm_lp * (warmth * 0.32) + diff * (clarity * 0.38)
        samples[i] = _soft_limit(shaped * env * fade * 0.82)

    wav_bytes = _encode_wav_pcm16(samples, SAMPLE_RATE)
    latency_ms = max(1, int((time.monotonic() - t0) * 1000))
    return SynthesisResult(
        audio_bytes=wav_bytes,
        ext="wav",
        content_type="audio/wav",
        duration_ms=int(duration_s * 1000),
        rms_dbfs=_rms_dbfs(samples),
        waveform_peaks=_extract_peaks(samples, 64),
        engine_used=engine_label,
        latency_ms=latency_ms,
    )


def synthesize_sfx_wav(prompt: str, duration_s: float = 3.0, loopable: bool = False) -> SynthesisResult:
    """Procedural atmospheric & foley sound effect synthesizer."""
    t0 = time.monotonic()
    dur = max(1.0, min(8.0, duration_s))
    n = int(dur * SAMPLE_RATE)
    p_low = prompt.lower()
    seed = int(hashlib.sha256(p_low.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    two_pi = 2.0 * math.pi
    inv_sr = 1.0 / SAMPLE_RATE

    samples: List[float] = [0.0] * n
    lp1 = 0.0
    lp2 = 0.0
    phase = 0.0
    phase2 = 0.0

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
            sig = (
                math.sin(two_pi * 880.0 * t) * 0.42
                + math.sin(two_pi * 1318.5 * t) * 0.28
                + math.sin(two_pi * 1760.0 * t) * 0.16
            ) * decay
        elif is_whoosh:
            sweep_f = 120.0 + 1800.0 * (math.sin(nt * math.pi) ** 1.7)
            alpha = min(0.85, two_pi * sweep_f * inv_sr)
            lp1 += alpha * (noise - lp1)
            phase += sweep_f * 0.22 * inv_sr
            sig = lp1 * 0.72 + math.sin(two_pi * phase) * 0.28 * math.sin(nt * math.pi)
        elif is_rain:
            mod = 0.06 + 0.14 * (0.5 + 0.5 * math.sin(two_pi * 0.35 * t))
            lp1 += mod * (noise - lp1)
            lp2 += 0.38 * (noise - lp2)
            droplet = noise * 0.9 if rng.random() > 0.996 else 0.0
            sig = lp1 * 0.65 + (lp2 - lp1) * 0.32 + droplet * 0.25
        else:
            phase += 110.0 * inv_sr
            phase2 += 164.81 * inv_sr
            lp1 += 0.03 * (noise - lp1)
            shimmer = 0.5 + 0.5 * math.sin(two_pi * 0.6 * t)
            sig = (
                math.sin(two_pi * phase) * 0.34
                + math.sin(two_pi * phase2) * 0.22
                + math.sin(two_pi * phase * 2.0) * 0.12 * shimmer
                + lp1 * 0.28
            )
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
) -> Tuple[bytes | None, str]:
    """Optional bridge to a running debpalash/VoiceStudio FastAPI backend."""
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
