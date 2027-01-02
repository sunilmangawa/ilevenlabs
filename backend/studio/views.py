import io
import math
import os
import re
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

from django.conf import settings
from django.core.files.base import ContentFile
from django.db import close_old_connections
from django.db.models import Sum
from django.http import FileResponse, HttpResponse, StreamingHttpResponse
from rest_framework import status, viewsets
from rest_framework.decorators import action, api_view
from rest_framework.response import Response

from .engines import (
    JOB_EXECUTOR,
    NEUTTS_DEFAULT_SPACE,
    SAMPLE_RATE,
    SYNTHESIS_CACHE,
    neutts_local_available,
    resolve_neural_voice,
    stream_synthesis_sse,
    synthesize_sfx_wav,
    synthesize_speech_scalable,
)
from .models import (
    AudiobookProject,
    DubbingProject,
    EngineConfig,
    GenerationJob,
    SoundEffect,
    TranscriptionRecord,
    VoiceProfile,
)
from .serializers import (
    AudiobookProjectSerializer,
    DubbingProjectSerializer,
    EngineConfigSerializer,
    GenerationJobSerializer,
    SoundEffectSerializer,
    TranscriptionRecordSerializer,
    VoiceProfileSerializer,
)

SUPPORTED_LANGUAGES = [
    {"code": "en", "name": "English", "native": "English"},
    {"code": "hi", "name": "Hindi", "native": "हिन्दी"},
    {"code": "es", "name": "Spanish", "native": "Español"},
    {"code": "fr", "name": "French", "native": "Français"},
    {"code": "de", "name": "German", "native": "Deutsch"},
    {"code": "ja", "name": "Japanese", "native": "日本語"},
    {"code": "ko", "name": "Korean", "native": "한국어"},
    {"code": "zh", "name": "Mandarin", "native": "中文"},
    {"code": "ar", "name": "Arabic", "native": "العربية"},
    {"code": "pt", "name": "Portuguese", "native": "Português"},
    {"code": "it", "name": "Italian", "native": "Italiano"},
    {"code": "bn", "name": "Bengali", "native": "বাংলা"},
    {"code": "ta", "name": "Tamil", "native": "தமிழ்"},
    {"code": "te", "name": "Telugu", "native": "తెలుగు"},
    {"code": "ru", "name": "Russian", "native": "Русский"},
    {"code": "nl", "name": "Dutch", "native": "Nederlands"},
    {"code": "tr", "name": "Turkish", "native": "Türkçe"},
    {"code": "pl", "name": "Polish", "native": "Polski"},
    {"code": "sv", "name": "Swedish", "native": "Svenska"},
    {"code": "vi", "name": "Vietnamese", "native": "Tiếng Việt"},
]

MODELS_CATALOG = [
    {
        "id": "neutts_mini_1",
        "name": "NeuTTS Mini 1 (On-Device / Space)",
        "description": "Neuphonic 37M edge TTS across 9 languages with 3s zero-shot cloning, streaming, & word timings.",
        "latency": "Ultra-low (~47ms on-device)",
        "max_chars": 5000,
        "supports_style": False,
        "supports_word_timings": True,
    },
    {
        "id": "ileven_multilingual_v2",
        "name": "Ileven Multilingual v2",
        "description": "Lifelike prosody & rich emotional cadence across 32+ languages.",
        "latency": "Balanced",
        "max_chars": 5000,
        "supports_style": True,
        "supports_word_timings": True,
    },
    {
        "id": "ileven_flash_v2_5",
        "name": "Ileven Flash v2.5",
        "description": "Ultra-low latency streaming voice engine for live agents & dictation.",
        "latency": "Ultra-low (~75ms)",
        "max_chars": 5000,
        "supports_style": False,
        "supports_word_timings": True,
    },
    {
        "id": "ileven_turbo_v2",
        "name": "Ileven Turbo v2",
        "description": "Best speed-to-quality balance for long-form Studio & dubbing.",
        "latency": "Low",
        "max_chars": 5000,
        "supports_style": True,
        "supports_word_timings": True,
    },
    {
        "id": "omnivoice_local_bridge",
        "name": "VoiceStudio Local Bridge (OmniVoice)",
        "description": "OpenAI-compatible bridge to a local or remote debpalash/VoiceStudio server.",
        "latency": "Hardware-dependent",
        "max_chars": 5000,
        "supports_style": True,
        "supports_word_timings": False,
    },
]


def _get_engine_config() -> EngineConfig:
    cfg, _ = EngineConfig.objects.get_or_create(pk=1)
    return cfg


def _validate_wav_bytes_duration(raw: bytes) -> float:
    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or SAMPLE_RATE
            return round(frames / float(rate), 2)
    except Exception:
        return 0.0


def _translate_sample_line(text: str, lang_code: str) -> str:
    """Clean demo translation helper for dubbing preview tracks."""
    prefixes = {
        "es": "[ES] ",
        "fr": "[FR] ",
        "de": "[DE] ",
        "hi": "[HI] ",
        "ja": "[JA] ",
        "pt": "[PT] ",
        "it": "[IT] ",
        "ar": "[AR] ",
        "zh": "[ZH] ",
        "ko": "[KO] ",
    }
    return f"{prefixes.get(lang_code, f'[{lang_code.upper()}] ')}{text}"


class VoiceProfileViewSet(viewsets.ModelViewSet):
    queryset = VoiceProfile.objects.all()
    serializer_class = VoiceProfileSerializer

    def get_queryset(self):
        qs = super().get_queryset()
        cat = self.request.query_params.get("category")
        lang = self.request.query_params.get("language_code")
        q = self.request.query_params.get("q")
        if cat:
            qs = qs.filter(category=cat)
        if lang:
            qs = qs.filter(language_code=lang)
        if q:
            qs = qs.filter(name__icontains=q.strip()) | qs.filter(description__icontains=q.strip())
        return qs

    @action(detail=False, methods=["post"], url_path="clone")
    def clone_voice(self, request):
        """Instant Voice Cloning (IVC) endpoint — mirrors VoiceStudio's local voice cloning flow."""
        name = (request.data.get("name") or "").strip()
        if not name:
            return Response({"error": "Voice name is required."}, status=status.HTTP_400_BAD_REQUEST)
        consent = str(request.data.get("consent_verified", "")).lower() in ("true", "1", "yes", "on")
        if not consent:
            return Response(
                {"error": "Voice consent confirmation is required before cloning."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        sample = request.FILES.get("sample_file")
        sample_dur = 0.0
        estimated_pitch = float(request.data.get("pitch_hz") or 165.0)

        if sample:
            if sample.size > 20 * 1024 * 1024:
                return Response(
                    {"error": "Audio sample must be under 20 MB."},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            raw = sample.read()
            sample.seek(0)
            dur = _validate_wav_bytes_duration(raw)
            sample_dur = dur if dur > 0 else round(max(3.0, min(60.0, sample.size / 48000.0)), 1)
            # Subtle deterministic pitch derivation from sample bytes
            estimated_pitch = round(105.0 + ((sum(raw[:256]) % 130) if raw else 55), 1)
        else:
            sample_dur = float(request.data.get("sample_duration_s") or 12.0)

        lang_code = request.data.get("language_code") or "en"
        gender = request.data.get("gender") or "neutral"
        age_group = request.data.get("age_group") or "adult"
        neural_voice, pitch_off, neutts_voice = resolve_neural_voice(gender, age_group, lang_code)

        voice = VoiceProfile.objects.create(
            name=name[:80],
            description=(request.data.get("description") or "Cloned custom voice profile.")[:280],
            category="cloned",
            language=request.data.get("language") or "English",
            language_code=lang_code,
            accent=request.data.get("accent") or "Custom",
            gender=gender,
            age_group=age_group,
            use_case=request.data.get("use_case") or "custom",
            pitch_hz=estimated_pitch,
            neural_voice=request.data.get("neural_voice") or neural_voice,
            neutts_voice=request.data.get("neutts_voice") or neutts_voice,
            pitch_offset_hz=int(request.data.get("pitch_offset_hz") or pitch_off),
            stability=float(request.data.get("stability") or 0.72),
            similarity=float(request.data.get("similarity") or 0.90),
            style=float(request.data.get("style") or 0.30),
            warmth=float(request.data.get("warmth") or 0.32),
            clarity=float(request.data.get("clarity") or 0.42),
            breathiness=float(request.data.get("breathiness") or 0.14),
            reverb=float(request.data.get("reverb") or 0.06),
            color_hue=int(request.data.get("color_hue") or 270) % 360,
            is_cloned=True,
            is_builtin=False,
            consent_verified=True,
            sample_duration_s=sample_dur,
            sample_file=sample,
            ref_transcript=(request.data.get("ref_transcript") or "").strip()[:1000],
            tags=["cloned", "ivc", "neutts-zero-shot"] if request.data.get("ref_transcript") else ["cloned", "ivc"],
        )
        return Response(
            VoiceProfileSerializer(voice, context={"request": request}).data,
            status=status.HTTP_201_CREATED,
        )

    @action(detail=False, methods=["post"], url_path="design")
    def design_voice(self, request):
        """Parametric Voice Design — create a brand-new synthetic voice from sliders/prompt."""
        name = (request.data.get("name") or "Designed Voice").strip()[:80]
        gender = request.data.get("gender") or "neutral"
        age_group = request.data.get("age_group") or "adult"
        accent = request.data.get("accent") or "Neutral"
        lang_code = request.data.get("language_code") or "en"
        base_pitch = {"female": 212.0, "male": 118.0}.get(gender, 162.0)
        age_offset = {"kids": 44.0, "young": 16.0, "senior": -14.0}.get(age_group, 0.0)
        pitch = float(request.data.get("pitch_hz") or (base_pitch + age_offset))
        neural_voice, default_off, neutts_voice = resolve_neural_voice(gender, age_group, lang_code)
        pitch_off = int(round((pitch - base_pitch) * 0.45)) if age_group != "kids" else default_off

        voice = VoiceProfile.objects.create(
            name=name,
            description=(request.data.get("description") or f"{age_group.title()} {gender} voice, {accent} accent.")[:280],
            category="designed",
            language=request.data.get("language") or "English",
            language_code=lang_code,
            accent=accent,
            gender=gender,
            age_group=age_group,
            use_case=request.data.get("use_case") or "narration",
            pitch_hz=max(75.0, min(320.0, pitch)),
            neural_voice=neural_voice,
            neutts_voice=neutts_voice,
            pitch_offset_hz=max(-40, min(50, pitch_off)),
            stability=float(request.data.get("stability") or 0.65),
            similarity=float(request.data.get("similarity") or 0.78),
            style=float(request.data.get("style") or 0.45),
            warmth=float(request.data.get("warmth") or 0.30),
            clarity=float(request.data.get("clarity") or 0.40),
            breathiness=float(request.data.get("breathiness") or 0.16),
            reverb=float(request.data.get("reverb") or 0.08),
            color_hue=int(request.data.get("color_hue") or 195) % 360,
            is_cloned=False,
            is_builtin=False,
            tags=["designed", gender, age_group],
        )
        return Response(
            VoiceProfileSerializer(voice, context={"request": request}).data,
            status=status.HTTP_201_CREATED,
        )

    @action(detail=True, methods=["get"])
    def preview(self, request, pk=None):
        """Return a live synthesized speech preview for this voice profile (cached)."""
        voice = self.get_object()
        cfg = _get_engine_config()
        sample_text = f"Hello! I am {voice.name} on ilevenlabs. Listen to how clear and natural my voice sounds."
        result = synthesize_speech_scalable(
            sample_text,
            engine_mode=cfg.active_engine,
            model_id=cfg.default_model,
            language_code=voice.language_code,
            voice_id=voice.id,
            voice_name=voice.name,
            neural_voice=voice.neural_voice,
            neutts_voice=voice.neutts_voice,
            neutts_space_url=cfg.neutts_space_url or NEUTTS_DEFAULT_SPACE,
            remote_voicestudio_url=cfg.remote_voicestudio_url or settings.VOICESTUDIO_REMOTE_URL,
            sample_file_path=voice.sample_file.path if voice.sample_file else None,
            ref_transcript=voice.ref_transcript,
            speed=voice.speed,
            pitch_offset_hz=voice.pitch_offset_hz,
            pitch_hz=voice.pitch_hz,
            stability=voice.stability,
            style=voice.style,
            warmth=voice.warmth,
            clarity=voice.clarity,
            breathiness=voice.breathiness,
            reverb=voice.reverb,
            use_cache=cfg.cache_enabled,
            auto_fallback=cfg.auto_fallback,
        )
        resp = HttpResponse(result.audio_bytes, content_type=result.content_type)
        resp["Content-Disposition"] = f'inline; filename="{voice.id}-preview.{result.ext}"'
        resp["X-Ilevenlabs-Engine"] = result.engine_used
        resp["X-Ilevenlabs-Cache"] = "hit" if result.cache_hit else "miss"
        resp["Cache-Control"] = "public, max-age=3600"
        return resp

    def destroy(self, request, *args, **kwargs):
        instance = self.get_object()
        if instance.is_builtin:
            return Response(
                {"error": "Built-in studio voices cannot be deleted."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        return super().destroy(request, *args, **kwargs)


class GenerationJobViewSet(viewsets.ModelViewSet):
    queryset = GenerationJob.objects.all()
    serializer_class = GenerationJobSerializer

    def create(self, request, *args, **kwargs):
        text = (request.data.get("text") or "").strip()
        if not text:
            return Response({"error": "Text prompt cannot be empty."}, status=status.HTTP_400_BAD_REQUEST)
        cfg = _get_engine_config()
        if len(text) > cfg.max_chars_per_request:
            return Response(
                {"error": f"Text exceeds limit of {cfg.max_chars_per_request} characters."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        voice_id = request.data.get("voice") or request.data.get("voice_id")
        voice = VoiceProfile.objects.filter(pk=voice_id).first() if voice_id else VoiceProfile.objects.first()
        if not voice:
            return Response({"error": "No voice profile available."}, status=status.HTTP_400_BAD_REQUEST)

        stability = max(0.0, min(1.0, float(request.data.get("stability", voice.stability))))
        similarity = max(0.0, min(1.0, float(request.data.get("similarity", voice.similarity))))
        style = max(0.0, min(1.0, float(request.data.get("style", voice.style))))
        speed = max(0.65, min(1.65, float(request.data.get("speed", voice.speed))))
        pitch_shift = max(-8.0, min(8.0, float(request.data.get("pitch_shift", 0.0))))
        model_id = request.data.get("model_id") or cfg.default_model
        language_code = request.data.get("language_code") or voice.language_code

        effective_pitch = voice.pitch_hz * (2.0 ** (pitch_shift / 12.0))
        async_mode = str(request.data.get("async_mode", "false")).lower() in ("true", "1", "yes")
        sample_path = voice.sample_file.path if voice.sample_file else None
        remote_url = cfg.remote_voicestudio_url or settings.VOICESTUDIO_REMOTE_URL

        def _execute_synthesis(job_id: str):
            close_old_connections()
            j = GenerationJob.objects.get(pk=job_id)
            try:
                res = synthesize_speech_scalable(
                    text,
                    engine_mode=cfg.active_engine,
                    model_id=model_id,
                    language_code=language_code,
                    voice_id=voice.id,
                    voice_name=voice.name,
                    neural_voice=voice.neural_voice,
                    neutts_voice=voice.neutts_voice,
                    neutts_space_url=cfg.neutts_space_url or NEUTTS_DEFAULT_SPACE,
                    remote_voicestudio_url=remote_url,
                    sample_file_path=sample_path,
                    ref_transcript=voice.ref_transcript,
                    speed=speed,
                    pitch_offset_hz=voice.pitch_offset_hz,
                    pitch_shift_st=pitch_shift,
                    pitch_hz=effective_pitch,
                    stability=stability,
                    style=style,
                    warmth=voice.warmth,
                    clarity=voice.clarity,
                    breathiness=voice.breathiness,
                    reverb=voice.reverb,
                    use_cache=cfg.cache_enabled,
                    auto_fallback=cfg.auto_fallback,
                )
                j.engine_used = res.engine_used
                j.output_format = "mp3_24000" if res.ext == "mp3" else "wav_24000"
                j.duration_ms = res.duration_ms
                j.rms_dbfs = res.rms_dbfs
                j.latency_ms = res.latency_ms
                j.waveform_peaks = res.waveform_peaks
                j.word_timings = res.word_timings
                j.progress = 100
                j.status = "completed"
                j.audio_file.save(f"{j.id}.{res.ext}", ContentFile(res.audio_bytes), save=True)
                VoiceProfile.objects.filter(pk=voice.pk).update(uses_count=voice.uses_count + 1)
            except Exception as exc:
                j.status = "failed"
                j.error_message = str(exc)[:280]
                j.save(update_fields=["status", "error_message"])
            finally:
                close_old_connections()

        job = GenerationJob.objects.create(
            voice=voice,
            voice_name=voice.name,
            text=text,
            language_code=language_code,
            model_id=model_id,
            output_format="wav_24000",
            stability=stability,
            similarity=similarity,
            style=style,
            speed=speed,
            pitch_shift=pitch_shift,
            engine_used=cfg.active_engine,
            status="queued" if async_mode else "processing",
            progress=0 if async_mode else 50,
            character_count=len(text),
        )

        if async_mode:
            JOB_EXECUTOR.submit(_execute_synthesis, job.id)
            return Response(
                GenerationJobSerializer(job, context={"request": request}).data,
                status=status.HTTP_202_ACCEPTED,
            )

        _execute_synthesis(job.id)
        job.refresh_from_db()
        if job.status == "failed":
            return Response({"error": job.error_message or "Synthesis failed."}, status=status.HTTP_502_BAD_GATEWAY)

        return Response(
            GenerationJobSerializer(job, context={"request": request}).data,
            status=status.HTTP_201_CREATED,
        )


class DubbingProjectViewSet(viewsets.ModelViewSet):
    queryset = DubbingProject.objects.all()
    serializer_class = DubbingProjectSerializer

    def create(self, request, *args, **kwargs):
        title = (request.data.get("title") or "Untitled Dub").strip()[:120]
        source_lang = request.data.get("source_language") or "en"
        targets = request.data.get("target_languages") or ["es", "hi"]
        if isinstance(targets, str):
            targets = [t.strip() for t in targets.split(",") if t.strip()]
        script_text = (
            request.data.get("script")
            or "Welcome everyone. Today we are exploring local-first neural voice synthesis with ilevenlabs."
        ).strip()
        speakers = max(1, min(8, int(request.data.get("speaker_count") or 1)))
        preserve_bg = str(request.data.get("preserve_background", "true")).lower() in ("true", "1", "yes")

        lines = [ln.strip() for ln in script_text.replace("?", ".").replace("!", ".").split(".") if ln.strip()]
        transcript = []
        cursor = 0.0
        for idx, line in enumerate(lines[:12]):
            seg_dur = round(max(1.8, len(line.split()) * 0.42), 2)
            transcript.append(
                {
                    "speaker": f"Speaker {(idx % speakers) + 1}",
                    "start_s": round(cursor, 2),
                    "end_s": round(cursor + seg_dur, 2),
                    "text": line,
                }
            )
            cursor += seg_dur + 0.35

        dubbed_tracks = [
            {
                "language_code": code,
                "status": "ready",
                "duration_s": round(cursor, 2),
                "segments": [
                    {**seg, "translated_text": _translate_sample_line(seg["text"], code)}
                    for seg in transcript
                ],
            }
            for code in targets[:8]
        ]

        project = DubbingProject.objects.create(
            title=title,
            source_language=source_lang,
            target_languages=targets[:8],
            speaker_count=speakers,
            preserve_background=preserve_bg,
            source_filename=request.data.get("source_filename") or "uploaded_clip.mp4",
            duration_s=round(max(2.0, cursor), 2),
            status="completed",
            progress=100,
            transcript=transcript,
            dubbed_tracks=dubbed_tracks,
        )
        return Response(DubbingProjectSerializer(project).data, status=status.HTTP_201_CREATED)


class AudiobookProjectViewSet(viewsets.ModelViewSet):
    queryset = AudiobookProject.objects.all()
    serializer_class = AudiobookProjectSerializer

    def perform_create(self, serializer):
        chapters = serializer.validated_data.get("chapters") or []
        total_chars = sum(len(str(c.get("text", ""))) for c in chapters if isinstance(c, dict))
        est_sec = max(1, int(total_chars / 14.5))
        serializer.save(total_characters=total_chars, estimated_duration_s=est_sec)

    def perform_update(self, serializer):
        chapters = serializer.validated_data.get("chapters", serializer.instance.chapters) or []
        total_chars = sum(len(str(c.get("text", ""))) for c in chapters if isinstance(c, dict))
        est_sec = max(1, int(total_chars / 14.5))
        serializer.save(total_characters=total_chars, estimated_duration_s=est_sec)


class TranscriptionRecordViewSet(viewsets.ModelViewSet):
    queryset = TranscriptionRecord.objects.all()
    serializer_class = TranscriptionRecordSerializer

    def create(self, request, *args, **kwargs):
        title = (request.data.get("title") or "Quick Transcript").strip()[:160]
        text = (request.data.get("text") or "").strip()
        lang = request.data.get("language") or "en"
        model_used = (request.data.get("model_used") or "tinyasr_zipformer_wasm")[:64]
        custom_segments = request.data.get("segments")
        uploaded = request.FILES.get("audio_file")
        filename = uploaded.name if uploaded else (request.data.get("source_filename") or "live_dictation.wav")
        dur = float(request.data.get("duration_s") or 0.0)
        if uploaded and dur <= 0:
            raw = uploaded.read()
            dur = _validate_wav_bytes_duration(raw) or round(max(2.0, len(raw) / 32000.0), 1)
        if not text:
            text = (
                f"Captured audio '{filename}' ({dur:.1f}s). "
                "Use TinyASR On-Device WASM or live microphone dictation right inside ilevenlabs."
            )
        words = text.split()
        segments = custom_segments if isinstance(custom_segments, list) and custom_segments else []
        if not segments and words:
            chunk = 14
            seg_dur = max(1.5, (dur or len(words) * 0.42) / max(1, math.ceil(len(words) / chunk)))
            for i in range(0, len(words), chunk):
                idx = i // chunk
                segments.append(
                    {
                        "speaker": f"Speaker {(idx % 2) + 1}",
                        "start_s": round(idx * seg_dur, 2),
                        "end_s": round((idx + 1) * seg_dur, 2),
                        "text": " ".join(words[i : i + chunk]),
                    }
                )
        rec = TranscriptionRecord.objects.create(
            title=title,
            language=lang,
            model_used=model_used,
            source_filename=filename[:180],
            duration_s=round(max(1.0, dur or len(words) * 0.42), 2),
            speaker_diarization=True,
            text=text,
            segments=segments,
        )
        return Response(TranscriptionRecordSerializer(rec).data, status=status.HTTP_201_CREATED)


class SoundEffectViewSet(viewsets.ModelViewSet):
    queryset = SoundEffect.objects.all()
    serializer_class = SoundEffectSerializer

    def create(self, request, *args, **kwargs):
        prompt = (request.data.get("prompt") or "").strip()
        if not prompt:
            return Response({"error": "SFX prompt is required."}, status=status.HTTP_400_BAD_REQUEST)
        duration_s = max(1.0, min(8.0, float(request.data.get("duration_s") or 3.0)))
        loopable = str(request.data.get("loopable", "false")).lower() in ("true", "1", "yes")
        category = request.data.get("category") or "atmosphere"

        res = synthesize_sfx_wav(prompt, duration_s=duration_s, loopable=loopable)
        sfx = SoundEffect.objects.create(
            prompt=prompt[:280],
            category=category[:40],
            duration_s=duration_s,
            influence=max(0.0, min(1.0, float(request.data.get("influence") or 0.45))),
            loopable=loopable,
            engine_used=res.engine_used,
            waveform_peaks=res.waveform_peaks,
        )
        sfx.audio_file.save(f"{sfx.id}.{res.ext}", ContentFile(res.audio_bytes), save=True)
        return Response(
            SoundEffectSerializer(sfx, context={"request": request}).data,
            status=status.HTTP_201_CREATED,
        )


@api_view(["GET"])
def health_view(request):
    cfg = _get_engine_config()
    total_chars = GenerationJob.objects.aggregate(total=Sum("character_count"))["total"] or 0
    return Response(
        {
            "status": "ok",
            "service": "ilevenlabs-api",
            "version": "2.0.0",
            "active_engine": cfg.active_engine,
            "neutts_local_installed": neutts_local_available(),
            "cache": SYNTHESIS_CACHE.stats(),
            "stats": {
                "voices": VoiceProfile.objects.count(),
                "generations": GenerationJob.objects.count(),
                "dubbing_projects": DubbingProject.objects.count(),
                "audiobooks": AudiobookProject.objects.count(),
                "transcriptions": TranscriptionRecord.objects.count(),
                "sound_effects": SoundEffect.objects.count(),
                "characters_synthesized": total_chars,
            },
        }
    )


@api_view(["POST"])
def stream_generation_view(request):
    """Server-Sent Events streaming endpoint for sentence-chunked low-latency audio."""
    text = (request.data.get("text") or "").strip()
    if not text:
        return Response({"error": "Text prompt cannot be empty."}, status=status.HTTP_400_BAD_REQUEST)
    cfg = _get_engine_config()
    voice_id = request.data.get("voice") or request.data.get("voice_id")
    voice = VoiceProfile.objects.filter(pk=voice_id).first() if voice_id else VoiceProfile.objects.first()
    model_id = request.data.get("model_id") or cfg.default_model
    language_code = request.data.get("language_code") or (voice.language_code if voice else "en")
    speed = max(0.65, min(1.65, float(request.data.get("speed") or (voice.speed if voice else 1.0))))

    gen = stream_synthesis_sse(
        text[: cfg.max_chars_per_request],
        engine_mode=cfg.active_engine,
        model_id=model_id,
        language_code=language_code,
        voice_id=voice.id if voice else "stream",
        voice_name=voice.name if voice else "Aria",
        neural_voice=voice.neural_voice if voice else "en-US-AriaNeural",
        neutts_voice=voice.neutts_voice if voice else "Amelia",
        neutts_space_url=cfg.neutts_space_url or NEUTTS_DEFAULT_SPACE,
        remote_voicestudio_url=cfg.remote_voicestudio_url or settings.VOICESTUDIO_REMOTE_URL,
        sample_file_path=voice.sample_file.path if (voice and voice.sample_file) else None,
        ref_transcript=voice.ref_transcript if voice else "",
        speed=speed,
        pitch_offset_hz=voice.pitch_offset_hz if voice else 0,
        use_cache=cfg.cache_enabled,
        auto_fallback=cfg.auto_fallback,
    )
    resp = StreamingHttpResponse(gen, content_type="text/event-stream")
    resp["Cache-Control"] = "no-cache"
    return resp


@api_view(["GET"])
def catalog_view(request):
    return Response({"models": MODELS_CATALOG, "languages": SUPPORTED_LANGUAGES})


TINYASR_HF_BASE = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"
TINYASR_FILE_RE = re.compile(r"^[a-z0-9_.-]+\.(?:tzf|onnx|bin|tpar)\.gz$")
TINYASR_PACKS = [
    {"file": "en-ru-uk.tzf.gz", "label": "English, Russian, Ukrainian", "mb": 33.4, "langs": ["en", "ru", "uk"]},
    {"file": "en-es-it-pt.tzf.gz", "label": "Spanish, Italian, Portuguese", "mb": 32.2, "langs": ["es", "it", "pt"]},
    {"file": "fr-de.tzf.gz", "label": "French, German", "mb": 32.3, "langs": ["fr", "de"]},
    {"file": "hi-mr-ur.tzf.gz", "label": "Hindi, Marathi, Urdu", "mb": 31.8, "langs": ["hi", "mr", "ur"]},
    {"file": "ja.tzf.gz", "label": "Japanese", "mb": 37.0, "langs": ["ja"]},
    {"file": "ko.tzf.gz", "label": "Korean", "mb": 36.0, "langs": ["ko"]},
    {"file": "zh.tzf.gz", "label": "Chinese (Simplified & Traditional)", "mb": 37.2, "langs": ["zh", "zh-Hans", "zh-Hant"]},
    {"file": "ar.tzf.gz", "label": "Arabic (Standard + 11 dialects)", "mb": 31.3, "langs": ["ar"]},
    {"file": "gu-bn-pa-si-or-as.tzf.gz", "label": "Bengali, Gujarati, Punjabi, Sinhala, Odia, Assamese", "mb": 36.5, "langs": ["bn", "gu", "pa", "si", "or", "as"]},
    {"file": "ta-te-kn-ml.tzf.gz", "label": "Tamil, Telugu, Kannada, Malayalam", "mb": 37.0, "langs": ["ta", "te", "kn", "ml"]},
    {"file": "nl-sv-no-da-is-af.tzf.gz", "label": "Dutch, Swedish, Norwegian, Danish, Icelandic, Afrikaans", "mb": 36.5, "langs": ["nl", "sv", "da", "is", "af"]},
    {"file": "pl-cs-sk.tzf.gz", "label": "Polish, Czech, Slovak", "mb": 31.8, "langs": ["pl", "cs", "sk"]},
    {"file": "tr-az.tzf.gz", "label": "Turkish, Azerbaijani", "mb": 31.3, "langs": ["tr", "az"]},
    {"file": "vi.tzf.gz", "label": "Vietnamese", "mb": 35.1, "langs": ["vi"]},
]


@api_view(["GET"])
def tinyasr_catalog_view(request):
    """Return TinyASR INT4 Zipformer model catalog (75 languages) and local cache status."""
    cache_dir = Path(settings.MEDIA_ROOT) / "tinyasr_cache"
    cached = {p.name for p in cache_dir.glob("*.gz")} if cache_dir.exists() else set()
    packs = [{**p, "cached": p["file"] in cached} for p in TINYASR_PACKS]
    return Response(
        {
            "engine": "tinyasr-rust-wasm",
            "wasm_url": "/wasm/tinyasr.wasm",
            "vad_file": "silero_vad.onnx.gz",
            "para_file": "tinypar.tpar.gz",
            "lid_file": "tinylid.bin.gz",
            "packs": packs,
            "cached_files": sorted(cached),
        }
    )


def tinyasr_model_proxy_view(request, filename: str):
    """Allowlisted caching proxy for TelegramMessenger/TinyASR models (.gz).
    Downloads once from HuggingFace into MEDIA_ROOT/tinyasr_cache/ so subsequent
    clients and sessions load directly from local disk without CORS issues."""
    if request.method != "GET":
        return HttpResponse(status=405)
    if not TINYASR_FILE_RE.match(filename):
        return HttpResponse("Invalid TinyASR model filename.", status=400)

    cache_dir = (Path(settings.MEDIA_ROOT) / "tinyasr_cache").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = (cache_dir / filename).resolve()
    if target.parent != cache_dir:
        return HttpResponse("Invalid path.", status=400)

    if not target.is_file():
        remote_url = f"{TINYASR_HF_BASE}/{filename}"
        tmp_path = cache_dir / f".{filename}.part"
        req = urllib.request.Request(remote_url, headers={"User-Agent": "ilevenlabs-tinyasr-cache/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out:
                total = 0
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > 65 * 1024 * 1024:
                        raise ValueError("Model exceeds safety cap.")
                    out.write(chunk)
            os.replace(tmp_path, target)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            return HttpResponse(f"Unable to fetch TinyASR model: {exc}", status=502)

    resp = FileResponse(open(target, "rb"), content_type="application/gzip")
    resp["Cache-Control"] = "public, max-age=604800, immutable"
    return resp


@api_view(["GET", "PATCH", "PUT"])
def engine_config_view(request):
    cfg = _get_engine_config()
    if request.method == "GET":
        return Response(EngineConfigSerializer(cfg).data)
    serializer = EngineConfigSerializer(cfg, data=request.data, partial=True)
    serializer.is_valid(raise_exception=True)
    serializer.save()
    return Response(serializer.data)


@api_view(["POST"])
def openai_speech_compat_view(request):
    """OpenAI / VoiceStudio / NeuTTS compatible POST /v1/audio/speech endpoint."""
    text = (request.data.get("input") or "").strip()
    if not text:
        return Response({"error": {"message": "Field 'input' is required."}}, status=400)
    cfg = _get_engine_config()
    voice_key = request.data.get("voice") or ""
    model_id = request.data.get("model") or cfg.default_model
    language_code = request.data.get("language") or "en"
    speed = max(0.65, min(1.65, float(request.data.get("speed") or 1.0)))
    voice = (
        VoiceProfile.objects.filter(pk=voice_key).first()
        or VoiceProfile.objects.filter(name__iexact=voice_key).first()
        or VoiceProfile.objects.first()
    )
    res = synthesize_speech_scalable(
        text[: cfg.max_chars_per_request],
        engine_mode=cfg.active_engine,
        model_id=model_id,
        language_code=voice.language_code if (voice and language_code == "en") else language_code,
        voice_id=voice.id if voice else "compat",
        voice_name=voice.name if voice else "Aria",
        neural_voice=voice.neural_voice if voice else "en-US-AriaNeural",
        neutts_voice=voice.neutts_voice if voice else "Amelia",
        neutts_space_url=cfg.neutts_space_url or NEUTTS_DEFAULT_SPACE,
        remote_voicestudio_url=cfg.remote_voicestudio_url or settings.VOICESTUDIO_REMOTE_URL,
        sample_file_path=voice.sample_file.path if (voice and voice.sample_file) else None,
        ref_transcript=voice.ref_transcript if voice else "",
        speed=speed,
        pitch_offset_hz=voice.pitch_offset_hz if voice else 0,
        pitch_hz=voice.pitch_hz if voice else 155.0,
        stability=voice.stability if voice else 0.68,
        style=voice.style if voice else 0.35,
        warmth=voice.warmth if voice else 0.25,
        clarity=voice.clarity if voice else 0.35,
        breathiness=voice.breathiness if voice else 0.14,
        reverb=voice.reverb if voice else 0.08,
        use_cache=cfg.cache_enabled,
        auto_fallback=cfg.auto_fallback,
    )
    resp = HttpResponse(res.audio_bytes, content_type=res.content_type)
    resp["X-Ilevenlabs-Engine"] = res.engine_used
    resp["X-Ilevenlabs-Cache"] = "hit" if res.cache_hit else "miss"
    resp["X-Ilevenlabs-Latency-Ms"] = str(res.latency_ms)
    return resp
