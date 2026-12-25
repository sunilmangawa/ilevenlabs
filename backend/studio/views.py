import io
import math
import time
import wave

from django.conf import settings
from django.core.files.base import ContentFile
from django.http import HttpResponse
from django.db.models import Sum
from rest_framework import status, viewsets
from rest_framework.decorators import action, api_view
from rest_framework.response import Response

from .engines import (
    SAMPLE_RATE,
    resolve_neural_voice,
    synthesize_neural_speech,
    synthesize_sfx_wav,
    try_remote_voicestudio,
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
        "id": "ileven_multilingual_v2",
        "name": "Ileven Multilingual v2",
        "description": "Lifelike prosody & rich emotional cadence across 32+ languages.",
        "latency": "Balanced",
        "max_chars": 5000,
        "supports_style": True,
    },
    {
        "id": "ileven_flash_v2_5",
        "name": "Ileven Flash v2.5",
        "description": "Ultra-low latency streaming voice engine for live agents & dictation.",
        "latency": "Ultra-low (~75ms)",
        "max_chars": 5000,
        "supports_style": False,
    },
    {
        "id": "ileven_turbo_v2",
        "name": "Ileven Turbo v2",
        "description": "Best speed-to-quality balance for long-form Studio & dubbing.",
        "latency": "Low",
        "max_chars": 5000,
        "supports_style": True,
    },
    {
        "id": "omnivoice_local_bridge",
        "name": "VoiceStudio Local Bridge (OmniVoice)",
        "description": "OpenAI-compatible bridge to a local or remote debpalash/VoiceStudio server.",
        "latency": "Hardware-dependent",
        "max_chars": 5000,
        "supports_style": True,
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
        neural_voice, pitch_off = resolve_neural_voice(gender, age_group, lang_code)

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
            tags=["cloned", "ivc"],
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
        neural_voice, default_off = resolve_neural_voice(gender, age_group, lang_code)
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
        """Return a live synthesized neural speech preview for this voice profile."""
        voice = self.get_object()
        sample_text = f"Hello! I am {voice.name} on ilevenlabs. Listen to how clear and natural my voice sounds."
        result = synthesize_neural_speech(
            sample_text,
            neural_voice=voice.neural_voice,
            speed=voice.speed,
            pitch_offset_hz=voice.pitch_offset_hz,
            pitch_hz=voice.pitch_hz,
            stability=voice.stability,
            style=voice.style,
            warmth=voice.warmth,
            clarity=voice.clarity,
            breathiness=voice.breathiness,
            reverb=voice.reverb,
            voice_seed=voice.id,
        )
        resp = HttpResponse(result.audio_bytes, content_type=result.content_type)
        resp["Content-Disposition"] = f'inline; filename="{voice.id}-preview.{result.ext}"'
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
        engine_used = "neural_tts"
        audio_bytes = None
        ext = "mp3"
        output_fmt = "mp3_24000"
        latency_ms = 0
        duration_ms = 0
        rms_dbfs = -14.2
        peaks = []

        remote_url = cfg.remote_voicestudio_url or settings.VOICESTUDIO_REMOTE_URL
        if cfg.active_engine in ("remote_voicestudio", "auto") and remote_url:
            t0 = time.monotonic()
            remote_data, label = try_remote_voicestudio(remote_url, text, voice.name, model_id, speed)
            if remote_data:
                audio_bytes = remote_data
                ext = "wav"
                output_fmt = "wav_24000"
                engine_used = label
                latency_ms = max(1, int((time.monotonic() - t0) * 1000))
                duration_ms = int(_validate_wav_bytes_duration(remote_data) * 1000)
                peaks = [round(0.25 + 0.65 * abs(math.sin(i * 0.45)), 3) for i in range(64)]
            elif cfg.active_engine == "remote_voicestudio" and not cfg.auto_fallback:
                return Response({"error": label}, status=status.HTTP_502_BAD_GATEWAY)

        if audio_bytes is None:
            res = synthesize_neural_speech(
                text,
                neural_voice=voice.neural_voice,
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
                voice_seed=voice.id,
            )
            audio_bytes = res.audio_bytes
            ext = res.ext
            output_fmt = "mp3_24000" if ext == "mp3" else "wav_24000"
            duration_ms = res.duration_ms
            rms_dbfs = res.rms_dbfs
            peaks = res.waveform_peaks
            engine_used = res.engine_used
            latency_ms = res.latency_ms

        job = GenerationJob.objects.create(
            voice=voice,
            voice_name=voice.name,
            text=text,
            language_code=language_code,
            model_id=model_id,
            output_format=output_fmt,
            stability=stability,
            similarity=similarity,
            style=style,
            speed=speed,
            pitch_shift=pitch_shift,
            engine_used=engine_used,
            status="completed",
            duration_ms=duration_ms,
            rms_dbfs=rms_dbfs,
            character_count=len(text),
            latency_ms=latency_ms,
            waveform_peaks=peaks,
        )
        job.audio_file.save(f"{job.id}.{ext}", ContentFile(audio_bytes), save=True)
        voice.uses_count += 1
        voice.save(update_fields=["uses_count"])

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
        uploaded = request.FILES.get("audio_file")
        filename = uploaded.name if uploaded else (request.data.get("source_filename") or "live_dictation.wav")
        dur = float(request.data.get("duration_s") or 0.0)
        if uploaded and dur <= 0:
            raw = uploaded.read()
            dur = _validate_wav_bytes_duration(raw) or round(max(2.0, len(raw) / 32000.0), 1)
        if not text:
            text = (
                f"Captured audio '{filename}' ({dur:.1f}s). "
                "Connect a remote VoiceStudio Faster-Whisper server in Engine Settings for neural transcription, "
                "or use live browser microphone dictation right inside ilevenlabs."
            )
        words = text.split()
        segments = []
        if words:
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
            "version": "1.0.0",
            "active_engine": cfg.active_engine,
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


@api_view(["GET"])
def catalog_view(request):
    return Response({"models": MODELS_CATALOG, "languages": SUPPORTED_LANGUAGES})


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
    """OpenAI / VoiceStudio compatible POST /v1/audio/speech endpoint."""
    text = (request.data.get("input") or "").strip()
    if not text:
        return Response({"error": {"message": "Field 'input' is required."}}, status=400)
    voice_key = request.data.get("voice") or ""
    speed = max(0.65, min(1.65, float(request.data.get("speed") or 1.0)))
    voice = (
        VoiceProfile.objects.filter(pk=voice_key).first()
        or VoiceProfile.objects.filter(name__iexact=voice_key).first()
        or VoiceProfile.objects.first()
    )
    res = synthesize_neural_speech(
        text[:5000],
        neural_voice=voice.neural_voice if voice else "en-US-AriaNeural",
        speed=speed,
        pitch_offset_hz=voice.pitch_offset_hz if voice else 0,
        pitch_hz=voice.pitch_hz if voice else 155.0,
        stability=voice.stability if voice else 0.68,
        style=voice.style if voice else 0.35,
        warmth=voice.warmth if voice else 0.25,
        clarity=voice.clarity if voice else 0.35,
        breathiness=voice.breathiness if voice else 0.14,
        reverb=voice.reverb if voice else 0.08,
        voice_seed=voice.id if voice else "compat",
    )
    resp = HttpResponse(res.audio_bytes, content_type=res.content_type)
    resp["X-Ilevenlabs-Engine"] = res.engine_used
    resp["X-Ilevenlabs-Latency-Ms"] = str(res.latency_ms)
    return resp
