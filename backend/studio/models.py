import uuid
from django.db import models


def _uid() -> str:
    return uuid.uuid4().hex[:12]


class VoiceProfile(models.Model):
    CATEGORY_CHOICES = [
        ("premade", "Premade"),
        ("cloned", "Cloned"),
        ("designed", "Designed"),
        ("professional", "Professional"),
    ]

    id = models.CharField(primary_key=True, max_length=24, default=_uid, editable=False)
    name = models.CharField(max_length=80)
    description = models.CharField(max_length=280, blank=True, default="")
    category = models.CharField(max_length=20, choices=CATEGORY_CHOICES, default="premade")
    language = models.CharField(max_length=40, default="English")
    language_code = models.CharField(max_length=16, default="en")
    accent = models.CharField(max_length=48, default="Neutral")
    gender = models.CharField(max_length=24, default="neutral")
    age_group = models.CharField(max_length=24, default="adult")
    use_case = models.CharField(max_length=48, default="narration")

    # Acoustic & DSP voice traits (used by both Rust WASM DSP and Python engine)
    pitch_hz = models.FloatField(default=155.0)
    neural_voice = models.CharField(max_length=80, default="en-US-AriaNeural")
    neutts_voice = models.CharField(max_length=48, blank=True, default="Amelia")
    pitch_offset_hz = models.IntegerField(default=0)
    stability = models.FloatField(default=0.68)
    similarity = models.FloatField(default=0.80)
    style = models.FloatField(default=0.35)
    speed = models.FloatField(default=1.0)
    warmth = models.FloatField(default=0.25)
    clarity = models.FloatField(default=0.35)
    breathiness = models.FloatField(default=0.14)
    reverb = models.FloatField(default=0.08)
    color_hue = models.IntegerField(default=225)

    model_id = models.CharField(max_length=64, default="ileven_multilingual_v2")
    is_cloned = models.BooleanField(default=False)
    is_builtin = models.BooleanField(default=False)
    consent_verified = models.BooleanField(default=False)
    sample_duration_s = models.FloatField(default=0.0)
    sample_file = models.FileField(upload_to="voice_samples/", blank=True, null=True)
    ref_transcript = models.TextField(max_length=1000, blank=True, default="")
    tags = models.JSONField(default=list, blank=True)
    uses_count = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-is_builtin", "-uses_count", "-created_at"]

    def __str__(self) -> str:
        return f"{self.name} ({self.category})"


class GenerationJob(models.Model):
    STATUS_CHOICES = [
        ("queued", "Queued"),
        ("processing", "Processing"),
        ("completed", "Completed"),
        ("failed", "Failed"),
    ]

    id = models.CharField(primary_key=True, max_length=24, default=_uid, editable=False)
    voice = models.ForeignKey(
        VoiceProfile,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="generations",
    )
    voice_name = models.CharField(max_length=80, blank=True, default="")
    text = models.TextField(max_length=5000)
    language_code = models.CharField(max_length=16, default="en")
    model_id = models.CharField(max_length=64, default="ileven_multilingual_v2")
    output_format = models.CharField(max_length=24, default="wav_24000")

    stability = models.FloatField(default=0.68)
    similarity = models.FloatField(default=0.80)
    style = models.FloatField(default=0.35)
    speed = models.FloatField(default=1.0)
    pitch_shift = models.FloatField(default=0.0)

    engine_used = models.CharField(max_length=48, default="local_dsp")
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="completed")
    duration_ms = models.PositiveIntegerField(default=0)
    rms_dbfs = models.FloatField(default=-16.0)
    character_count = models.PositiveIntegerField(default=0)
    latency_ms = models.PositiveIntegerField(default=0)
    audio_file = models.FileField(upload_to="generations/", blank=True, null=True)
    waveform_peaks = models.JSONField(default=list, blank=True)
    word_timings = models.JSONField(default=list, blank=True)
    progress = models.PositiveSmallIntegerField(default=100)
    error_message = models.CharField(max_length=280, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class DubbingProject(models.Model):
    STATUS_CHOICES = [
        ("ready", "Ready"),
        ("processing", "Processing"),
        ("completed", "Completed"),
    ]

    id = models.CharField(primary_key=True, max_length=24, default=_uid, editable=False)
    title = models.CharField(max_length=120)
    source_language = models.CharField(max_length=16, default="en")
    target_languages = models.JSONField(default=list)
    speaker_count = models.PositiveSmallIntegerField(default=1)
    preserve_background = models.BooleanField(default=True)
    source_filename = models.CharField(max_length=180, blank=True, default="")
    duration_s = models.FloatField(default=12.0)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="completed")
    progress = models.PositiveSmallIntegerField(default=100)
    transcript = models.JSONField(default=list, blank=True)
    dubbed_tracks = models.JSONField(default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]


class AudiobookProject(models.Model):
    id = models.CharField(primary_key=True, max_length=24, default=_uid, editable=False)
    title = models.CharField(max_length=160)
    author = models.CharField(max_length=120, blank=True, default="")
    default_voice = models.ForeignKey(
        VoiceProfile,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="audiobooks",
    )
    chapters = models.JSONField(default=list, blank=True)
    export_format = models.CharField(max_length=16, default="wav")
    total_characters = models.PositiveIntegerField(default=0)
    estimated_duration_s = models.PositiveIntegerField(default=0)
    status = models.CharField(max_length=20, default="draft")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]


class TranscriptionRecord(models.Model):
    id = models.CharField(primary_key=True, max_length=24, default=_uid, editable=False)
    title = models.CharField(max_length=160)
    language = models.CharField(max_length=16, default="auto")
    model_used = models.CharField(max_length=64, default="whisper_compatible_local")
    source_filename = models.CharField(max_length=180, blank=True, default="")
    duration_s = models.FloatField(default=0.0)
    speaker_diarization = models.BooleanField(default=True)
    text = models.TextField(blank=True, default="")
    segments = models.JSONField(default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class SoundEffect(models.Model):
    id = models.CharField(primary_key=True, max_length=24, default=_uid, editable=False)
    prompt = models.CharField(max_length=280)
    category = models.CharField(max_length=40, default="atmosphere")
    duration_s = models.FloatField(default=3.0)
    influence = models.FloatField(default=0.45)
    loopable = models.BooleanField(default=False)
    engine_used = models.CharField(max_length=48, default="local_dsp_sfx")
    audio_file = models.FileField(upload_to="sfx/", blank=True, null=True)
    waveform_peaks = models.JSONField(default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class EngineConfig(models.Model):
    ENGINE_CHOICES = [
        ("auto", "Auto (NeuTTS Mini 1 / Neural TTS + Smart Fallback)"),
        ("neutts_mini", "NeuTTS Mini 1 (Local if installed, else HF Space)"),
        ("neutts_space", "NeuTTS Mini 1 Space API (24kHz WAV + Cloning)"),
        ("neutts_local", "NeuTTS Mini 1 On-Device (Python neutts)"),
        ("neural_tts", "Neural TTS (37+ Male, Female & Kids Voices)"),
        ("local_dsp", "Local DSP Formant Engine (Offline-ready)"),
        ("remote_voicestudio", "Remote VoiceStudio Server (FastAPI)"),
        ("elevenlabs_compat", "ElevenLabs Compatible API"),
    ]

    active_engine = models.CharField(max_length=32, choices=ENGINE_CHOICES, default="auto")
    neutts_space_url = models.CharField(
        max_length=255, blank=True, default="https://neuphonic-neutts-mini-1.hf.space"
    )
    remote_voicestudio_url = models.CharField(max_length=255, blank=True, default="")
    elevenlabs_base_url = models.CharField(
        max_length=255, blank=True, default="https://api.elevenlabs.io"
    )
    default_model = models.CharField(max_length=64, default="ileven_multilingual_v2")
    max_chars_per_request = models.PositiveIntegerField(default=5000)
    cache_enabled = models.BooleanField(default=True)
    auto_fallback = models.BooleanField(default=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self) -> str:
        return f"EngineConfig({self.active_engine})"
