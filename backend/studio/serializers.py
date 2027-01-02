from rest_framework import serializers
from .models import (
    AudiobookProject,
    DubbingProject,
    EngineConfig,
    GenerationJob,
    SoundEffect,
    TranscriptionRecord,
    VoiceProfile,
)


class VoiceProfileSerializer(serializers.ModelSerializer):
    sample_url = serializers.SerializerMethodField()

    class Meta:
        model = VoiceProfile
        fields = [
            "id",
            "name",
            "description",
            "category",
            "language",
            "language_code",
            "accent",
            "gender",
            "age_group",
            "use_case",
            "pitch_hz",
            "neural_voice",
            "neutts_voice",
            "pitch_offset_hz",
            "stability",
            "similarity",
            "style",
            "speed",
            "warmth",
            "clarity",
            "breathiness",
            "reverb",
            "color_hue",
            "model_id",
            "is_cloned",
            "is_builtin",
            "consent_verified",
            "sample_duration_s",
            "sample_url",
            "ref_transcript",
            "tags",
            "uses_count",
            "created_at",
        ]
        read_only_fields = ["id", "is_builtin", "uses_count", "created_at", "sample_url"]

    def get_sample_url(self, obj):
        if obj.sample_file:
            request = self.context.get("request")
            return request.build_absolute_uri(obj.sample_file.url) if request else obj.sample_file.url
        return None


class GenerationJobSerializer(serializers.ModelSerializer):
    audio_url = serializers.SerializerMethodField()

    class Meta:
        model = GenerationJob
        fields = [
            "id",
            "voice",
            "voice_name",
            "text",
            "language_code",
            "model_id",
            "output_format",
            "stability",
            "similarity",
            "style",
            "speed",
            "pitch_shift",
            "engine_used",
            "status",
            "duration_ms",
            "rms_dbfs",
            "character_count",
            "latency_ms",
            "audio_url",
            "waveform_peaks",
            "word_timings",
            "progress",
            "error_message",
            "created_at",
        ]
        read_only_fields = [
            "id",
            "voice_name",
            "engine_used",
            "status",
            "duration_ms",
            "rms_dbfs",
            "character_count",
            "latency_ms",
            "audio_url",
            "waveform_peaks",
            "word_timings",
            "progress",
            "error_message",
            "created_at",
        ]

    def get_audio_url(self, obj):
        if obj.audio_file:
            request = self.context.get("request")
            return request.build_absolute_uri(obj.audio_file.url) if request else obj.audio_file.url
        return None


class DubbingProjectSerializer(serializers.ModelSerializer):
    class Meta:
        model = DubbingProject
        fields = "__all__"
        read_only_fields = ["id", "created_at", "updated_at"]


class AudiobookProjectSerializer(serializers.ModelSerializer):
    class Meta:
        model = AudiobookProject
        fields = "__all__"
        read_only_fields = ["id", "created_at", "updated_at"]


class TranscriptionRecordSerializer(serializers.ModelSerializer):
    class Meta:
        model = TranscriptionRecord
        fields = "__all__"
        read_only_fields = ["id", "created_at"]


class SoundEffectSerializer(serializers.ModelSerializer):
    audio_url = serializers.SerializerMethodField()

    class Meta:
        model = SoundEffect
        fields = [
            "id",
            "prompt",
            "category",
            "duration_s",
            "influence",
            "loopable",
            "engine_used",
            "audio_url",
            "waveform_peaks",
            "created_at",
        ]
        read_only_fields = ["id", "engine_used", "audio_url", "waveform_peaks", "created_at"]

    def get_audio_url(self, obj):
        if obj.audio_file:
            request = self.context.get("request")
            return request.build_absolute_uri(obj.audio_file.url) if request else obj.audio_file.url
        return None


class EngineConfigSerializer(serializers.ModelSerializer):
    has_elevenlabs_key = serializers.SerializerMethodField()

    class Meta:
        model = EngineConfig
        fields = [
            "id",
            "active_engine",
            "neutts_space_url",
            "remote_voicestudio_url",
            "elevenlabs_base_url",
            "default_model",
            "max_chars_per_request",
            "cache_enabled",
            "auto_fallback",
            "has_elevenlabs_key",
            "updated_at",
        ]
        read_only_fields = ["id", "has_elevenlabs_key", "updated_at"]

    def get_has_elevenlabs_key(self, obj):
        from django.conf import settings
        return bool(settings.ELEVENLABS_API_KEY)
