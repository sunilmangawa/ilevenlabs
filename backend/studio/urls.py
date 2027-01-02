from django.urls import include, path
from rest_framework.routers import DefaultRouter

from .views import (
    AudiobookProjectViewSet,
    DubbingProjectViewSet,
    GenerationJobViewSet,
    SoundEffectViewSet,
    TranscriptionRecordViewSet,
    VoiceProfileViewSet,
    catalog_view,
    engine_config_view,
    health_view,
    openai_speech_compat_view,
    stream_generation_view,
    tinyasr_catalog_view,
    tinyasr_model_proxy_view,
)

router = DefaultRouter()
router.register("voices", VoiceProfileViewSet, basename="voice")
router.register("generations", GenerationJobViewSet, basename="generation")
router.register("dubbing", DubbingProjectViewSet, basename="dubbing")
router.register("audiobooks", AudiobookProjectViewSet, basename="audiobook")
router.register("transcriptions", TranscriptionRecordViewSet, basename="transcription")
router.register("sfx", SoundEffectViewSet, basename="sfx")

urlpatterns = [
    path("health/", health_view, name="api-health"),
    path("catalog/", catalog_view, name="api-catalog"),
    path("engine-config/", engine_config_view, name="api-engine-config"),
    path("generations/stream/", stream_generation_view, name="api-generations-stream"),
    path("tinyasr/catalog/", tinyasr_catalog_view, name="api-tinyasr-catalog"),
    path("tinyasr/models/<str:filename>", tinyasr_model_proxy_view, name="api-tinyasr-model"),
    path("v1/audio/speech", openai_speech_compat_view, name="openai-speech-compat"),
    path("", include(router.urls)),
]
