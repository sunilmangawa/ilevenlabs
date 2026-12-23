from django.contrib import admin
from .models import (
    AudiobookProject,
    DubbingProject,
    EngineConfig,
    GenerationJob,
    SoundEffect,
    TranscriptionRecord,
    VoiceProfile,
)

admin.site.register(VoiceProfile)
admin.site.register(GenerationJob)
admin.site.register(DubbingProject)
admin.site.register(AudiobookProject)
admin.site.register(TranscriptionRecord)
admin.site.register(SoundEffect)
admin.site.register(EngineConfig)
