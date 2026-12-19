"""Autonomous Long-Narrative AI Video Generation System."""

__version__ = "0.1.0"

from src.sound_library import (
    AcousticFilterEngine,
    AmbientBedConfig,
    AudioMixer,
    ChapterSoundDesign,
    FoleyCue,
    ProceduralAudioGenerator,
    SoundCategory,
    SoundLibrary,
    SoundSampleMetadata,
)

__all__ = [
    "SoundLibrary",
    "AudioMixer",
    "AcousticFilterEngine",
    "ProceduralAudioGenerator",
    "SoundCategory",
    "SoundSampleMetadata",
    "AmbientBedConfig",
    "FoleyCue",
    "ChapterSoundDesign",
]
