"""Sound Library & Secondary Audio Engine for Atmospheric Suspense & Documentaries.

This module provides an end-to-end sound effects and acoustic management library:
- Sound sample catalog indexing & metadata management for assets in `assets/sfx/`
- Broadcast-grade procedural audio synthesis (48kHz, 16-bit PCM, seamless ambient loops)
- Realistic physical modeling for World Bibles (rain on tin roofs, wind in reeds, 50Hz hum,
  sub-bass hydro impacts, cassette clicks, radio squelch, ice cracking, etc.)
- Persona-based acoustic voice filtering (Soviet shortwave radio, Legenda cassette warmth)
- Multi-track Python DSP mixer with sidechain ducking (-24 dB -> -30 dB) and precision Foley
  cue placement in inter-sentence pauses with EBU R128 loudness mastering (-14.0 LUFS)
"""

import argparse
import datetime
import json
import logging
from enum import Enum
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pyloudnorm as pyln
import scipy.signal as signal
import soundfile as sf
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_RATE = 48000
DEFAULT_AMBIENT_VOLUME_DB = -24.0
DEFAULT_DUCKING_DEPTH_DB = -6.0
DEFAULT_FOLEY_VOLUME_DB = -12.0
DEFAULT_FOLEY_DELAY_MS = 200


class SoundCategory(str, Enum):
    """Categories of secondary audio assets."""
    AMBIENT = "ambient"
    FOLEY = "foley"
    SUBTERRANEAN = "subterranean"
    RADIO_FX = "radio_fx"
    TRANSITION = "transition"


class SoundSampleMetadata(BaseModel):
    """Metadata for an indexed secondary audio sample."""
    sample_id: str = Field(..., description="Unique sample identifier e.g. 'ambient/swamp_autumn_rain_loop.wav'")
    category: SoundCategory = Field(..., description="Functional sound category")
    file_path: str = Field(..., description="Relative or absolute path to audio file")
    duration_seconds: float = Field(..., description="Duration in seconds")
    sample_rate: int = Field(default=DEFAULT_SAMPLE_RATE, description="Sample rate in Hz")
    channels: int = Field(default=2, description="Channel count (1=mono, 2=stereo)")
    base_volume_db: float = Field(default=-24.0, description="Recommended default playback volume in dB")
    description: str = Field(..., description="Sensory/acoustic description of sound")
    tags: List[str] = Field(default_factory=list, description="Descriptive search tags")
    loopable: bool = Field(default=False, description="Whether the sample is seamlessly loopable")

    @field_validator("duration_seconds")
    @classmethod
    def validate_duration(cls, v: float) -> float:
        return round(float(v), 3)


class AmbientBedConfig(BaseModel):
    """Configuration for continuous background ambient audio bed."""
    track: str = Field(..., description="Sample ID or file path to ambient track")
    volume_db: float = Field(default=DEFAULT_AMBIENT_VOLUME_DB, description="Resting volume in dB (default -24 dB)")
    ducking_depth_db: float = Field(default=DEFAULT_DUCKING_DEPTH_DB, description="Attenuation during speech (default -6 dB)")
    fade_in_seconds: float = Field(default=2.0, description="Ambient fade in duration at chapter start")
    fade_out_seconds: float = Field(default=2.0, description="Ambient fade out duration at chapter end")


class FoleyCue(BaseModel):
    """Spot sound effect triggered in pauses between sentences or at exact timestamps."""
    cue_id: str = Field(..., description="Unique cue identifier e.g. 'foley_01'")
    trigger_after_sentence: int = Field(default=0, description="0-based sentence index after which cue fires")
    trigger_at_seconds: Optional[float] = Field(
        default=None,
        description="Optional exact trigger time in seconds (e.g. 0.0 for cold-open stingers); overrides trigger_after_sentence",
    )
    sample: str = Field(..., description="Sample ID or path e.g. 'foley/cassette_recorder_click.wav'")
    volume_db: float = Field(default=DEFAULT_FOLEY_VOLUME_DB, description="Cue playback volume in dB")
    delay_ms: int = Field(default=DEFAULT_FOLEY_DELAY_MS, description="Delay after sentence speech in milliseconds (150-300ms)")

    @field_validator("delay_ms")
    @classmethod
    def validate_delay(cls, v: int) -> int:
        return max(50, min(1500, int(v)))


class ChapterSoundDesign(BaseModel):
    """Acoustic design specification for a single chapter."""
    chapter_index: int = Field(..., description="1-based chapter index")
    ambient_bed: Optional[AmbientBedConfig] = Field(default=None, description="Continuous ambient background bed")
    foley_cues: List[FoleyCue] = Field(default_factory=list, description="List of punctuation Foley cues")
    mute_windows: List[Tuple[float, float]] = Field(
        default_factory=list,
        description="List of (start_seconds, end_seconds) intervals forced to 0.0 digital silence",
    )
    ambient_overrides: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Optional list of {start_seconds, end_seconds, track, volume_db} replacing ambient bed in a window",
    )


class SoundCatalogManifest(BaseModel):
    """Master manifest indexing all available secondary audio assets."""
    version: str = Field(default="1.0.0", description="Catalog schema version")
    generated_at: str = Field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    sfx_root: str = Field(default="assets/sfx", description="Base directory for sound assets")
    samples: Dict[str, SoundSampleMetadata] = Field(default_factory=dict, description="Map of sample_id to metadata")


# =====================================================================
# Procedural Audio Synthesizer
# =====================================================================

def make_seamless_loop(audio: np.ndarray, crossfade_samples: int) -> np.ndarray:
    """Takes an audio array and crossfades the tail into the head to produce a seamless loop."""
    if len(audio) <= 2 * crossfade_samples or crossfade_samples <= 0:
        return audio

    head = audio[:crossfade_samples].copy()
    tail = audio[-crossfade_samples:].copy()

    fade_in = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, crossfade_samples, dtype=np.float32)))
    fade_out = 1.0 - fade_in

    if audio.ndim == 1:
        looped_head = head * fade_in + tail * fade_out
        return np.concatenate([looped_head, audio[crossfade_samples:-crossfade_samples]])
    else:
        fade_in = fade_in[:, np.newaxis]
        fade_out = fade_out[:, np.newaxis]
        looped_head = head * fade_in + tail * fade_out
        return np.concatenate([looped_head, audio[crossfade_samples:-crossfade_samples]], axis=0)


class ProceduralAudioGenerator:
    """Acoustic synthesizer creating broadcast-quality WAV assets via DSP modeling."""

    @staticmethod
    def _to_stereo(mono_audio: np.ndarray, pan: float = 0.0) -> np.ndarray:
        """Converts mono float array to stereo with optional panning (-1.0 left to +1.0 right)."""
        left_gain = math.cos((pan + 1.0) * math.pi / 4.0)
        right_gain = math.sin((pan + 1.0) * math.pi / 4.0)
        return np.column_stack([mono_audio * left_gain, mono_audio * right_gain]).astype(np.float32)

    # -------------------------------------------------------------
    # Ambient Loops
    # -------------------------------------------------------------
    @classmethod
    def generate_swamp_autumn_rain_loop(cls, duration: float = 12.0, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Monotonous rain falling on tar-paper barracks roof in autumn wetlands."""
        n_samples = int(sr * (duration + 1.5))
        t = np.linspace(0, n_samples / sr, n_samples, endpoint=False, dtype=np.float32)

        # 1. Base steady rain wash: pink noise lowpassed at 2400 Hz
        white = np.random.normal(0, 0.15, n_samples).astype(np.float32)
        sos_lp = signal.butter(3, 2400, btype="lowpass", fs=sr, output="sos")
        base_rain = signal.sosfilt(sos_lp, white)

        # 2. Individual roof drops: Poisson process
        num_drops = int(140 * duration)
        drop_indices = np.random.randint(0, n_samples - int(sr * 0.03), size=num_drops)
        drops_l = np.zeros(n_samples, dtype=np.float32)
        drops_r = np.zeros(n_samples, dtype=np.float32)

        drop_len = int(sr * 0.018)  # 18ms droplet impact
        dt = np.linspace(0, 0.018, drop_len, endpoint=False, dtype=np.float32)

        for idx in drop_indices:
            freq = np.random.uniform(1400.0, 3200.0)
            pan = np.random.uniform(-0.8, 0.8)
            decay = np.exp(-dt * np.random.uniform(180.0, 350.0))
            drop_wave = np.sin(2 * np.pi * freq * dt) * decay * np.random.uniform(0.1, 0.35)
            drops_l[idx : idx + drop_len] += drop_wave * math.cos((pan + 1) * math.pi / 4)
            drops_r[idx : idx + drop_len] += drop_wave * math.sin((pan + 1) * math.pi / 4)

        # 3. Distant low rumble
        rumble = 0.04 * np.sin(2 * np.pi * 58.0 * t) + 0.03 * np.sin(2 * np.pi * 84.0 * t)
        rumble = signal.sosfilt(signal.butter(2, 100, "low", fs=sr, output="sos"), rumble)

        left = base_rain + drops_l + rumble
        right = base_rain * 0.95 + drops_r + rumble * 1.05
        stereo = np.column_stack([left, right]).astype(np.float32)

        # Trim and crossfade to exact loop
        crossfade = int(sr * 1.5)
        raw_loop = stereo[: int(sr * duration) + crossfade]
        looped = make_seamless_loop(raw_loop, crossfade)
        return looped[: int(sr * duration)]

    @classmethod
    def generate_freezing_wind_reeds_loop(cls, duration: float = 12.0, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Gusty polar/taiga wind whistling through dry reeds and sedge grass."""
        n_samples = int(sr * (duration + 1.5))
        t = np.linspace(0, n_samples / sr, n_samples, endpoint=False, dtype=np.float32)

        white = np.random.normal(0, 0.25, n_samples).astype(np.float32)

        # Sweeping resonant bandpass whistling
        sos_whistle = signal.butter(4, [320, 850], btype="bandpass", fs=sr, output="sos")
        whistle = signal.sosfilt(sos_whistle, white)

        # Low turbulent buffeting
        sos_low = signal.butter(3, 180, btype="lowpass", fs=sr, output="sos")
        buffet = signal.sosfilt(sos_low, white) * 1.6

        # Slow gust modulation LFO
        lfo_l = 0.5 + 0.4 * np.sin(2 * np.pi * 0.12 * t) + 0.2 * np.sin(2 * np.pi * 0.27 * t + 0.4)
        lfo_r = 0.5 + 0.4 * np.sin(2 * np.pi * 0.12 * t + 0.7) + 0.2 * np.sin(2 * np.pi * 0.22 * t)

        left = (buffet * 0.7 + whistle * 1.1) * lfo_l
        right = (buffet * 0.7 + whistle * 1.1) * lfo_r
        stereo = np.column_stack([left, right]).astype(np.float32)

        crossfade = int(sr * 1.5)
        raw_loop = stereo[: int(sr * duration) + crossfade]
        return make_seamless_loop(raw_loop, crossfade)[: int(sr * duration)]

    @classmethod
    def generate_sub_drone_50hz_hum(cls, duration: float = 12.0, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Low-frequency 50Hz mains power transformer hum & industrial grounding buzz."""
        n_samples = int(sr * (duration + 1.0))
        t = np.linspace(0, n_samples / sr, n_samples, endpoint=False, dtype=np.float32)

        # 50 Hz fundamental + odd & even harmonics
        drone = (
            0.55 * np.sin(2 * np.pi * 50.0 * t)
            + 0.25 * np.sin(2 * np.pi * 100.0 * t + 0.3)
            + 0.18 * np.sin(2 * np.pi * 150.0 * t + 0.7)
            + 0.09 * np.sin(2 * np.pi * 250.0 * t + 1.2)
            + 0.04 * np.sin(2 * np.pi * 350.0 * t + 1.9)
        )
        # Slow 0.2Hz amplitude breathing
        lfo = 1.0 + 0.06 * np.sin(2 * np.pi * 0.2 * t)
        drone *= lfo

        # Subtle transformer mechanical buzz
        noise = np.random.normal(0, 0.02, n_samples).astype(np.float32)
        sos_buzz = signal.butter(2, [90, 450], btype="bandpass", fs=sr, output="sos")
        buzz = signal.sosfilt(sos_buzz, noise)

        left = (drone * 0.95 + buzz * 0.8).astype(np.float32)
        right = (drone * 1.05 + buzz * 1.1).astype(np.float32)
        stereo = np.column_stack([left, right])

        crossfade = int(sr * 1.0)
        return make_seamless_loop(stereo[: int(sr * duration) + crossfade], crossfade)[: int(sr * duration)]

    @classmethod
    def generate_soviet_archive_room_tone(cls, duration: float = 12.0, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Cold, dead concrete vault room tone with distant HVAC ventilation whisper."""
        n_samples = int(sr * (duration + 1.0))
        t = np.linspace(0, n_samples / sr, n_samples, endpoint=False, dtype=np.float32)

        # Sub-60Hz air cavity resonance
        white = np.random.normal(0, 0.06, n_samples).astype(np.float32)
        sos_lp = signal.butter(2, 90, btype="lowpass", fs=sr, output="sos")
        air = signal.sosfilt(sos_lp, white)

        # Subtle 100Hz fluorescent ballast hum
        ballast = 0.015 * np.sin(2 * np.pi * 100.0 * t)
        # High-frequency tape noise floor
        hiss = np.random.normal(0, 0.008, n_samples).astype(np.float32)

        left = air + ballast + hiss
        right = air * 0.98 + ballast * 1.02 + hiss * 1.04
        stereo = np.column_stack([left, right]).astype(np.float32)

        crossfade = int(sr * 1.0)
        return make_seamless_loop(stereo[: int(sr * duration) + crossfade], crossfade)[: int(sr * duration)]

    @classmethod
    def generate_arctic_blizzard_howl_loop(cls, duration: float = 12.0, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Heavy polar blizzard howling against double glass with fine quartz snow grit."""
        n_samples = int(sr * (duration + 1.5))
        t = np.linspace(0, n_samples / sr, n_samples, endpoint=False, dtype=np.float32)

        white = np.random.normal(0, 0.3, n_samples).astype(np.float32)
        # Low turbulent blizzard roar (60-220 Hz)
        sos_roar = signal.butter(3, [50, 220], btype="bandpass", fs=sr, output="sos")
        roar = signal.sosfilt(sos_roar, white) * 1.8

        # Whistling high harmonics (700-1400 Hz)
        sos_howl = signal.butter(4, [650, 1300], btype="bandpass", fs=sr, output="sos")
        howl = signal.sosfilt(sos_howl, white) * 1.2

        # Rhythmic periodic gusts
        gust = 0.6 + 0.4 * np.sin(2 * np.pi * 0.18 * t) + 0.25 * np.sin(2 * np.pi * 0.35 * t + 1.0)
        grit = np.random.normal(0, 0.03, n_samples).astype(np.float32)
        sos_grit = signal.butter(2, 3500, btype="highpass", fs=sr, output="sos")
        grit = signal.sosfilt(sos_grit, grit) * (gust * 1.2)

        left = (roar + howl * 0.9) * gust + grit
        right = (roar * 0.95 + howl * 1.1) * gust + grit * 0.9
        stereo = np.column_stack([left, right]).astype(np.float32)

        crossfade = int(sr * 1.5)
        return make_seamless_loop(stereo[: int(sr * duration) + crossfade], crossfade)[: int(sr * duration)]

    @classmethod
    def generate_station_diesel_muffled_thump(cls, duration: float = 12.0, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """1500 RPM diesel generator (DGA-12) muffled through thick pine timber wall."""
        n_samples = int(sr * (duration + 1.0))
        t = np.linspace(0, n_samples / sr, n_samples, endpoint=False, dtype=np.float32)

        # 1500 RPM / 60 = 25 Hz fundamental 4-stroke cycle firing rate
        f0 = 25.0
        thump = (
            0.50 * np.sin(2 * np.pi * f0 * t)
            + 0.35 * np.sin(2 * np.pi * (f0 * 2) * t + 0.5)
            + 0.20 * np.sin(2 * np.pi * (f0 * 3) * t + 1.1)
            + 0.10 * np.sin(2 * np.pi * (f0 * 4) * t + 1.8)
        )
        # Lowpass filter muffling
        sos_muffle = signal.butter(3, 140, btype="lowpass", fs=sr, output="sos")
        muffled = signal.sosfilt(sos_muffle, thump).astype(np.float32)

        # Mechanical vibration chatter
        chatter = np.random.normal(0, 0.04, n_samples).astype(np.float32)
        sos_chat = signal.butter(2, [70, 200], btype="bandpass", fs=sr, output="sos")
        chatter = signal.sosfilt(sos_chat, chatter)

        left = muffled + chatter * 0.7
        right = muffled * 0.98 + chatter * 0.8
        stereo = np.column_stack([left, right]).astype(np.float32)

        crossfade = int(sr * 1.0)
        return make_seamless_loop(stereo[: int(sr * duration) + crossfade], crossfade)[: int(sr * duration)]

    @classmethod
    def generate_sub_ice_creak_drone(cls, duration: float = 12.0, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Deep, ominous sub-ice groaning and thermal contraction stress of thick lake ice."""
        n_samples = int(sr * (duration + 1.5))
        t = np.linspace(0, n_samples / sr, n_samples, endpoint=False, dtype=np.float32)

        # Beating low frequencies creating eerie 2.5Hz throbbing
        drone1 = 0.40 * np.sin(2 * np.pi * 42.0 * t)
        drone2 = 0.35 * np.sin(2 * np.pi * 44.5 * t)
        drone3 = 0.20 * np.sin(2 * np.pi * 78.0 * t)

        # Resonant friction sweep
        mod = 0.5 * (1.0 + np.sin(2 * np.pi * 0.15 * t))
        noise = np.random.normal(0, 0.08, n_samples).astype(np.float32)
        sos_ice = signal.butter(3, [60, 220], btype="bandpass", fs=sr, output="sos")
        ice_friction = signal.sosfilt(sos_ice, noise) * mod

        left = (drone1 + drone2 + drone3 * 0.9 + ice_friction).astype(np.float32)
        right = (drone1 * 0.95 + drone2 * 1.05 + drone3 * 1.1 + ice_friction * 1.1).astype(np.float32)
        stereo = np.column_stack([left, right])

        crossfade = int(sr * 1.5)
        return make_seamless_loop(stereo[: int(sr * duration) + crossfade], crossfade)[: int(sr * duration)]

    @classmethod
    def generate_night_highway_distant_rumble(cls, duration: float = 12.0, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Distant late-night asphalt highway rumble with intermittent Doppler vehicle wash."""
        n_samples = int(sr * (duration + 1.5))
        t = np.linspace(0, n_samples / sr, n_samples, endpoint=False, dtype=np.float32)

        white = np.random.normal(0, 0.18, n_samples).astype(np.float32)
        sos_asphalt = signal.butter(3, [45, 160], btype="bandpass", fs=sr, output="sos")
        asphalt = signal.sosfilt(sos_asphalt, white)

        # Distant Doppler tire wash swell every ~7 seconds
        doppler_env = 0.4 + 0.6 * np.exp(-((t % 7.5 - 3.75) ** 2) / 1.8)
        left = asphalt * doppler_env
        right = asphalt * np.roll(doppler_env, int(sr * 0.25))
        stereo = np.column_stack([left, right]).astype(np.float32)

        crossfade = int(sr * 1.5)
        return make_seamless_loop(stereo[: int(sr * duration) + crossfade], crossfade)[: int(sr * duration)]

    # -------------------------------------------------------------
    # Foley Cues
    # -------------------------------------------------------------
    @classmethod
    def generate_creak_floorboard_heavy(cls, duration: float = 1.2, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Heavy Siberian larch floorboard creak over inspection hatch (stick-slip friction)."""
        n_samples = int(sr * duration)
        out = np.zeros(n_samples, dtype=np.float32)

        # 7 rapid micro-creaks packed across 0.75s
        offsets = [0.05, 0.14, 0.22, 0.31, 0.44, 0.58, 0.72]
        chirp_lens = [0.08, 0.07, 0.09, 0.06, 0.08, 0.07, 0.06]

        for off_s, c_len in zip(offsets, chirp_lens):
            s_idx = int(off_s * sr)
            n_c = int(c_len * sr)
            if s_idx + n_c > n_samples:
                continue
            tc = np.linspace(0, c_len, n_c, endpoint=False, dtype=np.float32)
            # Downward wood resonant chirp
            f_start = np.random.uniform(520.0, 780.0)
            f_end = f_start * 0.65
            f_inst = np.linspace(f_start, f_end, n_c, dtype=np.float32)
            phase = 2 * np.pi * np.cumsum(f_inst) / sr
            # Wood body formants (340Hz + 890Hz)
            body = 0.5 * np.sin(2 * np.pi * 340.0 * tc) + 0.3 * np.sin(2 * np.pi * 890.0 * tc)
            env = np.sin(np.pi * tc / c_len) ** 1.5
            out[s_idx : s_idx + n_c] += (np.sin(phase) + body) * env * np.random.uniform(0.35, 0.6)

        # Overall envelope
        decay = np.exp(-np.linspace(0, 1.2, n_samples) * 3.5).astype(np.float32)
        out *= decay
        return cls._to_stereo(out, pan=0.1)

    @classmethod
    def generate_radio_tangent_click(cls, duration: float = 0.35, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Angara-1 radio tangent PTT mic click & squelch burst."""
        n_samples = int(sr * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)
        out = np.zeros(n_samples, dtype=np.float32)

        # 1. Switch contact transient (1.5ms shock)
        t_snap = int(sr * 0.003)
        out[:t_snap] = np.sin(2 * np.pi * 1800.0 * t[:t_snap]) * np.linspace(1, 0, t_snap)

        # 2. Squelch burst (35ms bandpass pink noise)
        burst_len = int(sr * 0.045)
        noise = np.random.normal(0, 0.4, burst_len).astype(np.float32)
        sos_sq = signal.butter(3, [700, 3200], btype="bandpass", fs=sr, output="sos")
        burst = signal.sosfilt(sos_sq, noise)
        burst_env = np.exp(-np.linspace(0, 1, burst_len) * 6.0)
        out[int(sr * 0.004) : int(sr * 0.004) + burst_len] += burst * burst_env

        return cls._to_stereo(out, pan=-0.15)

    @classmethod
    def generate_cassette_recorder_click(cls, duration: float = 0.45, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Mechanical clunk of 'Legenda-404' cassette recorder 'Record' key latch."""
        n_samples = int(sr * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)
        out = np.zeros(n_samples, dtype=np.float32)

        # Primary metal button impact (0ms)
        p1_len = int(sr * 0.035)
        t1 = t[:p1_len]
        out[:p1_len] += (
            0.6 * np.sin(2 * np.pi * 480.0 * t1) + 0.4 * np.sin(2 * np.pi * 1100.0 * t1)
        ) * np.exp(-t1 * 120.0)

        # Secondary head carriage engagement latch snap (+50ms)
        latch_offset = int(sr * 0.052)
        latch_len = int(sr * 0.025)
        tl = t[:latch_len]
        out[latch_offset : latch_offset + latch_len] += (
            0.8 * np.sin(2 * np.pi * 2600.0 * tl) + 0.3 * np.sin(2 * np.pi * 5200.0 * tl)
        ) * np.exp(-tl * 250.0)

        # Chassis hollow resonance
        chassis = 0.25 * np.sin(2 * np.pi * 145.0 * t) * np.exp(-t * 18.0)
        out += chassis.astype(np.float32)
        return cls._to_stereo(out, pan=0.05)

    @classmethod
    def generate_ice_cracking_under_boot(cls, duration: float = 1.4, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Brittle surface ice fracture under boot with dispersive acoustic crack propagation."""
        n_samples = int(sr * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)
        out = np.zeros(n_samples, dtype=np.float32)

        # High-frequency crunch snap (<3ms)
        snap_len = int(sr * 0.005)
        out[:snap_len] += np.random.normal(0, 0.8, snap_len) * np.linspace(1, 0, snap_len)

        # Micro-fracture impulse cluster (stress cracks at 20ms, 45ms, 85ms, 130ms)
        for offset_ms, amp in [(0.022, 0.5), (0.048, 0.4), (0.088, 0.35), (0.135, 0.25)]:
            idx = int(sr * offset_ms)
            f_len = int(sr * 0.008)
            out[idx : idx + f_len] += np.random.normal(0, amp, f_len) * np.linspace(1, 0, f_len)

        # Dispersive acoustic propagation wave: pitch drops 3400Hz -> 380Hz
        disp_len = int(sr * 0.45)
        td = t[:disp_len]
        f_disp = 380.0 + 3000.0 * np.exp(-td * 12.0)
        phase = 2 * np.pi * np.cumsum(f_disp) / sr
        out[:disp_len] += (0.45 * np.sin(phase) * np.exp(-td * 7.0)).astype(np.float32)

        # Low ice sheet thump
        out += (0.35 * np.sin(2 * np.pi * 85.0 * t) * np.exp(-t * 9.0)).astype(np.float32)
        return cls._to_stereo(out, pan=0.0)

    @classmethod
    def generate_paper_document_turn(cls, duration: float = 0.85, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Crisp rustling of thick GOST archival paper document in quiet chamber."""
        n_samples = int(sr * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)

        white = np.random.normal(0, 0.4, n_samples).astype(np.float32)
        sos_paper = signal.butter(3, [1200, 5800], btype="bandpass", fs=sr, output="sos")
        paper = signal.sosfilt(sos_paper, white)

        # 3 overlapping flutter friction envelopes
        env1 = np.exp(-((t - 0.15) ** 2) / 0.006)
        env2 = 0.8 * np.exp(-((t - 0.32) ** 2) / 0.008)
        env3 = 0.5 * np.exp(-((t - 0.50) ** 2) / 0.012)
        env = env1 + env2 + env3

        out = (paper * env * 0.8).astype(np.float32)
        return cls._to_stereo(out, pan=-0.2)

    @classmethod
    def generate_geiger_click_cluster(cls, duration: float = 1.5, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Radioactive ionization click cluster from RRP / DP-5V radiometer."""
        n_samples = int(sr * duration)
        out = np.zeros(n_samples, dtype=np.float32)

        # 16 sharp Geiger pulses
        click_times = np.random.uniform(0.05, 1.40, size=16)
        click_len = int(sr * 0.002)  # 2ms pulse
        tc = np.linspace(0, 0.002, click_len, endpoint=False, dtype=np.float32)

        for ct in click_times:
            idx = int(ct * sr)
            if idx + click_len >= n_samples:
                continue
            # 3.8 kHz single-cycle sharp ionization spike + ring
            spike = np.sin(2 * np.pi * 3800.0 * tc) * np.exp(-tc * 1500.0)
            out[idx : idx + click_len] += spike * np.random.uniform(0.6, 0.9)

        return cls._to_stereo(out, pan=0.25)

    @classmethod
    def generate_metal_door_heavy_latch(cls, duration: float = 1.8, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Heavy airtight blast shelter hatch slam & steel latch lock."""
        n_samples = int(sr * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)
        out = np.zeros(n_samples, dtype=np.float32)

        # 1. Door seal massive low impact (t=0)
        sub_thud = 0.8 * np.sin(2 * np.pi * 52.0 * t) * np.exp(-t * 6.0)

        # 2. Steel modes ringing (440Hz, 1020Hz, 2350Hz)
        clang = (
            0.50 * np.sin(2 * np.pi * 440.0 * t)
            + 0.35 * np.sin(2 * np.pi * 1020.0 * t)
            + 0.20 * np.sin(2 * np.pi * 2350.0 * t)
        ) * np.exp(-t * 9.0)

        # 3. Latch dog bolt engagement (+80ms)
        latch_idx = int(sr * 0.08)
        tl = t[latch_idx:]
        latch = 0.6 * np.sin(2 * np.pi * 1850.0 * tl) * np.exp(-tl * 45.0)
        out[latch_idx:] += latch

        out += (sub_thud + clang).astype(np.float32)
        return cls._to_stereo(out, pan=0.0)

    @classmethod
    def generate_barograph_drum_clockwork_tick(cls, duration: float = 1.0, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Dry mechanical escapement tick of M-22 barograph clockwork drum."""
        n_samples = int(sr * duration)
        out = np.zeros(n_samples, dtype=np.float32)

        # Two ticks ("tic-tac") at 0.1s and 0.6s
        for t_off, freq in [(0.1, 3200.0), (0.6, 2900.0)]:
            idx = int(t_off * sr)
            t_len = int(sr * 0.015)
            tt = np.linspace(0, 0.015, t_len, endpoint=False, dtype=np.float32)
            tick = np.sin(2 * np.pi * freq * tt) * np.exp(-tt * 400.0)
            out[idx : idx + t_len] += tick * 0.7

        return cls._to_stereo(out, pan=-0.3)

    @classmethod
    def generate_heavy_parka_frost_crunch(cls, duration: float = 1.2, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Frozen canvas polar parka swish and micro-crystal frost crunch."""
        n_samples = int(sr * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)

        white = np.random.normal(0, 0.35, n_samples).astype(np.float32)
        sos_swish = signal.butter(3, [1600, 6800], btype="bandpass", fs=sr, output="sos")
        swish = signal.sosfilt(sos_swish, white)

        # Double arm movement friction
        env1 = np.exp(-((t - 0.25) ** 2) / 0.015)
        env2 = 0.8 * np.exp(-((t - 0.65) ** 2) / 0.018)
        out = (swish * (env1 + env2) * 0.75).astype(np.float32)
        return cls._to_stereo(out, pan=0.1)

    @classmethod
    def generate_morse_code_faint_cw(cls, duration: float = 2.5, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Faint CW Morse code telemetry beeps through shortwave ether ('СЕВЕР': ... . ...- . .-.)."""
        n_samples = int(sr * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)
        out = np.zeros(n_samples, dtype=np.float32)

        # Morse timing: dot=60ms, dash=180ms
        pattern = [
            ("dot", 0.1), ("dot", 0.2), ("dot", 0.3),  # С (...)
            ("dot", 0.55),                             # Е (.)
            ("dot", 0.8), ("dot", 0.9), ("dot", 1.0), ("dash", 1.15), # В (...-)
            ("dot", 1.55),                             # Е (.)
            ("dot", 1.8), ("dash", 1.95), ("dot", 2.25) # Р (.-.)
        ]

        f_tone = 820.0  # 820 Hz CW audio carrier
        for symbol, start_t in pattern:
            dur = 0.055 if symbol == "dot" else 0.160
            idx = int(start_t * sr)
            n_sym = int(dur * sr)
            if idx + n_sym > n_samples:
                continue
            ts = np.linspace(0, dur, n_sym, endpoint=False, dtype=np.float32)
            # Soft envelope to prevent keying clicks
            fade_len = int(sr * 0.005)
            env = np.ones(n_sym, dtype=np.float32)
            env[:fade_len] = np.linspace(0, 1, fade_len)
            env[-fade_len:] = np.linspace(1, 0, fade_len)
            out[idx : idx + n_sym] += np.sin(2 * np.pi * f_tone * ts) * env * 0.45

        # Atmospheric background whisper
        noise = np.random.normal(0, 0.015, n_samples).astype(np.float32)
        out += noise
        return cls._to_stereo(out, pan=0.35)

    # -------------------------------------------------------------
    # Subterranean Cues
    # -------------------------------------------------------------
    @classmethod
    def generate_hydro_impact_sub_pulse(cls, duration: float = 3.2, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """28 Hz sub-bass metallic impulse from deep borehole or flooded drainage shaft."""
        n_samples = int(sr * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)

        # Pitch sweep starting at 42 Hz and settling rapidly onto 28 Hz
        f_inst = 28.0 + 14.0 * np.exp(-t * 4.0)
        phase = 2 * np.pi * np.cumsum(f_inst) / sr
        sub_body = 0.85 * np.sin(phase) * np.exp(-t * 0.85)

        # Transient metallic shockwave at t=0
        transient = (
            0.50 * np.sin(2 * np.pi * 88.0 * t)
            + 0.30 * np.sin(2 * np.pi * 230.0 * t)
            + 0.15 * np.sin(2 * np.pi * 640.0 * t)
        ) * np.exp(-t * 28.0)

        out = (sub_body + transient).astype(np.float32)
        return cls._to_stereo(out, pan=0.0)

    @classmethod
    def generate_deep_borehole_resonance(cls, duration: float = 4.0, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Cavernous pipe acoustic resonance from 1000m exploratory borehole."""
        n_samples = int(sr * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)

        # Fundamental deep standing waves (34 Hz, 68 Hz, 102 Hz)
        cavity = (
            0.60 * np.sin(2 * np.pi * 34.0 * t)
            + 0.30 * np.sin(2 * np.pi * 68.0 * t)
            + 0.18 * np.sin(2 * np.pi * 102.0 * t)
        ) * np.exp(-t * 0.6)

        # Infrasonic breathing modulation
        noise = np.random.normal(0, 0.05, n_samples).astype(np.float32)
        sos_lp = signal.butter(2, 80, btype="lowpass", fs=sr, output="sos")
        air = signal.sosfilt(sos_lp, noise)

        out = (cavity + air).astype(np.float32)
        return cls._to_stereo(out, pan=-0.1)

    @classmethod
    def generate_seismic_sub_rumble(cls, duration: float = 4.5, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Low-frequency 16-45 Hz tectonic subterranean shudder and pressure swell."""
        n_samples = int(sr * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)

        white = np.random.normal(0, 0.5, n_samples).astype(np.float32)
        sos_seismic = signal.butter(3, [16, 45], btype="bandpass", fs=sr, output="sos")
        seismic = signal.sosfilt(sos_seismic, white)

        # Swelling envelope peaking at 2.0s
        env = np.exp(-((t - 2.0) ** 2) / 1.5).astype(np.float32)
        out = (seismic * env * 1.5).astype(np.float32)
        return cls._to_stereo(out, pan=0.0)

    # -------------------------------------------------------------
    # Radio FX
    # -------------------------------------------------------------
    @classmethod
    def generate_radio_static_loop(cls, duration: float = 10.0, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Atmospheric shortwave radio receiver noise with drifting heterodyne tone whistles."""
        n_samples = int(sr * (duration + 1.0))
        t = np.linspace(0, n_samples / sr, n_samples, endpoint=False, dtype=np.float32)

        # HF radio noise
        white = np.random.normal(0, 0.2, n_samples).astype(np.float32)
        sos_rf = signal.butter(3, [300, 3600], btype="bandpass", fs=sr, output="sos")
        static = signal.sosfilt(sos_rf, white)

        # Drifting heterodyne whistle carrier
        f_drift = 1200.0 + 150.0 * np.sin(2 * np.pi * 0.15 * t)
        phase = 2 * np.pi * np.cumsum(f_drift) / sr
        whistle = 0.04 * np.sin(phase)

        left = static + whistle
        right = static * 0.96 + whistle * 1.04
        stereo = np.column_stack([left, right]).astype(np.float32)

        crossfade = int(sr * 1.0)
        return make_seamless_loop(stereo[: int(sr * duration) + crossfade], crossfade)[: int(sr * duration)]

    @classmethod
    def generate_radio_squelch_burst(cls, duration: float = 0.35, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Tactical radio squelch closing burst tail."""
        n_samples = int(sr * duration)
        burst_len = int(sr * 0.08)  # 80ms squelch
        out = np.zeros(n_samples, dtype=np.float32)

        white = np.random.normal(0, 0.5, burst_len).astype(np.float32)
        sos = signal.butter(3, [400, 3400], btype="bandpass", fs=sr, output="sos")
        burst = signal.sosfilt(sos, white)
        env = np.ones(burst_len, dtype=np.float32)
        fade_out = int(sr * 0.01)
        env[-fade_out:] = np.linspace(1, 0, fade_out)

        out[:burst_len] = burst * env
        return cls._to_stereo(out, pan=0.0)

    @classmethod
    def generate_tape_rewind_burst(cls, duration: float = 1.6, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """High-speed Soviet cassette rewind burst with motor whine and pitched tape flutter."""
        n_samples = int(sr * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)

        # Accelerating then braking capstan/spool motor whine
        motor_freq = 420.0 + 380.0 * np.sin(np.pi * t / max(duration, 1e-3))
        phase = 2.0 * np.pi * np.cumsum(motor_freq) / sr
        motor = 0.22 * np.sin(phase) + 0.09 * np.sin(2.0 * phase)

        # High-speed backwards tape chatter (AM-modulated bandpass noise)
        white = np.random.normal(0, 0.65, n_samples).astype(np.float32)
        sos_bp = signal.butter(3, [900, 4800], btype="bandpass", fs=sr, output="sos")
        chatter = signal.sosfilt(sos_bp, white)
        flutter = 0.5 + 0.5 * np.sin(2.0 * np.pi * 24.0 * t + 1.5 * np.sin(2.0 * np.pi * 5.0 * t))
        chatter *= flutter

        # Mechanical stop clunk near end
        out = motor + 0.55 * chatter
        clunk_idx = int(sr * max(0.0, duration - 0.14))
        clunk_len = min(int(sr * 0.05), n_samples - clunk_idx)
        if clunk_len > 0:
            ct = np.linspace(0, clunk_len / sr, clunk_len, endpoint=False, dtype=np.float32)
            out[clunk_idx : clunk_idx + clunk_len] += 0.7 * np.sin(2 * np.pi * 165.0 * ct) * np.exp(-65.0 * ct)

        env = np.ones(n_samples, dtype=np.float32)
        fade = min(int(sr * 0.04), n_samples // 4)
        if fade > 0:
            env[:fade] = np.linspace(0, 1, fade)
            env[-fade:] = np.linspace(1, 0, fade)
        return cls._to_stereo(out * env, pan=0.0)

    @classmethod
    def generate_sub_riser_sweep(cls, duration: float = 4.5, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Exponential 28 Hz -> 95 Hz pressure swell with filtered air rush."""
        n_samples = int(sr * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)
        norm_t = t / max(duration, 1e-3)

        # Exponential sub-bass sweep 28 Hz -> 95 Hz
        freq = 28.0 * ((95.0 / 28.0) ** norm_t)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        sub = 0.65 * np.sin(phase) + 0.25 * np.sin(2.0 * phase)

        # Filtered tension air swell
        white = np.random.normal(0, 0.4, n_samples).astype(np.float32)
        sos_lp = signal.butter(2, 650, btype="lowpass", fs=sr, output="sos")
        air = signal.sosfilt(sos_lp, white)

        swell_env = (norm_t ** 1.8)
        tail_cut = min(int(sr * 0.04), n_samples // 8)
        if tail_cut > 0:
            swell_env[-tail_cut:] *= np.linspace(1, 0, tail_cut, dtype=np.float32)

        out = (sub + 0.45 * air) * swell_env
        return cls._to_stereo(out, pan=0.0)

    @classmethod
    def generate_film_splice_pop(cls, duration: float = 0.25, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Tight 35mm optical/magnetic splice transient."""
        n_samples = int(sr * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)
        imp = np.zeros(n_samples, dtype=np.float32)
        imp_len = min(int(sr * 0.04), n_samples)
        imp[:imp_len] = np.random.normal(0, 0.85, imp_len).astype(np.float32) * np.exp(-120.0 * t[:imp_len])
        sos_bp = signal.butter(2, [350, 3200], btype="bandpass", fs=sr, output="sos")
        pop = signal.sosfilt(sos_bp, imp) + 0.45 * np.sin(2 * np.pi * 140.0 * t) * np.exp(-85.0 * t)
        return cls._to_stereo(pop, pan=0.0)

    @classmethod
    def generate_crt_power_drop(cls, duration: float = 0.65, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Short descending CRT flyback whine + mechanical power switch clack."""
        n_samples = int(sr * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)
        norm_t = t / max(duration, 1e-3)

        # Mechanical switch clack at t=0
        clack = np.random.normal(0, 0.9, n_samples).astype(np.float32) * np.exp(-140.0 * t)
        sos_clack = signal.butter(2, [400, 4200], btype="bandpass", fs=sr, output="sos")
        clack = signal.sosfilt(sos_clack, clack)

        # Descending flyback whine 4200 Hz -> 320 Hz
        whine_freq = 4200.0 * ((320.0 / 4200.0) ** (norm_t ** 0.7))
        phase = 2.0 * np.pi * np.cumsum(whine_freq) / sr
        whine = 0.35 * np.sin(phase) * np.exp(-4.5 * t)

        out = clack + whine
        return cls._to_stereo(out, pan=0.0)


# =====================================================================
# Acoustic Voice Filters
# =====================================================================

class AcousticFilterEngine:
    """Acoustic DSP filters for voice personas (Radio, Cassette, Handheld Mic, Narrator)."""

    @staticmethod
    def _apply_peaking_eq(
        mono: np.ndarray, sr: int, freq_hz: float, gain_db: float, q: float = 1.0
    ) -> np.ndarray:
        """Applies a 2nd-order RBJ peaking EQ filter to a mono signal."""
        if abs(gain_db) < 0.05 or freq_hz <= 0.0 or freq_hz >= sr * 0.45:
            return mono
        a_amp = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * math.pi * freq_hz / float(sr)
        alpha = math.sin(w0) / (2.0 * max(0.1, q))
        cos_w0 = math.cos(w0)

        b0 = 1.0 + alpha * a_amp
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * a_amp
        a0 = 1.0 + alpha / a_amp
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / a_amp

        b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
        a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
        return signal.lfilter(b, a, mono.astype(np.float64)).astype(np.float32)

    @classmethod
    def _apply_band_saturator(
        cls,
        audio: np.ndarray,
        sr: int,
        band_hz: Tuple[float, float],
        drive: float,
        hiss_amp: float,
        filter_order: int = 3,
        eq_bands: Optional[Tuple[Tuple[float, float, float], ...]] = None,
    ) -> np.ndarray:
        """Shared bandpass + EQ + tanh saturation + noise-floor helper for analog voice mics."""
        if len(audio) == 0:
            return audio

        is_2d = audio.ndim == 2
        mono = np.mean(audio, axis=1) if is_2d else audio.astype(np.float32)

        low_hz, high_hz = band_hz
        nyq = sr * 0.48
        hi_clamped = min(high_hz, nyq)
        lo_clamped = max(20.0, min(low_hz, hi_clamped - 50.0))

        sos = signal.butter(filter_order, [lo_clamped, hi_clamped], btype="bandpass", fs=sr, output="sos")
        filtered = signal.sosfilt(sos, mono).astype(np.float32)

        if eq_bands:
            for freq_hz, gain_db, q in eq_bands:
                filtered = cls._apply_peaking_eq(filtered, sr=sr, freq_hz=freq_hz, gain_db=gain_db, q=q)

        saturated = np.tanh(drive * filtered).astype(np.float32)
        if hiss_amp > 0.0:
            hiss = np.random.normal(0.0, hiss_amp, len(mono)).astype(np.float32)
            mixed = saturated + hiss
        else:
            mixed = saturated

        pk = float(np.max(np.abs(mixed)))
        if pk > 0.98:
            mixed = mixed * (0.98 / pk)

        if is_2d:
            return np.column_stack([mixed, mixed]).astype(np.float32)
        return mixed.astype(np.float32)

    @staticmethod
    def apply_radio_filter(audio: np.ndarray, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Applies tactical Soviet shortwave/VHF radio bandpass (300-3400Hz), 0.90x pacing, & RF saturation."""
        if len(audio) == 0:
            return audio

        is_2d = audio.ndim == 2
        mono = np.mean(audio, axis=1) if is_2d else audio.astype(np.float32)

        # 1. Measured 0.90x pacing stretch for natural radio dispatcher cadence via FFmpeg atempo
        try:
            import subprocess, io
            buf_in = io.BytesIO()
            sf.write(buf_in, mono, sr, format="WAV")
            cmd = ["ffmpeg", "-y", "-f", "wav", "-i", "pipe:0", "-filter:a", "atempo=0.90", "-f", "wav", "pipe:1"]
            res = subprocess.run(cmd, input=buf_in.getvalue(), capture_output=True, check=True)
            stretched, _ = sf.read(io.BytesIO(res.stdout), dtype="float32")
            mono = stretched
        except Exception as exc:
            logger.debug("Radio time stretch fallback (using raw tempo): %s", exc)

        # 2. 4th-order Butterworth bandpass (standard military telephony band)
        sos = signal.butter(4, [300, 3400], btype="bandpass", fs=sr, output="sos")
        filtered = signal.sosfilt(sos, mono)

        # 3. Non-linear diode saturation / limiting
        saturated = np.tanh(1.8 * filtered)

        # 4. Subtle RF noise floor (-34 dB)
        noise = np.random.normal(0, 0.015, len(mono)).astype(np.float32)
        noise_filt = signal.sosfilt(sos, noise)
        mixed = saturated + noise_filt

        # Peak limiter to avoid harsh clipping
        pk = float(np.max(np.abs(mixed)))
        if pk > 0.98:
            mixed = mixed * (0.98 / pk)

        if is_2d:
            return np.column_stack([mixed, mixed]).astype(np.float32)
        return mixed.astype(np.float32)

    @classmethod
    def apply_cassette_tape_filter(
        cls, audio: np.ndarray, sr: int = DEFAULT_SAMPLE_RATE, mode: str = "standard"
    ) -> np.ndarray:
        """Emulates Soviet 'Legenda-404' cassette tape with emotional register physics.

        Modes:
            - 'standard': balanced warm field-log tape (65-7500Hz, gentle saturation).
            - 'weary': close-mic intimate cabin warmth (55-6800Hz, +2 dB low-mid body).
            - 'shock': overdriven ALC/tape compression + upper-mid presence punch.
        """
        profiles = {
            "standard": {
                "band_hz": (65.0, 7500.0),
                "drive": 1.2,
                "hiss_amp": 0.005,
                "eq_bands": None,
            },
            "weary": {
                "band_hz": (55.0, 6800.0),
                "drive": 1.12,
                "hiss_amp": 0.0055,
                "eq_bands": ((160.0, 2.0, 0.9), (3200.0, -1.5, 1.0)),
            },
            "shock": {
                "band_hz": (85.0, 8200.0),
                "drive": 1.75,
                "hiss_amp": 0.0065,
                "eq_bands": ((220.0, 1.5, 1.0), (3100.0, 2.5, 1.1)),
            },
        }
        cfg = profiles.get(mode, profiles["standard"])
        return cls._apply_band_saturator(
            audio=audio,
            sr=sr,
            band_hz=cfg["band_hz"],
            drive=cfg["drive"],
            hiss_amp=cfg["hiss_amp"],
            filter_order=3,
            eq_bands=cfg["eq_bands"],
        )

    @classmethod
    def apply_handheld_mic_filter(cls, audio: np.ndarray, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Emulates Angara-1 handheld dynamic microphone / cabin transmit coloration (180-5200Hz)."""
        return cls._apply_band_saturator(
            audio=audio,
            sr=sr,
            band_hz=(180.0, 5200.0),
            drive=1.45,
            hiss_amp=0.008,
            filter_order=3,
            eq_bands=((1800.0, 3.0, 1.1),),
        )

    @classmethod
    def apply_speaker_filter(cls, audio: np.ndarray, speaker_role: str, sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Routes audio through appropriate filter based on speaker role tag."""
        role = (speaker_role or "narrator").strip().lower()
        if role in ("radio", "dispatcher", "dispatcher_female", "archivist", "station"):
            return cls.apply_radio_filter(audio, sr=sr)
        if role == "character_radio":
            return cls.apply_handheld_mic_filter(audio, sr=sr)
        if role in ("character_shock", "engineer_shock"):
            return cls.apply_cassette_tape_filter(audio, sr=sr, mode="shock")
        if role in ("character_weary", "character_tense", "engineer_weary"):
            return cls.apply_cassette_tape_filter(audio, sr=sr, mode="weary")
        if role in ("character", "character_male", "engineer", "romanov", "witness", "recorder"):
            return cls.apply_cassette_tape_filter(audio, sr=sr, mode="standard")
        return audio


# =====================================================================
# Multi-Track Mixer & Ducking Engine
# =====================================================================

_PRIVATE_CASSETTE_ROLES = {
    "character",
    "character_weary",
    "character_shock",
    "character_male",
    "character_tense",
    "engineer",
    "engineer_weary",
    "engineer_shock",
    "romanov",
    "witness",
    "recorder",
}


def compute_auto_character_foley_events(
    speech_intervals: List[Tuple[float, float]],
    speakers: Optional[List[str]],
    manual_trigger_times: Optional[List[float]] = None,
    cassette_cooldown_s: float = 35.0,
    radio_cooldown_s: float = 6.0,
    proximity_guard_s: float = 1.5,
) -> List[Tuple[str, float, float]]:
    """Computes sparse cooldown-gated mechanical click cues for character log/radio transitions.

    Returns list of (sample_id, trigger_time_seconds, volume_db).
    """
    if not speakers or len(speakers) != len(speech_intervals):
        return []

    manual_times = list(manual_trigger_times or [])
    events: List[Tuple[str, float, float]] = []
    last_cassette_t = -cassette_cooldown_s
    last_radio_t = -radio_cooldown_s
    prev_norm = "narrator"

    for (t_start, _), spk in zip(speech_intervals, speakers):
        spk_norm = (spk or "narrator").strip().lower()

        if spk_norm in _PRIVATE_CASSETTE_ROLES and prev_norm not in _PRIVATE_CASSETTE_ROLES:
            if t_start >= 0.25 and (t_start - last_cassette_t) >= cassette_cooldown_s:
                trig_t = round(max(0.0, t_start - 0.16), 3)
                if all(abs(trig_t - m_t) >= proximity_guard_s for m_t in manual_times):
                    events.append(("foley/cassette_recorder_click.wav", trig_t, -16.0))
                    last_cassette_t = trig_t
        elif spk_norm == "character_radio" and prev_norm != "character_radio":
            if t_start >= 0.20 and (t_start - last_radio_t) >= radio_cooldown_s:
                trig_t = round(max(0.0, t_start - 0.14), 3)
                if all(abs(trig_t - m_t) >= proximity_guard_s for m_t in manual_times):
                    events.append(("foley/radio_tangent_click.wav", trig_t, -15.0))
                    last_radio_t = trig_t

        prev_norm = spk_norm

    return events


class AudioMixer:
    """Pure Python DSP multi-track mixer with sidechain ducking and Foley cue placement."""

    @staticmethod
    def compute_ducking_envelope(
        total_duration: float,
        speech_intervals: List[Tuple[float, float]],
        sr: int = DEFAULT_SAMPLE_RATE,
        volume_rest_db: float = DEFAULT_AMBIENT_VOLUME_DB,
        ducking_depth_db: float = DEFAULT_DUCKING_DEPTH_DB,
        attack_ms: float = 50.0,
        release_ms: float = 300.0,
    ) -> np.ndarray:
        """Computes smooth ducking envelope array for ambient bed matching speech timing."""
        n_samples = int(round(total_duration * sr))
        if n_samples <= 0:
            return np.empty(0, dtype=np.float32)

        vol_rest = 10.0 ** (volume_rest_db / 20.0)
        vol_duck = 10.0 ** ((volume_rest_db + ducking_depth_db) / 20.0)

        # Downsample envelope calculation to 1000 Hz for instant computation
        sr_env = 1000
        n_env = max(1, int(round(total_duration * sr_env)))
        active_env = np.zeros(n_env, dtype=np.float32)

        for start_s, end_s in speech_intervals:
            s_idx = max(0, min(n_env, int(round(start_s * sr_env))))
            e_idx = max(0, min(n_env, int(round(end_s * sr_env))))
            if e_idx > s_idx:
                active_env[s_idx:e_idx] = 1.0

        att_alpha = 1.0 / max(1.0, sr_env * (attack_ms / 1000.0))
        rel_alpha = 1.0 / max(1.0, sr_env * (release_ms / 1000.0))

        env_1k = np.zeros(n_env, dtype=np.float32)
        curr = 0.0
        for i in range(n_env):
            tgt = active_env[i]
            if tgt > curr:
                curr += att_alpha * (tgt - curr)
            else:
                curr += rel_alpha * (tgt - curr)
            env_1k[i] = curr

        # Interpolate envelope back to full sample rate
        x_env = np.linspace(0.0, total_duration, n_env, endpoint=False)
        x_full = np.linspace(0.0, total_duration, n_samples, endpoint=False)
        env_full = np.interp(x_full, x_env, env_1k).astype(np.float32)

        gain = vol_rest * (1.0 - env_full) + vol_duck * env_full
        return gain.astype(np.float32)

    @staticmethod
    def tile_audio_loop(audio: np.ndarray, target_samples: int) -> np.ndarray:
        """Tiles audio smoothly to fill target length."""
        if len(audio) == 0:
            return np.zeros((target_samples, 2), dtype=np.float32)

        audio_2d = audio if audio.ndim == 2 else np.column_stack([audio, audio])
        reps = int(math.ceil(target_samples / len(audio_2d)))
        tiled = np.tile(audio_2d, (reps, 1))
        return tiled[:target_samples].astype(np.float32)

    @classmethod
    def mix_chapter_audio(
        cls,
        speech_audio: np.ndarray,
        speech_sr: int,
        speech_intervals: List[Tuple[float, float]],
        ambient_audio: Optional[np.ndarray] = None,
        ambient_config: Optional[AmbientBedConfig] = None,
        foley_cues: Optional[List[Tuple[float, np.ndarray, float]]] = None,
        target_lufs: float = -14.0,
        mute_windows: Optional[List[Tuple[float, float]]] = None,
        ambient_overrides: Optional[List[Tuple[float, float, np.ndarray, float]]] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Mixes Speech, Ducked Ambient Bed, and Foley cues with EBU R128 mastering.

        Args:
            speech_audio: Main voice narration waveform (1D mono or 2D stereo).
            speech_sr: Sample rate in Hz.
            speech_intervals: List of (start_seconds, end_seconds) for each speech sentence.
            ambient_audio: Loopable ambient bed audio array.
            ambient_config: Ducking & volume config for ambient bed.
            foley_cues: List of (trigger_time_seconds, cue_audio, volume_db).
            target_lufs: Target loudness (-14.0 LUFS).
            mute_windows: Optional list of (start_s, end_s) intervals forced to 0.0 dead silence.
            ambient_overrides: Optional list of (start_s, end_s, audio, volume_db) replacing ambient bed.

        Returns:
            Tuple of (mastered_composite_audio, stems_dict).
        """
        n_samples = len(speech_audio)
        duration_s = float(n_samples) / float(speech_sr)

        # Standardize speech to 2D stereo
        speech_stem = (
            speech_audio
            if speech_audio.ndim == 2
            else np.column_stack([speech_audio, speech_audio])
        ).astype(np.float32)

        # 1. Ambient Bed Stem
        ambient_stem = np.zeros_like(speech_stem)
        cfg = ambient_config or AmbientBedConfig(track="ambient")
        ducking_gain = cls.compute_ducking_envelope(
            total_duration=duration_s,
            speech_intervals=speech_intervals,
            sr=speech_sr,
            volume_rest_db=cfg.volume_db,
            ducking_depth_db=cfg.ducking_depth_db,
        )
        if ambient_audio is not None and len(ambient_audio) > 0:
            tiled_ambient = cls.tile_audio_loop(ambient_audio, n_samples)
            ambient_stem = tiled_ambient * ducking_gain[:, np.newaxis]

            # Apply head/tail chapter fades
            fade_in_len = int(min(len(ambient_stem) // 2, speech_sr * cfg.fade_in_seconds))
            if fade_in_len > 0:
                f_in = np.linspace(0, 1, fade_in_len, dtype=np.float32)[:, np.newaxis]
                ambient_stem[:fade_in_len] *= f_in

            fade_out_len = int(min(len(ambient_stem) // 2, speech_sr * cfg.fade_out_seconds))
            if fade_out_len > 0:
                f_out = np.linspace(1, 0, fade_out_len, dtype=np.float32)[:, np.newaxis]
                ambient_stem[-fade_out_len:] *= f_out

        # Optional per-window ambient overrides (e.g., sub-drone hook tension bed)
        if ambient_overrides:
            for ov_start, ov_end, ov_audio, ov_vol_db in ambient_overrides:
                if ov_audio is None or len(ov_audio) == 0:
                    continue
                i0 = max(0, int(round(ov_start * speech_sr)))
                i1 = min(n_samples, int(round(ov_end * speech_sr)))
                if i1 <= i0:
                    continue
                seg_len = i1 - i0
                tiled_ov = cls.tile_audio_loop(ov_audio, seg_len)
                ov_duck = cls.compute_ducking_envelope(
                    total_duration=duration_s,
                    speech_intervals=speech_intervals,
                    sr=speech_sr,
                    volume_rest_db=ov_vol_db,
                    ducking_depth_db=cfg.ducking_depth_db,
                )[i0:i1]
                ov_seg = tiled_ov * ov_duck[:, np.newaxis]
                fade_len = min(int(speech_sr * 0.15), seg_len // 4)
                if fade_len > 0:
                    ov_seg[:fade_len] *= np.linspace(0, 1, fade_len, dtype=np.float32)[:, np.newaxis]
                    ov_seg[-fade_len:] *= np.linspace(1, 0, fade_len, dtype=np.float32)[:, np.newaxis]
                ambient_stem[i0:i1] = ov_seg

        # 2. Foley Stem
        foley_stem = np.zeros_like(speech_stem)
        if foley_cues:
            for trig_time, cue_audio, vol_db in foley_cues:
                if cue_audio is None or len(cue_audio) == 0:
                    continue
                start_idx = max(0, int(round(trig_time * speech_sr)))
                if start_idx >= n_samples:
                    continue
                cue_2d = cue_audio if cue_audio.ndim == 2 else np.column_stack([cue_audio, cue_audio])
                gain = 10.0 ** (vol_db / 20.0)
                cue_scaled = cue_2d * gain

                end_idx = min(n_samples, start_idx + len(cue_scaled))
                cue_slice = cue_scaled[: end_idx - start_idx]
                foley_stem[start_idx:end_idx] += cue_slice

        # 2b. Silence Gate Windows (e.g. cliffhanger blackout)
        if mute_windows:
            edge = int(round(0.003 * speech_sr))  # 3ms anti-click ramp
            for m_start, m_end in mute_windows:
                i0 = max(0, int(round(m_start * speech_sr)))
                i1 = min(n_samples, int(round(m_end * speech_sr)))
                if i1 <= i0:
                    continue
                for stem in (speech_stem, ambient_stem, foley_stem):
                    if edge > 0 and i0 >= edge:
                        stem[i0 - edge : i0] *= np.linspace(1.0, 0.0, edge, dtype=np.float32)[:, np.newaxis]
                    stem[i0:i1] = 0.0
                    if edge > 0 and i1 + edge <= n_samples:
                        stem[i1 : i1 + edge] *= np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, np.newaxis]

        # 3. Sum All Stems
        composite = speech_stem + ambient_stem + foley_stem

        # 4. EBU R128 Mastering
        try:
            meter = pyln.Meter(speech_sr)
            loudness = meter.integrated_loudness(composite)
            if not (math.isinf(loudness) or math.isnan(loudness) or loudness < -70.0):
                composite = pyln.normalize.loudness(composite, loudness, target_lufs)
        except Exception as exc:
            logger.warning("pyloudnorm mastering failed (%s), using peak normalization", exc)

        # True Peak Ceiling Protection (-1.0 dB True Peak = ~0.891 linear)
        peak = float(np.max(np.abs(composite)))
        peak_ceiling = 10.0 ** (-1.0 / 20.0)
        if peak > peak_ceiling and peak > 0:
            composite = composite * (peak_ceiling / peak)

        stems = {
            "speech": speech_stem,
            "ambient": ambient_stem,
            "foley": foley_stem,
        }
        return composite.astype(np.float32), stems


# =====================================================================
# Master Sound Library Manager
# =====================================================================

class SoundLibrary:
    """Master manager and catalog repository for secondary audio assets."""

    DEFAULT_CATALOG_DEFINITIONS = [
        # Ambient
        {
            "sample_id": "ambient/swamp_autumn_rain_loop.wav",
            "category": SoundCategory.AMBIENT,
            "description": "Continuous monotonous rain falling on tar-paper barracks roof in autumn wetlands.",
            "tags": ["rain", "swamp", "wetlands", "barracks", "autumn", "loop"],
            "base_volume_db": -24.0,
            "loopable": True,
            "generator": "generate_swamp_autumn_rain_loop",
        },
        {
            "sample_id": "ambient/freezing_wind_reeds_loop.wav",
            "category": SoundCategory.AMBIENT,
            "description": "Gusty freezing polar taiga wind whistling through dry reeds and sedge grass.",
            "tags": ["wind", "taiga", "reeds", "cold", "whistling", "loop"],
            "base_volume_db": -24.0,
            "loopable": True,
            "generator": "generate_freezing_wind_reeds_loop",
        },
        {
            "sample_id": "ambient/sub_drone_50hz_hum.wav",
            "category": SoundCategory.AMBIENT,
            "description": "Low-frequency 50Hz mains power transformer hum & industrial grounding buzz.",
            "tags": ["50hz", "hum", "electricity", "transformer", "sub_bass", "loop"],
            "base_volume_db": -24.0,
            "loopable": True,
            "generator": "generate_sub_drone_50hz_hum",
        },
        {
            "sample_id": "ambient/soviet_archive_room_tone.wav",
            "category": SoundCategory.AMBIENT,
            "description": "Cold, dead concrete vault room tone with distant HVAC ventilation whisper.",
            "tags": ["room_tone", "archive", "vault", "concrete", "silent", "loop"],
            "base_volume_db": -26.0,
            "loopable": True,
            "generator": "generate_soviet_archive_room_tone",
        },
        {
            "sample_id": "ambient/arctic_blizzard_howl_loop.wav",
            "category": SoundCategory.AMBIENT,
            "description": "Heavy polar blizzard howling against double glass with fine quartz snow grit.",
            "tags": ["arctic", "blizzard", "howl", "storm", "polar", "loop"],
            "base_volume_db": -23.0,
            "loopable": True,
            "generator": "generate_arctic_blizzard_howl_loop",
        },
        {
            "sample_id": "ambient/station_diesel_muffled_thump.wav",
            "category": SoundCategory.AMBIENT,
            "description": "1500 RPM diesel generator (DGA-12) muffled through thick pine timber wall.",
            "tags": ["diesel", "generator", "engine", "muffled", "station", "loop"],
            "base_volume_db": -25.0,
            "loopable": True,
            "generator": "generate_station_diesel_muffled_thump",
        },
        {
            "sample_id": "ambient/sub_ice_creak_drone.wav",
            "category": SoundCategory.AMBIENT,
            "description": "Deep, ominous sub-ice groaning and thermal contraction stress of thick lake ice.",
            "tags": ["ice", "creak", "sub_bass", "lake", "winter", "loop"],
            "base_volume_db": -24.0,
            "loopable": True,
            "generator": "generate_sub_ice_creak_drone",
        },
        {
            "sample_id": "ambient/night_highway_distant_rumble.wav",
            "category": SoundCategory.AMBIENT,
            "description": "Distant late-night asphalt highway rumble with intermittent Doppler vehicle wash.",
            "tags": ["highway", "road", "asphalt", "rumble", "distant", "loop"],
            "base_volume_db": -25.0,
            "loopable": True,
            "generator": "generate_night_highway_distant_rumble",
        },
        # Foley
        {
            "sample_id": "foley/creak_floorboard_heavy.wav",
            "category": SoundCategory.FOLEY,
            "description": "Heavy Siberian larch floorboard creak over inspection hatch (stick-slip friction).",
            "tags": ["creak", "wood", "floorboard", "footstep", "hatch"],
            "base_volume_db": -12.0,
            "loopable": False,
            "generator": "generate_creak_floorboard_heavy",
        },
        {
            "sample_id": "foley/radio_tangent_click.wav",
            "category": SoundCategory.FOLEY,
            "description": "Angara-1 radio tangent PTT mic click & squelch burst.",
            "tags": ["radio", "tangent", "click", "ptt", "squelch", "angara"],
            "base_volume_db": -10.0,
            "loopable": False,
            "generator": "generate_radio_tangent_click",
        },
        {
            "sample_id": "foley/cassette_recorder_click.wav",
            "category": SoundCategory.FOLEY,
            "description": "Mechanical clunk of 'Legenda-404' cassette recorder 'Record' key latch.",
            "tags": ["cassette", "recorder", "click", "legenda", "button"],
            "base_volume_db": -12.0,
            "loopable": False,
            "generator": "generate_cassette_recorder_click",
        },
        {
            "sample_id": "foley/ice_cracking_under_boot.wav",
            "category": SoundCategory.FOLEY,
            "description": "Brittle surface ice fracture under boot with dispersive acoustic crack propagation.",
            "tags": ["ice", "crack", "boot", "footstep", "frost"],
            "base_volume_db": -11.0,
            "loopable": False,
            "generator": "generate_ice_cracking_under_boot",
        },
        {
            "sample_id": "foley/paper_document_turn.wav",
            "category": SoundCategory.FOLEY,
            "description": "Crisp rustling of thick GOST archival paper document in quiet chamber.",
            "tags": ["paper", "document", "turn", "archive", "page"],
            "base_volume_db": -13.0,
            "loopable": False,
            "generator": "generate_paper_document_turn",
        },
        {
            "sample_id": "foley/geiger_click_cluster.wav",
            "category": SoundCategory.FOLEY,
            "description": "Radioactive ionization click cluster from RRP / DP-5V radiometer.",
            "tags": ["geiger", "radiation", "clicks", "meter", "danger"],
            "base_volume_db": -10.0,
            "loopable": False,
            "generator": "generate_geiger_click_cluster",
        },
        {
            "sample_id": "foley/metal_door_heavy_latch.wav",
            "category": SoundCategory.FOLEY,
            "description": "Heavy airtight blast shelter hatch slam & steel latch lock.",
            "tags": ["door", "metal", "latch", "slam", "bunker", "shelter"],
            "base_volume_db": -11.0,
            "loopable": False,
            "generator": "generate_metal_door_heavy_latch",
        },
        {
            "sample_id": "foley/barograph_drum_clockwork_tick.wav",
            "category": SoundCategory.FOLEY,
            "description": "Dry mechanical escapement tick of M-22 barograph clockwork drum.",
            "tags": ["barograph", "clockwork", "tick", "instrument", "time"],
            "base_volume_db": -13.0,
            "loopable": False,
            "generator": "generate_barograph_drum_clockwork_tick",
        },
        {
            "sample_id": "foley/heavy_parka_frost_crunch.wav",
            "category": SoundCategory.FOLEY,
            "description": "Frozen canvas polar parka swish and micro-crystal frost crunch.",
            "tags": ["parka", "canvas", "frost", "crunch", "movement"],
            "base_volume_db": -14.0,
            "loopable": False,
            "generator": "generate_heavy_parka_frost_crunch",
        },
        {
            "sample_id": "foley/morse_code_faint_cw.wav",
            "category": SoundCategory.FOLEY,
            "description": "Faint CW Morse code telemetry beeps through shortwave ether ('СЕВЕР': ... . ...- . .-.).",
            "tags": ["morse", "cw", "radio", "telemetry", "beeps"],
            "base_volume_db": -14.0,
            "loopable": False,
            "generator": "generate_morse_code_faint_cw",
        },
        # Subterranean
        {
            "sample_id": "subterranean/hydro_impact_sub_pulse.wav",
            "category": SoundCategory.SUBTERRANEAN,
            "description": "28 Hz sub-bass metallic impulse from deep borehole or flooded drainage shaft.",
            "tags": ["hydro", "impact", "sub_bass", "28hz", "borehole", "pulse"],
            "base_volume_db": -8.0,
            "loopable": False,
            "generator": "generate_hydro_impact_sub_pulse",
        },
        {
            "sample_id": "subterranean/deep_borehole_resonance.wav",
            "category": SoundCategory.SUBTERRANEAN,
            "description": "Cavernous pipe acoustic resonance from 1000m exploratory borehole.",
            "tags": ["borehole", "resonance", "subterranean", "pipe", "cavern"],
            "base_volume_db": -12.0,
            "loopable": False,
            "generator": "generate_deep_borehole_resonance",
        },
        {
            "sample_id": "subterranean/seismic_sub_rumble.wav",
            "category": SoundCategory.SUBTERRANEAN,
            "description": "Low-frequency 16-45 Hz tectonic subterranean shudder and pressure swell.",
            "tags": ["seismic", "rumble", "tectonic", "earthquake", "infrasound"],
            "base_volume_db": -9.0,
            "loopable": False,
            "generator": "generate_seismic_sub_rumble",
        },
        # Radio FX
        {
            "sample_id": "radio_fx/radio_static_loop.wav",
            "category": SoundCategory.RADIO_FX,
            "description": "Atmospheric shortwave radio receiver noise with drifting heterodyne tone whistles.",
            "tags": ["radio", "static", "shortwave", "ether", "whistle", "loop"],
            "base_volume_db": -22.0,
            "loopable": True,
            "generator": "generate_radio_static_loop",
        },
        {
            "sample_id": "radio_fx/radio_squelch_burst.wav",
            "category": SoundCategory.RADIO_FX,
            "description": "Tactical radio squelch closing burst tail.",
            "tags": ["radio", "squelch", "burst", "ptt", "noise"],
            "base_volume_db": -10.0,
            "loopable": False,
            "generator": "generate_radio_squelch_burst",
        },
        # Transitions & Hook Stingers
        {
            "sample_id": "transition/tape_rewind_burst.wav",
            "category": SoundCategory.TRANSITION,
            "description": "High-speed Soviet cassette rewind burst with motor whine and tape flutter.",
            "tags": ["transition", "rewind", "tape", "cassette", "hook"],
            "base_volume_db": -10.0,
            "loopable": False,
            "generator": "generate_tape_rewind_burst",
        },
        {
            "sample_id": "transition/sub_riser_sweep.wav",
            "category": SoundCategory.TRANSITION,
            "description": "Exponential 28 Hz to 95 Hz pressure swell and filtered tension riser.",
            "tags": ["transition", "riser", "sub", "tension", "hook"],
            "base_volume_db": -8.0,
            "loopable": False,
            "generator": "generate_sub_riser_sweep",
        },
        {
            "sample_id": "transition/film_splice_pop.wav",
            "category": SoundCategory.TRANSITION,
            "description": "Tight 35mm optical/magnetic splice transient.",
            "tags": ["transition", "splice", "film", "cut", "hook"],
            "base_volume_db": -11.0,
            "loopable": False,
            "generator": "generate_film_splice_pop",
        },
        {
            "sample_id": "transition/crt_power_drop.wav",
            "category": SoundCategory.TRANSITION,
            "description": "Descending CRT flyback whine with mechanical power switch clack.",
            "tags": ["transition", "crt", "power", "blackout", "hook"],
            "base_volume_db": -9.0,
            "loopable": False,
            "generator": "generate_crt_power_drop",
        },
    ]

    def __init__(self, sfx_dir: Optional[Union[str, Path]] = None, auto_init: bool = True):
        self.sfx_dir = Path(sfx_dir or "assets/sfx").resolve()
        self.catalog_file = self.sfx_dir / "catalog.json"
        self._samples: Dict[str, SoundSampleMetadata] = {}

        if auto_init:
            self.ensure_library()

    def ensure_library(self, force_generate: bool = False) -> None:
        """Ensures directories exist, generates missing default samples, and writes catalog."""
        # Create category subdirectories
        for cat in SoundCategory:
            (self.sfx_dir / cat.value).mkdir(parents=True, exist_ok=True)

        # Check or synthesize missing samples
        updated = False
        generator = ProceduralAudioGenerator()

        for defn in self.DEFAULT_CATALOG_DEFINITIONS:
            rel_path = defn["sample_id"]
            abs_path = self.sfx_dir / rel_path
            abs_path.parent.mkdir(parents=True, exist_ok=True)

            if force_generate or not abs_path.exists():
                gen_method_name = defn.get("generator")
                if gen_method_name and hasattr(generator, gen_method_name):
                    logger.info("Synthesizing missing SFX asset: %s", rel_path)
                    synth_func = getattr(generator, gen_method_name)
                    audio_data = synth_func()
                    sf.write(str(abs_path), audio_data, DEFAULT_SAMPLE_RATE, subtype="PCM_16")
                    updated = True

        # Index all samples
        self.scan_and_index()

        if updated or not self.catalog_file.exists():
            self.save_catalog()

    def scan_and_index(self) -> None:
        """Scans disk, probes audio files, and indexes metadata into catalog."""
        self._samples.clear()
        known_defs = {d["sample_id"]: d for d in self.DEFAULT_CATALOG_DEFINITIONS}

        for ext in ("*.wav", "*.mp3", "*.flac", "*.ogg"):
            for audio_file in self.sfx_dir.glob(f"**/{ext}"):
                if audio_file.is_file():
                    rel_id = str(audio_file.relative_to(self.sfx_dir)).replace("\\", "/")
                    parent_dir = audio_file.parent.name
                    category = (
                        SoundCategory(parent_dir)
                        if parent_dir in [c.value for c in SoundCategory]
                        else SoundCategory.FOLEY
                    )

                    try:
                        info = sf.info(str(audio_file))
                        duration = round(float(info.duration), 3)
                        sr = info.samplerate
                        channels = info.channels
                    except Exception as exc:
                        logger.warning("Could not probe audio file %s: %s", audio_file, exc)
                        continue

                    # Merge with known curated definition if available
                    curated = known_defs.get(rel_id, {})
                    description = curated.get(
                        "description", f"{rel_id} sound effect sample."
                    )
                    tags = curated.get("tags", [category.value, audio_file.stem])
                    base_vol = curated.get(
                        "base_volume_db",
                        DEFAULT_AMBIENT_VOLUME_DB if category == SoundCategory.AMBIENT else DEFAULT_FOLEY_VOLUME_DB,
                    )
                    loopable = curated.get("loopable", category == SoundCategory.AMBIENT)

                    meta = SoundSampleMetadata(
                        sample_id=rel_id,
                        category=category,
                        file_path=str(audio_file),
                        duration_seconds=duration,
                        sample_rate=sr,
                        channels=channels,
                        base_volume_db=base_vol,
                        description=description,
                        tags=tags,
                        loopable=loopable,
                    )
                    self._samples[rel_id] = meta

    def save_catalog(self) -> Path:
        """Writes current catalog to assets/sfx/catalog.json."""
        manifest = SoundCatalogManifest(
            sfx_root=str(self.sfx_dir),
            samples=self._samples,
        )
        self.catalog_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.catalog_file, "w", encoding="utf-8") as f:
            json.dump(manifest.model_dump(), f, indent=2, ensure_ascii=False)
        logger.info("Saved Sound Library catalog (%d samples) -> %s", len(self._samples), self.catalog_file)
        return self.catalog_file

    def get_sample(self, sample_id: str) -> SoundSampleMetadata:
        """Retrieves metadata for a specific sample ID."""
        clean_id = sample_id.replace("\\", "/").strip()
        # Strip sfx_dir prefix if passed
        if clean_id.startswith("assets/sfx/"):
            clean_id = clean_id[len("assets/sfx/") :]

        if clean_id in self._samples:
            return self._samples[clean_id]

        # Fuzzy match by stem / name
        for k, v in self._samples.items():
            if Path(k).name == Path(clean_id).name or Path(k).stem == Path(clean_id).stem:
                return v

        raise FileNotFoundError(f"Sound sample not found in library: '{sample_id}'")

    def load_audio(self, sample_id: str, target_sr: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
        """Loads sample audio as float32 numpy array, resampling if necessary."""
        meta = self.get_sample(sample_id)
        path = Path(meta.file_path)
        if not path.is_absolute():
            path = self.sfx_dir / path

        audio, file_sr = sf.read(str(path), dtype="float32")
        if file_sr != target_sr:
            # Resample
            num_target = int(round(len(audio) * target_sr / file_sr))
            if audio.ndim == 1:
                audio = signal.resample(audio, num_target)
            else:
                audio = signal.resample(audio, num_target, axis=0)

        return audio.astype(np.float32)

    def list_samples(
        self,
        category: Optional[Union[SoundCategory, str]] = None,
        tag: Optional[str] = None,
    ) -> List[SoundSampleMetadata]:
        """Filters samples by category or tag."""
        cat_filter = SoundCategory(category) if isinstance(category, str) else category
        results = []
        for meta in self._samples.values():
            if cat_filter and meta.category != cat_filter:
                continue
            if tag and tag.lower() not in [t.lower() for t in meta.tags]:
                continue
            results.append(meta)
        return sorted(results, key=lambda x: x.sample_id)

    def mix_chapter(
        self,
        speech_audio_path: Union[str, Path],
        speech_intervals: List[Tuple[float, float]],
        sound_design: ChapterSoundDesign,
        output_path: Union[str, Path],
        export_stems_dir: Optional[Union[str, Path]] = None,
        speakers: Optional[List[str]] = None,
    ) -> Path:
        """Executes full chapter audio mix with ducked ambient bed and Foley cues."""
        out_file = Path(output_path).resolve()
        out_file.parent.mkdir(parents=True, exist_ok=True)

        speech_data, sr = sf.read(str(speech_audio_path), dtype="float32")

        # Load Ambient Bed
        ambient_data = None
        if sound_design.ambient_bed:
            try:
                ambient_data = self.load_audio(sound_design.ambient_bed.track, target_sr=sr)
            except Exception as exc:
                logger.warning("Failed to load ambient bed '%s': %s", sound_design.ambient_bed.track, exc)

        # Prepare manual Foley cues
        resolved_cues: List[Tuple[float, np.ndarray, float]] = []
        manual_trigger_times: List[float] = []
        for cue in sound_design.foley_cues:
            trigger_time: Optional[float] = None
            if cue.trigger_at_seconds is not None:
                trigger_time = max(0.0, float(cue.trigger_at_seconds))
            elif cue.trigger_after_sentence < len(speech_intervals):
                _, s_end = speech_intervals[cue.trigger_after_sentence]
                trigger_time = s_end + (cue.delay_ms / 1000.0)

            if trigger_time is not None:
                manual_trigger_times.append(trigger_time)
                try:
                    cue_audio = self.load_audio(cue.sample, target_sr=sr)
                    resolved_cues.append((trigger_time, cue_audio, cue.volume_db))
                except Exception as exc:
                    logger.warning("Failed to load Foley cue '%s': %s", cue.sample, exc)

        # Load optional ambient overrides (e.g. hook tension bed)
        resolved_overrides: List[Tuple[float, float, np.ndarray, float]] = []
        for ov in getattr(sound_design, "ambient_overrides", []) or []:
            try:
                ov_track = ov.get("track")
                if not ov_track:
                    continue
                ov_audio = self.load_audio(ov_track, target_sr=sr)
                resolved_overrides.append((
                    float(ov.get("start_seconds", 0.0)),
                    float(ov.get("end_seconds", 0.0)),
                    ov_audio,
                    float(ov.get("volume_db", -18.0)),
                ))
            except Exception as exc:
                logger.warning("Failed to load ambient override '%s': %s", ov, exc)

        # Sparse cooldown-gated auto-framing for character log/radio transitions
        auto_events = compute_auto_character_foley_events(
            speech_intervals=speech_intervals,
            speakers=speakers,
            manual_trigger_times=manual_trigger_times,
        )
        for sample_id, trig_t, vol_db in auto_events:
            try:
                cue_audio = self.load_audio(sample_id, target_sr=sr)
                resolved_cues.append((trig_t, cue_audio, vol_db))
            except Exception as exc:
                logger.debug("Optional auto-Foley '%s' skipped: %s", sample_id, exc)

        # Run Mixer
        mixed, stems = AudioMixer.mix_chapter_audio(
            speech_audio=speech_data,
            speech_sr=sr,
            speech_intervals=speech_intervals,
            ambient_audio=ambient_data,
            ambient_config=sound_design.ambient_bed,
            foley_cues=resolved_cues,
            mute_windows=getattr(sound_design, "mute_windows", None),
            ambient_overrides=resolved_overrides or None,
        )

        # Write output master audio
        sf.write(str(out_file), mixed, sr, subtype="PCM_16")
        logger.info("Mastered chapter audio with SFX written: %s", out_file)

        # Optional stems export
        if export_stems_dir:
            stems_path = Path(export_stems_dir)
            stems_path.mkdir(parents=True, exist_ok=True)
            for stem_name, stem_audio in stems.items():
                sf.write(str(stems_path / f"stem_{stem_name}.wav"), stem_audio, sr, subtype="PCM_16")

        return out_file


# =====================================================================
# CLI Entry Point
# =====================================================================

def main():
    """Command-line interface for the Sound Library."""
    parser = argparse.ArgumentParser(description="Secondary Audio & Foley Sound Library Manager")
    parser.add_argument("--sfx-dir", type=str, default="assets/sfx", help="Directory for SFX assets")
    parser.add_argument("--generate-all", action="store_true", help="Generate all default procedural assets")
    parser.add_argument("--list", action="store_true", help="List all indexed sound samples")
    parser.add_argument("--category", type=str, default=None, choices=[c.value for c in SoundCategory], help="Filter list by category")
    parser.add_argument("--info", type=str, default=None, help="Get detailed metadata for a sample ID")
    parser.add_argument("--test-mix", type=str, default=None, help="Generate a test chapter audio mix to specified WAV path")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    lib = SoundLibrary(sfx_dir=args.sfx_dir, auto_init=False)

    if args.generate_all:
        logger.info("Synthesizing and initializing all secondary audio assets in %s...", args.sfx_dir)
        lib.ensure_library(force_generate=True)
        print(f"✅ Successfully generated and indexed {len(lib._samples)} audio assets in '{args.sfx_dir}'.")
        return

    # Normal init
    lib.ensure_library(force_generate=False)

    if args.list:
        samples = lib.list_samples(category=args.category)
        print(f"\n📂 SFX Library Catalog ({len(samples)} samples in '{args.sfx_dir}'):")
        print("-" * 80)
        print(f"{'Sample ID':<44} | {'Cat':<12} | {'Dur':<6} | {'Vol':<6} | {'Loop'}")
        print("-" * 80)
        for s in samples:
            loop_str = "Yes" if s.loopable else "No"
            print(f"{s.sample_id:<44} | {s.category.value:<12} | {s.duration_seconds:<6.2f}s | {s.base_volume_db:<6.1f}dB | {loop_str}")
        print("-" * 80)
        return

    if args.info:
        try:
            info = lib.get_sample(args.info)
            print(f"\n🎧 Sample Details: {info.sample_id}")
            print(json.dumps(info.model_dump(), indent=2))
        except FileNotFoundError as exc:
            print(f"❌ Error: {exc}")
        return

    if args.test_mix:
        out_wav = Path(args.test_mix)
        logger.info("Generating test speech and chapter mix -> %s", out_wav)
        sr = DEFAULT_SAMPLE_RATE
        dur = 8.0
        t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

        # Mock speech with sentence pauses
        speech = np.zeros(int(sr * dur), dtype=np.float32)
        # Sentence 0: 0.5s to 3.0s
        speech[int(sr * 0.5) : int(sr * 3.0)] = 0.5 * np.sin(2 * np.pi * 180.0 * t[int(sr * 0.5) : int(sr * 3.0)])
        # Sentence 1: 4.5s to 7.0s
        speech[int(sr * 4.5) : int(sr * 7.0)] = 0.5 * np.sin(2 * np.pi * 220.0 * t[int(sr * 4.5) : int(sr * 7.0)])

        temp_speech = out_wav.parent / "temp_speech.wav"
        temp_speech.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(temp_speech), speech, sr, subtype="PCM_16")

        design = ChapterSoundDesign(
            chapter_index=1,
            ambient_bed=AmbientBedConfig(
                track="ambient/swamp_autumn_rain_loop.wav",
                volume_db=-24.0,
                ducking_depth_db=-6.0,
            ),
            foley_cues=[
                FoleyCue(
                    cue_id="cue_01",
                    trigger_after_sentence=0,
                    sample="foley/cassette_recorder_click.wav",
                    volume_db=-10.0,
                    delay_ms=200,
                )
            ],
        )

        lib.mix_chapter(
            speech_audio_path=temp_speech,
            speech_intervals=[(0.5, 3.0), (4.5, 7.0)],
            sound_design=design,
            output_path=out_wav,
        )
        if temp_speech.exists():
            temp_speech.unlink()
        print(f"✅ Test mix successfully exported to {out_wav}")
        return

    print("Use --generate-all to populate assets, --list to view, or --help for options.")


if __name__ == "__main__":
    main()
