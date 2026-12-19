"""Voice Engine & Audio Mastering for Qwen-TTS with EBU R128 Loudness Normalization.

Features:
- Qwen-TTS Gradio Client integration with automatic retry & exponential backoff
- Anti-click edge conditioning using 10ms cosine fade windowing
- EBU R128 audio mastering (-14.0 LUFS, -1.0 dB True Peak)
- Deterministic per-sentence duration metadata tracking and clip concatenation
- Seamless mock/offline mode for testing and environments without active GPU TTS servers
"""

import hashlib
import io
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pyloudnorm as pyln
import requests
import soundfile as sf
from pydantic import BaseModel, Field, field_validator

from src.config_loader import AppSettings, load_settings
from src.drafter import ChapterScript, ScriptSentence
from src.sound_library import AcousticFilterEngine, ChapterSoundDesign, SoundLibrary

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_RATE = 48000


class ClipMetadata(BaseModel):
    """Metadata for an individual synthesized sentence audio clip."""

    sentence_index: int = Field(..., description="0-based sentence index")
    duration_seconds: float = Field(..., description="Exact duration of speech clip in seconds")
    pause_after_seconds: float = Field(default=0.4, description="Silence pause appended after clip")
    audio_path: str = Field(..., description="Filesystem path to individual clip WAV")
    sample_rate: int = Field(default=DEFAULT_SAMPLE_RATE, description="Audio sample rate in Hz")

    @field_validator("duration_seconds", "pause_after_seconds")
    @classmethod
    def validate_positive(cls, v: float) -> float:
        if v < 0:
            raise ValueError("Duration values must be non-negative")
        return round(float(v), 3)


class ChapterAudioManifest(BaseModel):
    """Manifest summarizing mastered audio and all clip durations for a chapter."""

    chapter_index: int = Field(..., description="1-based chapter index")
    audio_file: str = Field(..., description="Path to mastered chapter audio WAV file")
    total_duration: float = Field(..., description="Total chapter audio duration including pauses")
    sample_rate: int = Field(default=DEFAULT_SAMPLE_RATE, description="Master audio sample rate in Hz")
    target_lufs: float = Field(default=-14.0, description="Target LUFS loudness")
    clips: List[ClipMetadata] = Field(default_factory=list, description="List of per-clip metadata")


def apply_tempo(
    audio_data: np.ndarray, sr: int = DEFAULT_SAMPLE_RATE, tempo: float = 1.0
) -> np.ndarray:
    """Applies pitch-preserved FFmpeg atempo scaling when tempo != 1.0."""
    if audio_data is None or len(audio_data) == 0 or abs(tempo - 1.0) < 1e-3:
        return audio_data
    try:
        import subprocess

        buf = io.BytesIO()
        sf.write(buf, np.asarray(audio_data, dtype=np.float32), sr, format="WAV")
        res = subprocess.run(
            ["ffmpeg", "-y", "-f", "wav", "-i", "pipe:0", "-filter:a", f"atempo={tempo:.3f}", "-f", "wav", "pipe:1"],
            input=buf.getvalue(),
            capture_output=True,
            check=True,
        )
        stretched, _ = sf.read(io.BytesIO(res.stdout), dtype="float32")
        return stretched.astype(np.float32)
    except Exception as exc:
        logger.debug("Tempo stretch %.2f fallback (using raw tempo): %s", tempo, exc)
        return audio_data


def trim_edge_silence(
    audio_data: np.ndarray,
    sr: int = DEFAULT_SAMPLE_RATE,
    threshold_db: float = -42.0,
    pad_ms: int = 35,
) -> np.ndarray:
    """Trims dead leading/trailing silence hallucinated by TTS while keeping a short pad."""
    if audio_data is None or len(audio_data) == 0:
        return audio_data

    audio = np.asarray(audio_data, dtype=np.float32)
    mono = np.mean(np.abs(audio), axis=1) if audio.ndim == 2 else np.abs(audio)
    peak = float(np.max(mono))
    if peak <= 0.0:
        return audio

    thresh = min(10.0 ** (threshold_db / 20.0), peak * 0.05)
    active = np.where(mono >= thresh)[0]
    if len(active) == 0:
        return audio

    pad_samples = int(sr * (pad_ms / 1000.0))
    start_idx = max(0, int(active[0]) - pad_samples)
    end_idx = min(len(audio), int(active[-1]) + 1 + pad_samples)
    if end_idx <= start_idx:
        return audio
    return audio[start_idx:end_idx].copy()


def apply_edge_fades(
    audio_data: np.ndarray, sr: int = DEFAULT_SAMPLE_RATE, fade_ms: int = 10
) -> np.ndarray:
    """Applies smooth cosine fade-in and fade-out to eliminate zero-crossing pops/clicks.

    Args:
        audio_data: 1D (mono) or 2D (samples, channels) numpy float array.
        sr: Audio sample rate in Hz.
        fade_ms: Duration of fade in milliseconds (default: 10ms).

    Returns:
        Conditioned numpy array with fades applied.
    """
    if audio_data is None or len(audio_data) == 0:
        return audio_data

    audio = audio_data.copy().astype(np.float32)
    fade_samples = int(sr * (fade_ms / 1000.0))

    if len(audio) < 2 * fade_samples or fade_samples <= 0:
        return audio

    fade_in = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, fade_samples, dtype=np.float32)))
    fade_out = 0.5 * (1.0 - np.cos(np.linspace(np.pi, 0, fade_samples, dtype=np.float32)))

    if audio.ndim == 1:
        audio[:fade_samples] *= fade_in
        audio[-fade_samples:] *= fade_out
    else:
        audio[:fade_samples, :] *= fade_in[:, np.newaxis]
        audio[-fade_samples:, :] *= fade_out[:, np.newaxis]

    return audio


def normalize_loudness(
    audio_data: np.ndarray,
    sr: int = DEFAULT_SAMPLE_RATE,
    target_lufs: float = -14.0,
    max_peak_db: float = -1.0,
) -> np.ndarray:
    """Master audio to EBU R128 loudness standards (-14.0 LUFS, -1.0 dB True Peak).

    Args:
        audio_data: Float audio array.
        sr: Sample rate in Hz.
        target_lufs: Desired integrated loudness (default -14.0 LUFS for web/video).
        max_peak_db: True peak ceiling in dB (default -1.0 dB).

    Returns:
        Mastered float audio array clamped within peak ceiling.
    """
    if audio_data is None or len(audio_data) == 0:
        return audio_data

    audio = audio_data.copy().astype(np.float32)

    # Convert mono to 2D for pyloudnorm if needed, or keep 1D
    is_1d = audio.ndim == 1
    audio_2d = audio[:, np.newaxis] if is_1d else audio

    try:
        meter = pyln.Meter(sr)
        loudness = meter.integrated_loudness(audio_2d)

        if math.isinf(loudness) or math.isnan(loudness) or loudness < -70.0:
            # Audio is virtually silent, skip LUFS boost to avoid amplifying noise floor
            logger.warning("Audio loudness near silence (%s LUFS), applying peak limiter only", loudness)
            normalized = audio_2d
        else:
            normalized = pyln.normalize.loudness(audio_2d, loudness, target_lufs)
    except Exception as exc:
        logger.warning("pyloudnorm normalization failed (%s), falling back to peak normalization", exc)
        normalized = audio_2d

    # Peak limiting / ceiling protection
    max_peak_linear = 10.0 ** (max_peak_db / 20.0)
    current_peak = float(np.max(np.abs(normalized)))
    if current_peak > max_peak_linear and current_peak > 0:
        normalized = normalized * (max_peak_linear / current_peak)

    result = normalized.squeeze() if is_1d else normalized
    return result.astype(np.float32)


def generate_mock_speech(
    text: str, sr: int = DEFAULT_SAMPLE_RATE, words_per_minute: float = 145.0
) -> np.ndarray:
    """Generates synthetic spoken waveform for testing and offline environments.

    Duration is calibrated to natural speech cadence (~145 wpm) with dynamic harmonic
    formants and edge windowing.
    """
    word_count = max(1, len(text.strip().split()))
    # Natural duration: ~0.41s per word + minimum 1.2s
    duration = max(1.2, (word_count / words_per_minute) * 60.0)
    samples = int(sr * duration)
    t = np.linspace(0, duration, samples, endpoint=False, dtype=np.float32)

    # Rich harmonic base mimicking voice pitch (fundamental ~140Hz + harmonics)
    f0 = 140.0
    waveform = (
        0.40 * np.sin(2 * np.pi * f0 * t)
        + 0.25 * np.sin(2 * np.pi * (2 * f0) * t)
        + 0.15 * np.sin(2 * np.pi * (3 * f0) * t)
        + 0.10 * np.sin(2 * np.pi * (4 * f0) * t)
    )

    # Modulate envelope with natural syllables (cadence ~3.5 syllables/sec)
    syllable_rate = 3.5
    envelope = 0.5 * (1.0 + np.sin(2 * np.pi * syllable_rate * t - np.pi / 2))
    envelope = np.clip(envelope, 0.15, 1.0)
    waveform = (waveform * envelope).astype(np.float32)

    # Apply edge fades
    waveform = apply_edge_fades(waveform, sr=sr, fade_ms=15)
    return waveform


def check_qwen_tts_health(gradio_url: str, timeout: float = 2.5) -> bool:
    """Checks if the Qwen-TTS Gradio endpoint is accessible and responsive."""
    import requests

    if not gradio_url:
        return False
    try:
        url = gradio_url.rstrip("/") + "/info"
        resp = requests.get(url, timeout=timeout)
        return resp.status_code == 200
    except Exception:
        # Also try basic root ping
        try:
            resp = requests.get(gradio_url, timeout=timeout)
            return resp.status_code in (200, 301, 302)
        except Exception:
            return False


SPEAKER_PROSODY_PROFILES: Dict[str, Dict[str, Any]] = {
    "character": {"tempo": 0.95, "tts_params": {}},
    "character_male": {"tempo": 0.95, "tts_params": {}},
    "engineer": {"tempo": 0.95, "tts_params": {}},
    "romanov": {"tempo": 0.95, "tts_params": {}},
    "witness": {"tempo": 0.95, "tts_params": {}},
    "recorder": {"tempo": 0.95, "tts_params": {}},
    "character_weary": {"tempo": 0.92, "tts_params": {"subtalker_temperature": 0.65}},
    "character_tense": {"tempo": 0.92, "tts_params": {"subtalker_temperature": 0.65}},
    "engineer_weary": {"tempo": 0.92, "tts_params": {"subtalker_temperature": 0.65}},
    "character_shock": {
        "tempo": 1.03,
        "tts_params": {"temperature": 0.95, "subtalker_temperature": 0.95},
    },
    "engineer_shock": {
        "tempo": 1.03,
        "tts_params": {"temperature": 0.95, "subtalker_temperature": 0.95},
    },
    "character_radio": {"tempo": 0.97, "tts_params": {}},
    # Radio already applies 0.90x pacing inside AcousticFilterEngine.apply_radio_filter
    "radio": {"tempo": None, "tts_params": {}},
    "dispatcher": {"tempo": None, "tts_params": {}},
    "dispatcher_female": {"tempo": None, "tts_params": {}},
    "archivist": {"tempo": None, "tts_params": {}},
    "station": {"tempo": None, "tts_params": {}},
}


def get_speaker_prosody_profile(
    speaker: Optional[str], settings: AppSettings
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Returns (effective_tempo, tts_sampling_params) for a given speaker register."""
    role = (speaker or "narrator").strip().lower()
    if role in SPEAKER_PROSODY_PROFILES:
        prof = SPEAKER_PROSODY_PROFILES[role]
        return prof["tempo"], dict(prof.get("tts_params", {}))
    return getattr(settings, "tts_tempo", 1.0), {}


def resolve_speaker_voice(
    speaker: Optional[str],
    settings: AppSettings,
    voices_dir: Optional[Path] = None,
) -> Tuple[Path, str]:
    """Resolves speaker role to the appropriate cloned voice sample and transcript with fallback."""
    role = (speaker or "narrator").strip().lower()
    v_dir = Path(voices_dir) if voices_dir is not None else Path("config/voices")

    # Ordered fallback candidates per speaker register
    candidate_map: Dict[str, Tuple[str, ...]] = {
        "narrator": ("narrator",),
        "character": ("engineer",),
        "character_male": ("engineer",),
        "character_radio": ("engineer",),
        "engineer": ("engineer",),
        "romanov": ("engineer",),
        "witness": ("engineer",),
        "recorder": ("engineer",),
        "character_weary": ("engineer_weary", "engineer"),
        "character_tense": ("engineer_weary", "engineer"),
        "engineer_weary": ("engineer_weary", "engineer"),
        "character_shock": ("engineer_shock", "engineer"),
        "engineer_shock": ("engineer_shock", "engineer"),
        "dispatcher": ("dispatcher",),
        "dispatcher_female": ("dispatcher",),
        "archivist": ("dispatcher",),
        "radio": ("dispatcher",),
        "station": ("dispatcher",),
    }
    candidates = candidate_map.get(role, (role,))

    for voice_key in candidates:
        cand_audio = v_dir / f"{voice_key}.wav"
        cand_txt = v_dir / f"{voice_key}.txt"
        if cand_audio.exists():
            transcript = cand_txt.read_text(encoding="utf-8").strip() if cand_txt.exists() else ""
            return cand_audio, transcript

    # Fallback to default reference voice
    ref_audio = settings.ref_voice_audio_path
    ref_text = ""
    if settings.ref_voice_transcript_path.exists():
        ref_text = settings.ref_voice_transcript_path.read_text(encoding="utf-8").strip()
    return ref_audio, ref_text


def compute_clip_cache_key(
    spoken_text: str,
    speaker: str,
    ref_audio_path: Path,
    ref_text: str,
    tempo: Optional[float],
    tts_params: Dict[str, Any],
    fade_ms: int,
    is_mock: bool,
) -> str:
    """Computes a deterministic SHA-256 cache key for a synthesized sentence clip."""
    ref_exists = ref_audio_path is not None and Path(ref_audio_path).exists()
    ref_resolved = str(Path(ref_audio_path).resolve()) if ref_exists else str(ref_audio_path)
    ref_mtime = round(Path(ref_audio_path).stat().st_mtime, 3) if ref_exists else 0.0
    payload = {
        "spoken_text": spoken_text,
        "speaker": speaker,
        "ref_audio": ref_resolved,
        "ref_mtime": ref_mtime,
        "ref_text": ref_text,
        "tempo": round(float(tempo), 4) if tempo is not None else None,
        "tts_params": tts_params,
        "fade_ms": int(fade_ms),
        "mock": bool(is_mock),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class VoiceEngine:
    """Orchestrator for text-to-speech synthesis and chapter audio mastering."""

    def __init__(
        self,
        settings: Optional[AppSettings] = None,
        mock: bool = False,
        allow_mock_fallback: bool = False,
    ):
        self.settings = settings or load_settings()
        self.mock = mock
        self.allow_mock_fallback = allow_mock_fallback
        self._gradio_client = None

    def _get_gradio_client(self):
        """Initializes or retrieves the Gradio client."""
        if self._gradio_client is None:
            from gradio_client import Client

            url = self.settings.qwen_tts_gradio_url
            logger.info("Connecting to Qwen-TTS Gradio endpoint at %s", url)
            self._gradio_client = Client(url)
        return self._gradio_client

    def synthesize_sentence(
        self,
        sentence: ScriptSentence,
        output_path: Path,
        ref_audio_path: Optional[Path] = None,
        ref_transcript: Optional[str] = None,
        max_retries: int = 3,
        use_cache: bool = True,
    ) -> ClipMetadata:
        """Synthesizes an individual sentence clip with anti-click fades and metadata tracking.

        Args:
            sentence: ScriptSentence object with spoken_text and timing guidance.
            output_path: Target .wav output path.
            ref_audio_path: Optional reference voice sample path.
            ref_transcript: Optional reference voice transcript.
            max_retries: Retry attempts on network/synthesis error.
            use_cache: Reuse existing clip when content-hash sidecar matches.

        Returns:
            ClipMetadata containing exact duration and silence gap.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sr = DEFAULT_SAMPLE_RATE
        speaker_role = getattr(sentence, "speaker", "narrator") or "narrator"
        role_norm = speaker_role.strip().lower()

        if ref_audio_path is not None:
            ref_audio = Path(ref_audio_path)
            ref_text = ref_transcript or ""
        else:
            ref_audio, ref_text = resolve_speaker_voice(speaker_role, self.settings)

        effective_tempo, tts_params = get_speaker_prosody_profile(role_norm, self.settings)
        scene_group = getattr(sentence, "scene_group", None) or ""
        if "_hook_" in str(scene_group) and (effective_tempo is None or effective_tempo < 1.04):
            effective_tempo = 1.04
        sidecar_path = output_path.with_suffix(".meta.json")

        # Silent visual-only beats (e.g. hook_blackout / hook_timecard with empty spoken_text)
        if not (sentence.spoken_text or "").strip():
            silent_samples = max(1, int(round(0.01 * sr)))
            sf.write(str(output_path), np.zeros(silent_samples, dtype=np.float32), sr, subtype="PCM_16")
            return ClipMetadata(
                sentence_index=sentence.sentence_index,
                duration_seconds=0.01,
                pause_after_seconds=max(0.0, float(sentence.pause_after_seconds) - 0.01),
                audio_path=str(output_path),
                sample_rate=sr,
            )

        expected_key = compute_clip_cache_key(
            spoken_text=sentence.spoken_text,
            speaker=role_norm,
            ref_audio_path=ref_audio,
            ref_text=ref_text,
            tempo=effective_tempo,
            tts_params=tts_params,
            fade_ms=self.settings.tts_fade_ms,
            is_mock=self.mock,
        )

        if use_cache and output_path.exists() and sidecar_path.exists():
            try:
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                if sidecar.get("cache_key") == expected_key:
                    info = sf.info(str(output_path))
                    return ClipMetadata(
                        sentence_index=sentence.sentence_index,
                        duration_seconds=float(info.duration),
                        pause_after_seconds=sentence.pause_after_seconds,
                        audio_path=str(output_path),
                        sample_rate=int(info.samplerate),
                    )
            except Exception as exc:
                logger.debug("Cache sidecar read skipped for %s: %s", output_path.name, exc)

        if self.mock:
            used_mock = True
            audio_data = generate_mock_speech(sentence.spoken_text, sr=sr)
        elif not check_qwen_tts_health(self.settings.qwen_tts_gradio_url):
            if not self.allow_mock_fallback:
                raise RuntimeError(
                    f"Qwen-TTS server at {self.settings.qwen_tts_gradio_url} is not reachable. "
                    "Start scripts/tts_server.py on that port or run with --mock-tts."
                )
            logger.info(
                "Qwen-TTS server at %s not reachable. Using fallback audio synthesis.",
                self.settings.qwen_tts_gradio_url,
            )
            used_mock = True
            audio_data = generate_mock_speech(sentence.spoken_text, sr=sr)
        else:
            used_mock = False
            last_err = None
            audio_data = None

            payload: Dict[str, Any] = {
                "text": sentence.spoken_text,
                "ref_audio": str(ref_audio),
                "ref_text": ref_text,
                "language": "Russian",
            }
            payload.update({k: v for k, v in tts_params.items() if v is not None})

            for attempt in range(1, max_retries + 1):
                try:
                    # 1. Fast dedicated FastAPI endpoint attempt
                    base_url = self.settings.qwen_tts_gradio_url.rstrip("/")
                    resp = requests.post(
                        f"{base_url}/synthesize",
                        json=payload,
                        timeout=120.0,
                    )
                    if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("audio"):
                        data, file_sr = sf.read(io.BytesIO(resp.content))
                        sr = file_sr
                        audio_data = data
                        break

                    # 2. Gradio client fallback
                    client = self._get_gradio_client()
                    result = client.predict(
                        sentence.spoken_text,
                        str(ref_audio),
                        ref_text,
                        api_name="/synthesize",
                    )
                    # Result is typically a filepath or tuple (sr, audio_array)
                    if isinstance(result, (str, Path)) and Path(result).exists():
                        data, file_sr = sf.read(str(result))
                        sr = file_sr
                        audio_data = data
                        break
                    elif isinstance(result, tuple) and len(result) >= 2:
                        file_sr, data = result[0], result[1]
                        sr = file_sr
                        audio_data = data
                        break
                    else:
                        raise ValueError(f"Unexpected Gradio return type: {type(result)}")
                except Exception as exc:
                    last_err = exc
                    wait_time = 0.5 * (2 ** (attempt - 1))
                    logger.warning(
                        "Synthesis attempt %d/%d failed (%s). Retrying in %.2fs...",
                        attempt,
                        max_retries,
                        exc,
                        wait_time,
                    )
                    time.sleep(wait_time)

            if audio_data is None:
                if not self.allow_mock_fallback:
                    raise RuntimeError(
                        f"All {max_retries} Qwen-TTS synthesis attempts failed ({last_err})."
                    )
                logger.error(
                    "All %d synthesis attempts failed (%s). Falling back to synthetic speech.",
                    max_retries,
                    last_err,
                )
                audio_data = generate_mock_speech(sentence.spoken_text, sr=sr)
                used_mock = True

        # Trim dead leading/trailing TTS silence before applying persona floor/filter
        trimmed_audio = trim_edge_silence(audio_data, sr=sr)

        # Apply register-specific tempo scaling (bypassing global slow-down on shock/radio)
        if effective_tempo is not None and abs(effective_tempo - 1.0) >= 1e-3:
            trimmed_audio = apply_tempo(trimmed_audio, sr=sr, tempo=effective_tempo)

        filtered_audio = AcousticFilterEngine.apply_speaker_filter(
            trimmed_audio, speaker_role=speaker_role, sr=sr
        )

        # Apply edge cosine conditioning
        conditioned_audio = apply_edge_fades(
            filtered_audio, sr=sr, fade_ms=self.settings.tts_fade_ms
        )

        # Write clip WAV file and content-hash cache sidecar
        sf.write(str(output_path), conditioned_audio, sr, subtype="PCM_16")
        actual_key = compute_clip_cache_key(
            spoken_text=sentence.spoken_text,
            speaker=role_norm,
            ref_audio_path=ref_audio,
            ref_text=ref_text,
            tempo=effective_tempo,
            tts_params=tts_params,
            fade_ms=self.settings.tts_fade_ms,
            is_mock=used_mock,
        )
        sidecar_path.write_text(
            json.dumps(
                {
                    "cache_key": actual_key,
                    "speaker": role_norm,
                    "ref_audio": str(ref_audio),
                    "tempo": effective_tempo,
                    "mock": used_mock,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Compute exact duration
        duration = float(len(conditioned_audio)) / float(sr)

        return ClipMetadata(
            sentence_index=sentence.sentence_index,
            duration_seconds=duration,
            pause_after_seconds=sentence.pause_after_seconds,
            audio_path=str(output_path),
            sample_rate=sr,
        )

    def synthesize_chapter(
        self,
        chapter_script: ChapterScript,
        output_dir: Path,
        ref_audio_path: Optional[Path] = None,
        ref_transcript: Optional[str] = None,
        sound_design: Optional[ChapterSoundDesign] = None,
    ) -> ChapterAudioManifest:
        """Synthesizes all sentences in a chapter, concatenates with pauses, and masters audio.

        Args:
            chapter_script: ChapterScript containing validated sentences.
            output_dir: Output directory for chapter audio (typically `chapters/chXX/audio`).
            ref_audio_path: Optional reference voice sample path.
            ref_transcript: Optional reference voice transcript.
            sound_design: Optional ChapterSoundDesign with ambient bed and Foley cues.

        Returns:
            ChapterAudioManifest with master audio file and clip duration metadata.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        if (
            not self.mock
            and not self.allow_mock_fallback
            and not check_qwen_tts_health(self.settings.qwen_tts_gradio_url)
        ):
            raise RuntimeError(
                f"Qwen-TTS server at {self.settings.qwen_tts_gradio_url} is not reachable. "
                "Start scripts/tts_server.py on that port or run with --mock-tts."
            )
        clips_dir = output_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        clip_manifests: List[ClipMetadata] = []
        master_segments: List[np.ndarray] = []
        sr = DEFAULT_SAMPLE_RATE

        logger.info(
            "Starting synthesis for Chapter %d (%d sentences)",
            chapter_script.chapter_index,
            len(chapter_script.sentences),
        )

        for s_idx, sentence in enumerate(chapter_script.sentences):
            clip_path = clips_dir / f"clip_{s_idx:03d}.wav"
            meta = self.synthesize_sentence(
                sentence=sentence,
                output_path=clip_path,
                ref_audio_path=ref_audio_path,
                ref_transcript=ref_transcript,
            )
            clip_manifests.append(meta)

            # Load synthesized audio
            audio_data, clip_sr = sf.read(str(clip_path), dtype="float32")
            sr = clip_sr
            master_segments.append(audio_data)

            # Insert pause silence
            pause_samples = int(sr * sentence.pause_after_seconds)
            if pause_samples > 0:
                silence = np.zeros(pause_samples, dtype=np.float32)
                master_segments.append(silence)

        # Concatenate full chapter audio
        if master_segments:
            concatenated = np.concatenate(master_segments)
        else:
            concatenated = np.zeros(sr, dtype=np.float32)

        # Audio mastering: EBU R128 (-14.0 LUFS, -1.0 dB True Peak)
        mastered = normalize_loudness(
            concatenated,
            sr=sr,
            target_lufs=self.settings.target_lufs,
            max_peak_db=-1.0,
        )

        mastered_path = output_dir / "audio_mastered.wav"
        sf.write(str(mastered_path), mastered, sr, subtype="PCM_16")

        total_duration = float(len(mastered)) / float(sr)

        manifest = ChapterAudioManifest(
            chapter_index=chapter_script.chapter_index,
            audio_file=str(mastered_path),
            total_duration=round(total_duration, 3),
            sample_rate=sr,
            target_lufs=self.settings.target_lufs,
            clips=clip_manifests,
        )

        # Export clip_durations.json
        durations_json_path = output_dir / "clip_durations.json"
        with open(durations_json_path, "w", encoding="utf-8") as f:
            json.dump(manifest.model_dump(), f, indent=2)

        logger.info(
            "Chapter %d audio mastered successfully: %.2fs total duration -> %s",
            chapter_script.chapter_index,
            total_duration,
            mastered_path,
        )

        # Optional: Mix secondary audio (ambient bed + Foley cues) if sound_design provided
        if sound_design and getattr(self.settings, "enable_sfx", True):
            sound_lib = SoundLibrary(sfx_dir=getattr(self.settings, "sfx_dir", "assets/sfx"))
            speech_intervals = []
            curr_t = 0.0
            blackout_windows: List[Tuple[float, float]] = []
            for sent, m in zip(chapter_script.sentences, clip_manifests):
                s_start = curr_t
                s_end = curr_t + m.duration_seconds
                speech_intervals.append((s_start, s_end))
                beat_end = s_end + m.pause_after_seconds
                fx_p = (sent.visual_params or {}).get("fx_profile") if getattr(sent, "visual_params", None) else None
                if fx_p == "hook_blackout" or "_hook_blackout" in str(getattr(sent, "scene_group", "") or ""):
                    blackout_windows.append((s_start, beat_end))
                curr_t = beat_end

            if blackout_windows and not sound_design.mute_windows:
                sound_design.mute_windows = blackout_windows
                if not sound_design.ambient_overrides and blackout_windows[0][0] > 0.5:
                    sound_design.ambient_overrides = [
                        {
                            "start_seconds": 0.0,
                            "end_seconds": blackout_windows[0][0],
                            "track": "ambient/sub_drone_50hz_hum.wav",
                            "volume_db": -16.0,
                        }
                    ]

            sfx_mastered_path = output_dir / "audio_mastered_with_sfx.wav"
            try:
                sound_lib.mix_chapter(
                    speech_audio_path=mastered_path,
                    speech_intervals=speech_intervals,
                    sound_design=sound_design,
                    output_path=sfx_mastered_path,
                    export_stems_dir=output_dir / "stems",
                    speakers=[s.speaker for s in chapter_script.sentences],
                )
                logger.info("Secondary audio (SFX/Ambient) successfully mixed -> %s", sfx_mastered_path)
            except Exception as exc:
                logger.warning("Secondary audio mix failed (%s). Continuing with speech master.", exc)

        return manifest
