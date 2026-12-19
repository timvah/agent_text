"""Character Voice Reference Slicer & Emotional Register Audition Tool.

Supports two subcommands:
1. `slice`: Extract clean 48 kHz mono WAV segments from a local Vysotsky/actor recording,
   optionally transcribe them with `faster-whisper`, and promote a winning take to `config/voices/`.
2. `audition`: Run fast 4-line A/B TTS synthesis + AcousticFilterEngine DSP across
   candidate reference clips and (temperature, subtalker_temperature, tempo) presets.
"""

import argparse
import io
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import soundfile as sf

_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from src.config_loader import load_settings
from src.sound_library import AcousticFilterEngine
from src.voice_engine import (
    DEFAULT_SAMPLE_RATE,
    apply_edge_fades,
    apply_tempo,
    check_qwen_tts_health,
    generate_mock_speech,
    normalize_loudness,
    resolve_speaker_voice,
    trim_edge_silence,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CharacterAudition")

BENCHMARK_LINES: List[Tuple[str, str, str]] = [
    ("hook_00", "character_shock", "Слышишь? Это не вода. Там внизу что-то работает."),
    ("pit7_36", "character_shock", "Что за чертовщина!"),
    ("radio_66", "character_radio", "Осадка не даёт строгих двухсот сорока секунд, коллега."),
    (
        "ch7_weary",
        "character_weary",
        "Генератор заглох... Ладно. Пока горит керосин, буду писать на ленту.",
    ),
]


def _parse_segments(segments_str: str) -> List[Tuple[float, float]]:
    """Parses comma-separated 'start-end' seconds pairs."""
    pairs: List[Tuple[float, float]] = []
    for token in segments_str.split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.split("-")
        if len(parts) != 2:
            raise ValueError(f"Invalid segment '{token}'. Expected 'start-end' in seconds.")
        start_s, end_s = float(parts[0]), float(parts[1])
        if end_s <= start_s:
            raise ValueError(f"Segment end must exceed start: '{token}'")
        pairs.append((start_s, end_s))
    if not pairs:
        raise ValueError("No valid segments parsed.")
    return pairs


def _transcribe_wav(wav_path: Path) -> str:
    """Attempts Russian transcription via faster-whisper if installed."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        logger.warning("faster-whisper not installed; leaving transcript blank for %s", wav_path.name)
        return ""
    model = WhisperModel("small", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(wav_path), language="ru", beam_size=5, vad_filter=True)
    return " ".join(s.text.strip() for s in segments if s.text.strip()).strip()


def cmd_slice(args: argparse.Namespace) -> None:
    """Slices clean mono 48kHz WAV reference candidates from a source media file."""
    src_path = Path(args.input)
    if not src_path.exists():
        raise FileNotFoundError(f"Input audio/video file not found: {src_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    segments = _parse_segments(args.segments)

    created: List[Tuple[Path, Path]] = []
    for idx, (start_s, end_s) in enumerate(segments):
        stem = f"{args.prefix}_cand_{idx:02d}"
        wav_out = out_dir / f"{stem}.wav"
        txt_out = out_dir / f"{stem}.txt"
        dur_s = end_s - start_s

        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start_s:.3f}",
            "-t",
            f"{dur_s:.3f}",
            "-i",
            str(src_path),
            "-ac",
            "1",
            "-ar",
            str(DEFAULT_SAMPLE_RATE),
            "-af",
            "highpass=f=70,loudnorm=I=-18:TP=-1.5:LRA=11",
            "-c:a",
            "pcm_s16le",
            str(wav_out),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        transcript = _transcribe_wav(wav_out) if args.transcribe else ""
        txt_out.write_text(transcript + ("\n" if transcript else ""), encoding="utf-8")
        created.append((wav_out, txt_out))
        logger.info("Sliced %s (%.2fs) | transcript=%r", wav_out, dur_s, transcript)

    if args.promote is not None:
        if args.promote < 0 or args.promote >= len(created):
            raise ValueError(f"--promote index {args.promote} out of range (0..{len(created)-1})")
        win_wav, win_txt = created[args.promote]
        dest_dir = Path("config/voices")
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(win_wav, dest_dir / f"{args.prefix}.wav")
        shutil.copy2(win_txt, dest_dir / f"{args.prefix}.txt")
        logger.info("Promoted %s -> %s", win_wav.name, dest_dir / f"{args.prefix}.wav")


def _synthesize_one(
    text: str,
    ref_audio: Path,
    ref_text: str,
    tts_url: str,
    tts_params: Dict[str, Any],
    mock: bool,
) -> Tuple[np.ndarray, int]:
    """Synthesizes one line via local FastAPI Qwen-TTS or mock waveform."""
    if mock or not check_qwen_tts_health(tts_url):
        if not mock:
            logger.warning("TTS server unreachable at %s; using mock speech.", tts_url)
        return generate_mock_speech(text, sr=DEFAULT_SAMPLE_RATE), DEFAULT_SAMPLE_RATE

    payload: Dict[str, Any] = {
        "text": text,
        "ref_audio": str(ref_audio),
        "ref_text": ref_text,
        "language": "Russian",
    }
    payload.update({k: v for k, v in tts_params.items() if v is not None})
    resp = requests.post(f"{tts_url.rstrip('/')}/synthesize", json=payload, timeout=120.0)
    resp.raise_for_status()
    audio, sr = sf.read(io.BytesIO(resp.content), dtype="float32")
    return np.asarray(audio, dtype=np.float32), int(sr)


def cmd_audition(args: argparse.Namespace) -> None:
    """Synthesizes the 4 benchmark character lines across candidate presets for A/B listening."""
    settings = load_settings()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    presets = [
        ("default", 1.00, {}),
        ("urgent_shock", 1.03, {"temperature": 0.95, "subtalker_temperature": 0.95, "seed": args.seed}),
        ("weary_low", 0.92, {"subtalker_temperature": 0.65, "seed": args.seed}),
    ]
    if args.preset != "all":
        presets = [p for p in presets if p[0] == args.preset]

    manifest: List[Dict[str, Any]] = []
    for line_id, speaker_role, text in BENCHMARK_LINES:
        if args.ref_audio:
            ref_audio = Path(args.ref_audio)
            ref_txt_path = Path(args.ref_text) if args.ref_text else ref_audio.with_suffix(".txt")
            ref_text = ref_txt_path.read_text(encoding="utf-8").strip() if ref_txt_path.exists() else ""
        else:
            ref_audio, ref_text = resolve_speaker_voice(speaker_role, settings)

        for preset_name, tempo, tts_params in presets:
            raw_audio, sr = _synthesize_one(
                text=text,
                ref_audio=ref_audio,
                ref_text=ref_text,
                tts_url=settings.qwen_tts_gradio_url,
                tts_params=tts_params,
                mock=args.mock,
            )
            trimmed = trim_edge_silence(raw_audio, sr=sr)
            paced = apply_tempo(trimmed, sr=sr, tempo=tempo)
            filtered = AcousticFilterEngine.apply_speaker_filter(paced, speaker_role=speaker_role, sr=sr)
            conditioned = apply_edge_fades(filtered, sr=sr, fade_ms=settings.tts_fade_ms)
            mastered = normalize_loudness(conditioned, sr=sr, target_lufs=settings.target_lufs)

            out_wav = out_dir / f"{line_id}__{speaker_role}__{preset_name}.wav"
            sf.write(str(out_wav), mastered, sr, subtype="PCM_16")
            dur = round(len(mastered) / float(sr), 3)
            manifest.append(
                {
                    "file": str(out_wav),
                    "line_id": line_id,
                    "speaker": speaker_role,
                    "preset": preset_name,
                    "ref_audio": str(ref_audio),
                    "tempo": tempo,
                    "duration_s": dur,
                }
            )
            logger.info("Audition rendered: %s (%.2fs)", out_wav.name, dur)

    manifest_path = out_dir / "audition_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved audition manifest -> %s", manifest_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Character Voice Slicer & Register Audition Tool")
    sub = parser.add_subparsers(dest="command", required=True)

    p_slice = sub.add_parser("slice", help="Slice candidate WAVs from a local recording")
    p_slice.add_argument("--input", required=True, help="Path to source audio/video file")
    p_slice.add_argument("--segments", required=True, help="Comma-separated 'start-end' seconds")
    p_slice.add_argument("--prefix", default="engineer_shock", choices=["engineer_shock", "engineer_weary", "engineer"])
    p_slice.add_argument("--out-dir", default="data/cache/character_audition/refs")
    p_slice.add_argument("--transcribe", action="store_true", help="Auto-transcribe via faster-whisper")
    p_slice.add_argument("--promote", type=int, default=None, help="Promote candidate index to config/voices/")
    p_slice.set_defaults(func=cmd_slice)

    p_aud = sub.add_parser("audition", help="Run 4-line A/B TTS + cassette DSP audition")
    p_aud.add_argument("--ref-audio", default=None, help="Override reference WAV path")
    p_aud.add_argument("--ref-text", default=None, help="Override reference transcript path")
    p_aud.add_argument("--out-dir", default="data/cache/character_audition")
    p_aud.add_argument("--preset", default="all", choices=["all", "default", "urgent_shock", "weary_low"])
    p_aud.add_argument("--seed", type=int, default=42)
    p_aud.add_argument("--mock", action="store_true", help="Use offline mock speech for pipeline testing")
    p_aud.set_defaults(func=cmd_audition)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
