"""Deterministic Mathematical Alignment & Dynamic Subtitle Generator (Zero-Drift Math & ASS).

Provides:
- Exact mathematical timeline calculation from synthesized audio durations:
    Start_0 = 0.0
    End_i   = Start_i + Duration_i
    Start_i+1 = End_i + Pause_i
- High-precision word-level alignment using local Faster-Whisper with phonetic acoustic fallback
- Modern dynamic Advanced SubStation Alpha (.ass) subtitles with active-word illumination in 3-5 word chunks
- Standard YouTube-ready .srt subtitle generation for platform upload
- Alignment metadata export linking sentences, word timings, audio timestamps, and visual assets
"""

import difflib
import json
import logging
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple, Union
from pydantic import BaseModel, Field, field_validator

from src.drafter import ChapterScript, MotionType
from src.voice_engine import ChapterAudioManifest

logger = logging.getLogger(__name__)

# Predefined styling presets for ASS subtitles
SUBTITLE_PRESETS = {
    "cinematic_gold": {
        "font_name": "DejaVu Sans",
        "font_size": 42,
        "primary_colour": "&H00FFFFFF&",    # Crisp pure white for inactive words
        "highlight_colour": "&H003FD2FF&",  # Warm Gold/Amber (#FFD23F) in ASS BGR
        "outline_colour": "&H00000000&",    # Deep contrast black
        "back_colour": "&HB0000000&",       # Soft dark translucent drop shadow
        "outline": 2.4,
        "shadow": 2.0,
        "margin_v": 65,
    },
    "cyber_cyan": {
        "font_name": "Montserrat",
        "font_size": 62,
        "primary_colour": "&H80CCCCCC&",
        "highlight_colour": "&H00FFFF00&",  # Bright Cyan (#00FFFF)
        "outline_colour": "&H00000000&",
        "back_colour": "&HB0000000&",
        "outline": 3.4,
        "shadow": 3.0,
        "margin_v": 85,
    },
    "minimalist_pop": {
        "font_name": "DejaVu Sans",
        "font_size": 42,
        "primary_colour": "&H70CCCCCC&",    # Muted translucent gray-white
        "highlight_colour": "&H00FFFFFF&",  # Crisp bright white
        "outline_colour": "&H00000000&",
        "back_colour": "&HB0000000&",
        "outline": 2.2,
        "shadow": 1.8,
        "margin_v": 65,
    },
    "electric_lime": {
        "font_name": "DejaVu Sans",
        "font_size": 42,
        "primary_colour": "&H00FFFFFF&",
        "highlight_colour": "&H0080FF45&",  # Vivid lime (#45FF80)
        "outline_colour": "&H00000000&",
        "back_colour": "&HB0000000&",
        "outline": 2.4,
        "shadow": 2.0,
        "margin_v": 65,
    },
    "documentary_svema": {
        "font_name": "Noto Sans",
        "font_size": 48,
        "primary_colour": "&H40B8BEB4&",    # Muted translucent archival parchment-gray
        "highlight_colour": "&H0064D2FF&",  # Warm tungsten-amber (#FFD264 in BGR) for high-contrast pop
        "outline_colour": "&H00121412&",
        "back_colour": "&HB4000000&",
        "outline": 3.0,
        "shadow": 2.2,
        "margin_v": 68,
    },
}

_whisper_instance = None
_whisper_failed = False


class AlignedWord(BaseModel):
    """Data contract for an individual timestamped word."""

    word: str = Field(..., description="Clean display word text")
    start: float = Field(..., description="Word start timestamp in seconds")
    end: float = Field(..., description="Word end timestamp in seconds")
    duration: float = Field(..., description="Exact word duration in seconds")

    @field_validator("start", "end", "duration")
    @classmethod
    def round_timestamps(cls, v: float) -> float:
        return round(float(v), 3)


class AlignedSegment(BaseModel):
    """Data contract for an individual aligned timeline segment."""

    sentence_index: int = Field(..., description="0-based sentence index")
    text: str = Field(..., description="Normalized spoken text")
    raw_text: Optional[str] = Field(default=None, description="Original raw prose text")
    start: float = Field(..., description="Segment start timestamp in seconds")
    end: float = Field(..., description="Segment end timestamp in seconds")
    duration: float = Field(..., description="Exact speech duration in seconds")
    pause_after: float = Field(default=0.4, description="Silence pause following segment")
    visual_query: str = Field(default="", description="Visual search query")
    asset_path: str = Field(default="", description="Path to associated visual asset")
    asset_type: str = Field(default="image", description="Asset type: image or video")
    motion_type: MotionType = Field(default="zoom_in", description="Camera motion direction")
    scene_group: Optional[str] = Field(
        default=None, description="Sustained visual scene group identifier"
    )
    visual_mode: Optional[str] = Field(
        default=None, description="Visual mode: atmospheric_plate, topo_map, instrument, dossier"
    )
    atmosphere: Optional[str] = Field(
        default=None, description="Atmospheric grading/overlay hint (rain, mist, night, frost, interior)"
    )
    fx_profile: Optional[str] = Field(
        default=None, description="Optional visual FX profile (e.g. hook_impact, hook_splice, hook_glitch_out, hook_blackout, hook_timecard)"
    )
    words: List[AlignedWord] = Field(
        default_factory=list, description="Word-level timestamps for dynamic subtitles"
    )

    @field_validator("start", "end", "duration", "pause_after")
    @classmethod
    def round_timestamps(cls, v: float) -> float:
        return round(float(v), 3)


class ChapterAlignment(BaseModel):
    """Data contract for Stage 4 timeline alignment output."""

    project_id: str = Field(..., description="Unique project slug")
    chapter_index: int = Field(..., description="1-based chapter index")
    audio_file: str = Field(..., description="Path to mastered chapter audio")
    total_duration: float = Field(..., description="Total duration of chapter in seconds")
    segments: List[AlignedSegment] = Field(
        default_factory=list, description="Ordered sequence of aligned segments"
    )

    @field_validator("total_duration")
    @classmethod
    def round_duration(cls, v: float) -> float:
        return round(float(v), 3)


def seconds_to_srt_time(seconds: float) -> str:
    """Converts a floating-point timestamp in seconds to standard SRT format (HH:MM:SS,mmm)."""
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000.0))
    hours = total_ms // 3600000
    remainder = total_ms % 3600000
    minutes = remainder // 60000
    remainder = remainder % 60000
    secs = remainder // 1000
    ms = remainder % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def seconds_to_ass_time(seconds: float) -> str:
    """Converts a timestamp in seconds to ASS format (H:MM:SS.cc)."""
    if seconds < 0:
        seconds = 0.0
    total_cs = int(round(seconds * 100.0))
    hours = total_cs // 360000
    remainder = total_cs % 360000
    minutes = remainder // 6000
    remainder = remainder % 6000
    secs = remainder // 100
    cs = remainder % 100
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def wrap_subtitle_text(text: str, max_line_len: int = 42, max_lines: int = 2) -> str:
    """Wraps subtitle text into balanced lines for high readability without breaking words."""
    words = text.strip().split()
    if not words:
        return ""

    lines: List[str] = []
    current_line: List[str] = []
    current_len = 0

    for word in words:
        word_len = len(word)
        if current_line and (current_len + 1 + word_len) > max_line_len:
            lines.append(" ".join(current_line))
            current_line = [word]
            current_len = word_len
        else:
            current_line.append(word)
            current_len += word_len + (1 if current_len > 0 else 0)

    if current_line:
        lines.append(" ".join(current_line))

    if len(lines) > max_lines:
        midpoint = len(words) // 2
        line1 = " ".join(words[:midpoint])
        line2 = " ".join(words[midpoint:])
        return f"{line1}\n{line2}"

    return "\n".join(lines)


def get_whisper_model():
    """Lazily load faster-whisper model singleton with local cache check."""
    global _whisper_instance, _whisper_failed
    if _whisper_failed:
        return None
    if _whisper_instance is not None:
        return _whisper_instance
    try:
        from faster_whisper import WhisperModel
        _whisper_instance = WhisperModel("small", device="cpu", compute_type="int8")
        return _whisper_instance
    except Exception as exc:
        logger.warning("Whisper alignment unavailable (%s), using acoustic fallback.", exc)
        _whisper_failed = True
        return None


def align_words_acoustic(
    text: str,
    segment_start: float,
    duration: float,
) -> List[AlignedWord]:
    """Acoustic phonetic fallback for word alignment when Whisper is unavailable.

    Distributes clip duration across words based on phonetic weight
    (syllables, character count, and terminal punctuation pauses).
    Guarantees deterministic, monotonically increasing timestamps within [segment_start, segment_start + duration].
    """
    raw_words = text.strip().split()
    if not raw_words:
        return []

    vowels = set("аеёиоуыэюяАЕЁИОУЫЭЮЯaeiouyAEIOUY")
    weights: List[float] = []

    for w in raw_words:
        clean = re.sub(r"[^\w]", "", w)
        v_count = sum(1 for c in clean if c in vowels)
        c_count = len(clean)
        wt = max(0.5, 1.2 * v_count + 0.35 * c_count)
        if any(w.endswith(p) for p in [",", ".", "!", "?", ";", ":", "—", "-"]):
            wt += 0.8
        weights.append(wt)

    total_weight = sum(weights) or 1.0
    aligned_words: List[AlignedWord] = []
    curr_time = segment_start

    for i, (w, wt) in enumerate(zip(raw_words, weights)):
        w_dur = (wt / total_weight) * duration
        w_start = curr_time
        w_end = w_start + w_dur
        aligned_words.append(
            AlignedWord(
                word=w,
                start=round(w_start, 3),
                end=round(w_end, 3),
                duration=round(w_dur, 3),
            )
        )
        curr_time = w_end

    return aligned_words


def align_words_with_whisper(
    clip_path: Path,
    display_text: str,
    spoken_text: str,
    segment_start: float,
    duration: float,
) -> List[AlignedWord]:
    """Uses local faster-whisper to extract acoustic word timestamps from speech clip."""
    raw_words = display_text.strip().split()
    if not raw_words:
        return []

    model = get_whisper_model()
    if model is None or not clip_path.exists():
        return align_words_acoustic(display_text, segment_start, duration)

    try:
        segments, _ = model.transcribe(
            str(clip_path),
            word_timestamps=True,
            language="ru",
            initial_prompt=spoken_text,
        )
        whisper_words = []
        for seg in segments:
            for w in seg.words:
                w_str = w.word.strip()
                if w_str:
                    whisper_words.append((w_str, max(0.0, float(w.start)), min(duration, float(w.end))))

        if not whisper_words:
            return align_words_acoustic(display_text, segment_start, duration)

        if len(whisper_words) == len(raw_words):
            aligned = []
            for i, rw in enumerate(raw_words):
                _, ws, we = whisper_words[i]
                ws = min(ws, duration)
                we = max(ws + 0.05, min(we, duration))
                aligned.append(
                    AlignedWord(
                        word=rw,
                        start=round(segment_start + ws, 3),
                        end=round(segment_start + we, 3),
                        duration=round(we - ws, 3),
                    )
                )
            return aligned
        else:
            # Monotonic fuzzy alignment preserving Whisper anchor timestamps when token counts differ
            def _norm_tok(tok: str) -> str:
                return re.sub(r"[^\w]", "", tok.lower()).replace("ё", "е")

            raw_norm = [_norm_tok(w) for w in raw_words]
            wh_norm = [_norm_tok(w[0]) for w in whisper_words]
            matcher = difflib.SequenceMatcher(None, raw_norm, wh_norm, autojunk=False)

            anchor_starts: Dict[int, float] = {}
            anchor_ends: Dict[int, float] = {}
            for block in matcher.get_matching_blocks():
                if block.size == 0:
                    continue
                for k in range(block.size):
                    r_idx = block.a + k
                    w_idx = block.b + k
                    anchor_starts[r_idx] = whisper_words[w_idx][1]
                    anchor_ends[r_idx] = whisper_words[w_idx][2]

            # Build monotonic timeline interpolating unanchored gaps between Whisper anchors
            char_weights = [max(1, len(n)) for n in raw_norm]
            aligned = []
            n_words = len(raw_words)
            idx = 0
            last_end = 0.0
            max_whisper_time = min(duration, max(duration * 0.92, whisper_words[-1][2]))

            while idx < n_words:
                if idx in anchor_starts:
                    w_s = max(last_end, min(anchor_starts[idx], duration - 0.05))
                    w_e = max(w_s + 0.05, min(anchor_ends[idx], duration))
                    aligned.append(
                        AlignedWord(
                            word=raw_words[idx],
                            start=round(segment_start + w_s, 3),
                            end=round(segment_start + w_e, 3),
                            duration=round(w_e - w_s, 3),
                        )
                    )
                    last_end = w_e
                    idx += 1
                else:
                    # Unmatched span [idx .. next_anchor)
                    span_start_t = last_end
                    next_idx = idx
                    while next_idx < n_words and next_idx not in anchor_starts:
                        next_idx += 1
                    span_end_t = (
                        max(span_start_t + 0.08 * (next_idx - idx), min(anchor_starts[next_idx], duration))
                        if next_idx < n_words
                        else max(span_start_t + 0.08 * (next_idx - idx), max_whisper_time)
                    )
                    span_end_t = min(duration, span_end_t)
                    span_dur = max(0.05 * (next_idx - idx), span_end_t - span_start_t)
                    span_wt = sum(char_weights[idx:next_idx]) or 1
                    cur_t = span_start_t
                    for k in range(idx, next_idx):
                        kd = (char_weights[k] / span_wt) * span_dur
                        ks = cur_t
                        ke = min(duration, max(ks + 0.05, ks + kd))
                        aligned.append(
                            AlignedWord(
                                word=raw_words[k],
                                start=round(segment_start + ks, 3),
                                end=round(segment_start + ke, 3),
                                duration=round(ke - ks, 3),
                            )
                        )
                        cur_t = ke
                        last_end = ke
                    idx = next_idx

            return aligned

    except Exception as err:
        logger.warning("Whisper alignment failed for %s (%s). Falling back.", clip_path, err)
        return align_words_acoustic(display_text, segment_start, duration)


def align_chapter(
    project_id: str,
    chapter_script: ChapterScript,
    audio_manifest: ChapterAudioManifest,
    asset_map: Optional[Dict[int, Dict[str, str]]] = None,
    use_whisper: bool = True,
) -> ChapterAlignment:
    """Calculates zero-drift mathematical timestamps for all sentences and words in a chapter."""
    clips_by_idx = {c.sentence_index: c for c in audio_manifest.clips}
    asset_map = asset_map or {}

    current_time = 0.0
    segments: List[AlignedSegment] = []

    for s_idx, sentence in enumerate(chapter_script.sentences):
        clip = clips_by_idx.get(sentence.sentence_index)
        if clip is not None:
            duration = clip.duration_seconds
            pause_after = clip.pause_after_seconds
            clip_path = Path(clip.audio_path)
        else:
            duration = max(1.0, len(sentence.spoken_text.split()) * 0.4)
            pause_after = sentence.pause_after_seconds
            clip_path = Path("")

        start_time = current_time
        end_time = start_time + duration

        # Asset metadata
        asset_info = asset_map.get(sentence.sentence_index, {})
        asset_path = asset_info.get("asset_path", "")
        asset_type = asset_info.get("asset_type", "image")
        scene_group = asset_info.get("scene_group") or getattr(sentence, "scene_group", None)
        visual_mode = asset_info.get("visual_mode") or getattr(sentence, "visual_mode", None)
        atmosphere = asset_info.get("atmosphere")
        fx_profile = asset_info.get("fx_profile") or (
            sentence.visual_params.get("fx_profile") if getattr(sentence, "visual_params", None) else None
        )

        display_text = sentence.raw_text or sentence.spoken_text

        # Word-level alignment
        if use_whisper and clip_path.exists():
            words = align_words_with_whisper(
                clip_path=clip_path,
                display_text=display_text,
                spoken_text=sentence.spoken_text,
                segment_start=start_time,
                duration=duration,
            )
        else:
            words = align_words_acoustic(
                text=display_text,
                segment_start=start_time,
                duration=duration,
            )

        segments.append(
            AlignedSegment(
                sentence_index=sentence.sentence_index,
                text=sentence.spoken_text,
                raw_text=sentence.raw_text,
                start=round(start_time, 3),
                end=round(end_time, 3),
                duration=round(duration, 3),
                pause_after=round(pause_after, 3),
                visual_query=sentence.visual_query,
                asset_path=asset_path,
                asset_type=asset_type,
                motion_type=sentence.motion_type,
                scene_group=scene_group,
                visual_mode=visual_mode,
                atmosphere=atmosphere,
                fx_profile=fx_profile,
                words=words,
            )
        )

        current_time = end_time + pause_after

    total_duration = current_time if segments else audio_manifest.total_duration

    return ChapterAlignment(
        project_id=project_id,
        chapter_index=chapter_script.chapter_index,
        audio_file=audio_manifest.audio_file,
        total_duration=round(total_duration, 3),
        segments=segments,
    )


_TRAILING_PREPOSITIONS = {
    "в", "во", "к", "ко", "с", "со", "на", "о", "об", "от", "до",
    "по", "за", "из", "у", "и", "а", "но", "не", "ни", "для",
    "под", "над", "при", "без", "про", "in", "on", "at", "to", "of",
    "a", "an", "the", "and", "or", "by", "for", "with",
}


def chunk_words(words: List[AlignedWord], max_words: int = 4) -> List[List[AlignedWord]]:
    """Groups words into natural 3-5 word phrase chunks, respecting punctuation and prepositions."""
    if not words:
        return []
    chunks: List[List[AlignedWord]] = []
    curr: List[AlignedWord] = []

    for w in words:
        curr.append(w)
        is_break = any(w.word.endswith(p) for p in [".", "!", "?", ";", ":", "—"])
        if is_break:
            chunks.append(curr)
            curr = []
        elif len(curr) >= max_words:
            last_clean = re.sub(r"[^\w]", "", w.word.lower())
            if max_words >= 3 and len(curr) >= 3 and last_clean in _TRAILING_PREPOSITIONS:
                carry = curr.pop()
                chunks.append(curr)
                curr = [carry]
            else:
                chunks.append(curr)
                curr = []

    if curr:
        chunks.append(curr)

    return chunks


def generate_ass(
    alignment: ChapterAlignment,
    output_path: Path,
    style_preset: str = "documentary_svema",
    chunk_words_count: int = 4,
    font_name: Optional[str] = None,
    font_size: Optional[int] = None,
    highlight_colour: Optional[str] = None,
    primary_colour: Optional[str] = None,
    margin_v: Optional[int] = None,
    uppercase: Optional[bool] = None,
) -> Path:
    """Generates Advanced SubStation Alpha (.ass) subtitles with dynamic active-word illumination."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = SUBTITLE_PRESETS.get(style_preset, SUBTITLE_PRESETS["documentary_svema"]).copy()
    if uppercase is None:
        uppercase = style_preset != "documentary_svema"

    if font_name:
        cfg["font_name"] = font_name
    if font_size:
        cfg["font_size"] = font_size
    if highlight_colour:
        cfg["highlight_colour"] = highlight_colour
    if primary_colour:
        cfg["primary_colour"] = primary_colour
    if margin_v is not None:
        cfg["margin_v"] = margin_v

    style_name = "DynamicSub"
    events: List[str] = []

    for seg in alignment.segments:
        # Suppress subtitles on blackout / timecard beats or empty text
        if getattr(seg, "fx_profile", None) in ("hook_blackout", "hook_timecard"):
            continue
        display_text = (seg.raw_text or seg.text or "").strip()
        if not display_text or display_text.startswith("[BLACKOUT") or display_text.startswith("[TIMECARD"):
            continue

        # Fall back to segment acoustic words if segment.words empty
        words = seg.words
        if not words:
            words = align_words_acoustic(display_text, seg.start, seg.duration)

        chunks = chunk_words(words, max_words=chunk_words_count)

        for c_idx, chunk in enumerate(chunks):
            chunk_start = chunk[0].start
            chunk_end = chunk[-1].end
            if c_idx + 1 < len(chunks):
                chunk_end = min(chunks[c_idx + 1][0].start, chunk_end + 0.25)
            else:
                chunk_end += 0.25

            for i, active_word in enumerate(chunk):
                w_start = active_word.start
                if i + 1 < len(chunk):
                    w_end = chunk[i + 1].start
                else:
                    w_end = chunk_end

                is_hook_seg = "_hook_" in str(getattr(seg, "scene_group", "") or "")
                seg_upper = uppercase or is_hook_seg
                line_parts = []
                for j, w in enumerate(chunk):
                    word_str = w.word.upper() if seg_upper else w.word
                    if j == i:
                        # Color-only illumination prevents horizontal width-reflow jitter from {\b1}/{\b0}
                        line_parts.append(f"{{\\c{cfg['highlight_colour']}}}{word_str}{{\\c{cfg['primary_colour']}}}")
                    else:
                        line_parts.append(word_str)

                pop_tag = r"{\fscx105\fscy105\t(0,95,\fscx100\fscy100)}" if i == 0 else ""
                cue_text = pop_tag + " ".join(line_parts)
                t_s = seconds_to_ass_time(w_start)
                t_e = seconds_to_ass_time(w_end)
                events.append(f"Dialogue: 0,{t_s},{t_e},{style_name},,0,0,0,,{cue_text}")

    ass_content = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: {style_name},{cfg['font_name']},{cfg['font_size']},{cfg['primary_colour']},{cfg['highlight_colour']},{cfg['outline_colour']},{cfg['back_colour']},-1,0,0,0,100,100,0.5,0,1,{cfg['outline']},{cfg['shadow']},2,40,40,{cfg['margin_v']},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
""" + "\n".join(events) + "\n"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(ass_content)

    logger.info("Generated ASS dynamic subtitles with %d events -> %s", len(events), output_path)
    return output_path


def generate_srt(
    alignment: ChapterAlignment,
    output_path: Path,
    use_raw_text: bool = True,
    max_line_len: int = 42,
) -> Path:
    """Generates standard YouTube-compliant SubRip (.srt) subtitle file from alignment."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    srt_blocks: List[str] = []
    cue_idx = 1

    for seg in alignment.segments:
        content = seg.raw_text if (use_raw_text and seg.raw_text) else seg.text
        seg_end = min(seg.end + (seg.pause_after * 0.5), seg.end + seg.pause_after)
        max_cue_chars = max_line_len * 2

        if len(content.strip()) <= max_cue_chars:
            formatted_text = wrap_subtitle_text(content, max_line_len=max_line_len)
            srt_blocks.append(
                f"{cue_idx}\n{seconds_to_srt_time(seg.start)} --> {seconds_to_srt_time(seg_end)}\n{formatted_text}\n"
            )
            cue_idx += 1
        else:
            # Split long sentences into readable <=2-line sub-cues proportioned across duration
            words = content.strip().split()
            n_parts = max(2, (len(content.strip()) + max_cue_chars - 1) // max_cue_chars)
            per_part = max(1, (len(words) + n_parts - 1) // n_parts)
            sub_chunks = [words[i : i + per_part] for i in range(0, len(words), per_part)]
            total_chars = sum(len(w) for w in words) or 1
            cur_t = seg.start
            total_span = max(0.5, seg_end - seg.start)
            for p_idx, part_words in enumerate(sub_chunks):
                part_chars = sum(len(w) for w in part_words)
                part_dur = total_span * (part_chars / total_chars)
                p_end = seg_end if p_idx == len(sub_chunks) - 1 else min(seg_end, cur_t + part_dur)
                formatted_text = wrap_subtitle_text(" ".join(part_words), max_line_len=max_line_len)
                srt_blocks.append(
                    f"{cue_idx}\n{seconds_to_srt_time(cur_t)} --> {seconds_to_srt_time(p_end)}\n{formatted_text}\n"
                )
                cue_idx += 1
                cur_t = p_end

    full_srt = "\n".join(srt_blocks)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(full_srt)

    logger.info("Generated SRT subtitles with %d cues -> %s", len(srt_blocks), output_path)
    return output_path


def save_alignment(alignment: ChapterAlignment, output_path: Path) -> Path:
    """Saves alignment contract to alignment.json."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(alignment.model_dump(), f, indent=2)
    return output_path
