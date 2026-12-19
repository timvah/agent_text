#!/usr/bin/env python3
"""Fast cold-open hook preview renderer (hook beats only -> renders/hook_preview.mp4)."""

import argparse
import json
import logging
from pathlib import Path

from src.aligner import align_chapter, generate_ass
from src.config_loader import load_settings
from src.drafter import ChapterScript
from src.sound_library import AmbientBedConfig, ChapterSoundDesign, FoleyCue
from src.video_engine import VideoEngine
from src.visual_director import VisualDirector
from src.voice_engine import VoiceEngine

logger = logging.getLogger("hook_preview")


def render_hook_preview(
    project_id: str = "mologa_wetlands_1994",
    chapter_index: int = 1,
    mock_tts: bool = False,
    allow_network: bool = False,
) -> Path:
    settings = load_settings()
    proj_dir = settings.output_dir / project_id
    ch_dir = proj_dir / "chapters" / f"ch{chapter_index:02d}"
    script_path = ch_dir / "chapter_script.json"
    plan_path = proj_dir / "meta" / "project_plan.json"

    raw_script = json.loads(script_path.read_text(encoding="utf-8"))
    hook_sents = [
        s for s in raw_script["sentences"]
        if "_hook_" in str(s.get("scene_group") or "")
    ]
    if not hook_sents:
        raise ValueError(f"No *_hook_* sentences found in {script_path}")

    hook_script = ChapterScript(
        chapter_index=chapter_index,
        chapter_title=f"{raw_script.get('chapter_title', 'Chapter')} (Hook Preview)",
        sentences=hook_sents,
    )

    preview_dir = proj_dir / "renders" / "hook_preview_work"
    audio_dir = preview_dir / "audio"
    visuals_dir = preview_dir / "visuals"
    render_dir = preview_dir / "render"
    for d in (audio_dir, visuals_dir, render_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Load Chapter sound design & filter cues to hook indices
    sound_design = None
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        ch_plan = next((c for c in plan.get("chapters", []) if c.get("chapter_index") == chapter_index), None)
        if ch_plan:
            max_hook_idx = max(s.sentence_index for s in hook_script.sentences)
            cues = [
                FoleyCue(**c)
                for c in ch_plan.get("foley_cues", [])
                if c.get("trigger_at_seconds") is not None or c.get("trigger_after_sentence", 9999) <= max_hook_idx
            ]
            amb = AmbientBedConfig(**ch_plan["ambient_bed"]) if ch_plan.get("ambient_bed") else None
            sound_design = ChapterSoundDesign(
                chapter_index=chapter_index,
                ambient_bed=amb,
                foley_cues=cues,
            )

    # 1. Synthesize hook audio + mix SFX
    v_engine = VoiceEngine(settings=settings, mock=mock_tts)
    audio_manifest = v_engine.synthesize_chapter(
        chapter_script=hook_script,
        output_dir=audio_dir,
        sound_design=sound_design,
    )

    # 2. Direct & produce hook visuals
    director = VisualDirector(settings=settings)
    asset_manifest = director.produce_chapter_visuals(
        project_id=project_id,
        chapter_script=hook_script,
        output_dir=visuals_dir,
        audio_manifest=audio_manifest,
        allow_network=allow_network,
    )

    # 3. Align & generate subtitles (blackout/timecard suppressed automatically)
    asset_map = {a.sentence_index: a.model_dump() for a in asset_manifest.assets}
    alignment = align_chapter(
        project_id=project_id,
        chapter_script=hook_script,
        audio_manifest=audio_manifest,
        asset_map=asset_map,
        use_whisper=False,
    )
    ass_path = render_dir / "hook_preview.ass"
    generate_ass(
        alignment,
        ass_path,
        style_preset=settings.subtitle_style,
        chunk_words_count=settings.subtitle_chunk_words,
        font_name=settings.subtitle_font_name,
        font_size=settings.subtitle_font_size,
        highlight_colour=settings.subtitle_highlight_color,
        primary_colour=settings.subtitle_primary_color,
        margin_v=settings.subtitle_margin_v,
    )

    # 4. Render final hook preview MP4
    sfx_audio = audio_dir / "audio_mastered_with_sfx.wav"
    master_audio = sfx_audio if sfx_audio.exists() else Path(audio_manifest.audio_file)
    alignment.audio_file = str(master_audio)
    out_mp4 = proj_dir / "renders" / "hook_preview.mp4"

    vid_engine = VideoEngine(
        fps=getattr(settings, "video_fps", 24),
        target_resolution=tuple(getattr(settings, "video_resolution", (1920, 1080))),
    )
    vid_engine.render_chapter(
        alignment=alignment,
        output_chapter_mp4=out_mp4,
        subtitles_path=ass_path,
        burn_subtitles=settings.burn_subtitles,
    )
    logger.info("Hook preview rendered -> %s", out_mp4)
    return out_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Render fast cold-open hook preview")
    parser.add_argument("--project-id", default="mologa_wetlands_1994")
    parser.add_argument("--chapter", type=int, default=1)
    parser.add_argument("--mock-tts", action="store_true", help="Use mock TTS instead of Qwen-TTS server")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    out = render_hook_preview(
        project_id=args.project_id,
        chapter_index=args.chapter,
        mock_tts=args.mock_tts,
    )
    print(f"✅ Hook preview ready: {out}")


if __name__ == "__main__":
    main()
