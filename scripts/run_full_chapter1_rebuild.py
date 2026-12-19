"""Complete autonomous rebuild script for Chapter 1:
1. Synthesizes all 55 sentences from scratch via local GPU Qwen-TTS
2. Mixes secondary ambient bog audio & Foley cues to mastered WAV
3. Extracts exact word timestamps via Faster-Whisper
4. Generates dynamic ASS subtitles (Montserrat Bold 62pt, Cyan Highlight, Monolithic UPPERCASE)
5. Renders complete Chapter 1 video with Ken Burns, ducked audio, and burned dynamic subtitles.
"""

import json
import logging
import sys
import time
from pathlib import Path

# Ensure repo root in sys.path
_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from src.aligner import align_chapter, generate_ass, generate_srt, save_alignment
from src.config_loader import load_settings
from src.drafter import ChapterScript
from src.video_engine import VideoEngine
from src.voice_engine import VoiceEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("FullRebuildCh01")


def main():
    start_total = time.time()
    logger.info("=================================================================")
    logger.info("STARTING FULL REBUILD OF CHAPTER 1 (Audio + Subtitles + Render)")
    logger.info("=================================================================")

    settings = load_settings()
    logger.info("Settings loaded. TTS URL: %s", settings.qwen_tts_gradio_url)

    ch_dir = Path("data/projects/mologa_wetlands_1994/chapters/ch01")
    script_path = ch_dir / "chapter_script.json"
    assets_manifest_path = ch_dir / "assets/assets_manifest.json"
    audio_dir = ch_dir / "audio"
    render_dir = ch_dir / "render"
    output_mp4 = render_dir / "chapter_01.mp4"
    alignment_path = ch_dir / "alignment.json"
    srt_path = ch_dir / "chapter_01.srt"
    ass_path = ch_dir / "chapter_01.ass"

    # 1. Load script, project plan (for sound design), and assets
    logger.info("Step 1: Loading script, sound design, and asset mappings...")
    with open(script_path, "r", encoding="utf-8") as f:
        script = ChapterScript.model_validate(json.load(f))
    logger.info("Loaded script with %d sentences.", len(script.sentences))

    # Sound design from project_plan.json
    plan_path = ch_dir.parent.parent / "meta/project_plan.json"
    sound_design = None
    if plan_path.exists():
        with open(plan_path, "r", encoding="utf-8") as f:
            plan_data = json.load(f)
        ch_plan = next((c for c in plan_data.get("chapters", []) if c.get("chapter_index") == 1), None)
        if ch_plan and (ch_plan.get("ambient_bed") or ch_plan.get("foley_cues")):
            from src.sound_library import AmbientBedConfig, ChapterSoundDesign, FoleyCue
            amb_cfg = AmbientBedConfig(**ch_plan["ambient_bed"]) if ch_plan.get("ambient_bed") else None
            cues = [FoleyCue(**f) for f in ch_plan.get("foley_cues", [])]
            sound_design = ChapterSoundDesign(chapter_index=1, ambient_bed=amb_cfg, foley_cues=cues)
            logger.info("Loaded sound design: ambient_bed=%s, %d foley cues", amb_cfg.track if amb_cfg else None, len(cues))

    with open(assets_manifest_path, "r", encoding="utf-8") as f:
        asset_data = json.load(f)
    asset_map = {
        a["sentence_index"]: {
            "asset_path": a["asset_path"],
            "asset_type": a["asset_type"],
            "scene_group": a.get("scene_group"),
            "visual_mode": a.get("visual_mode"),
            "atmosphere": a.get("atmosphere"),
        }
        for a in asset_data.get("assets", [])
    }

    # 2. Synthesize audio from scratch
    logger.info("Step 2: Synthesizing voice audio from scratch via Qwen-TTS...")
    t0 = time.time()
    voice_engine = VoiceEngine(settings=settings)
    audio_manifest = voice_engine.synthesize_chapter(
        chapter_script=script,
        output_dir=audio_dir,
        sound_design=sound_design,
    )
    logger.info(
        "Audio synthesis complete in %.1fs (Total speech: %.2fs)",
        time.time() - t0,
        audio_manifest.total_duration,
    )

    # 3. Timeline alignment and word-level timestamps
    logger.info("Step 3: Extracting word timestamps via Faster-Whisper & aligning timeline...")
    t1 = time.time()
    alignment = align_chapter(
        project_id="mologa_wetlands_1994",
        chapter_script=script,
        audio_manifest=audio_manifest,
        asset_map=asset_map,
        use_whisper=True,
    )
    save_alignment(alignment, alignment_path)
    generate_srt(alignment, srt_path, use_raw_text=True)

    # Generate ASS subtitles with user-selected parameters (Montserrat Bold 62pt, Cyan, UPPERCASE)
    generate_ass(
        alignment=alignment,
        output_path=ass_path,
        style_preset="cyber_cyan",
        chunk_words_count=4,
        font_name="Montserrat",
        font_size=62,
        highlight_colour="&H00FFFF00&",  # Neon Cyan (#00F0FF)
        primary_colour="&H80CCCCCC&",    # Dimmed translucent gray
        margin_v=85,
        uppercase=True,
    )
    logger.info("Timeline and ASS generated in %.1fs -> %s", time.time() - t1, ass_path)

    # 4. Video Assembly and Final Render with burned subtitles
    logger.info("Step 4: Rendering complete video with Ken Burns and burned dynamic subtitles...")
    t2 = time.time()
    video_engine = VideoEngine(
        fps=settings.default_fps,
        target_resolution=settings.default_resolution,
    )
    rendered_file = video_engine.render_chapter(
        alignment=alignment,
        output_chapter_mp4=output_mp4,
        subtitles_path=ass_path,
        srt_path=srt_path,
        burn_subtitles=True,
    )

    total_time = time.time() - start_total
    file_size_mb = rendered_file.stat().st_size / (1024 * 1024)
    logger.info("=================================================================")
    logger.info("REBUILD COMPLETED SUCCESSFULLY in %.1f minutes!", total_time / 60.0)
    logger.info("Final Video: %s", rendered_file)
    logger.info("File Size: %.2f MB", file_size_mb)
    logger.info("=================================================================")


if __name__ == "__main__":
    main()
