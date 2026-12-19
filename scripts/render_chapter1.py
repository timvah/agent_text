"""Chapter 1 Video Render Script with genuine Pixabay stock footage."""

import json
import logging
from pathlib import Path
from src.aligner import align_chapter, generate_ass, generate_srt, save_alignment
from src.drafter import ChapterScript
from src.video_engine import VideoEngine
from src.voice_engine import ChapterAudioManifest

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RenderCh01")

def main():
    proj_id = "mologa_wetlands_1994"
    ch_dir = Path("data/projects/mologa_wetlands_1994/chapters/ch01")
    script_path = ch_dir / "chapter_script.json"
    audio_dir = ch_dir / "audio"
    durations_path = audio_dir / "clip_durations.json"
    assets_dir = ch_dir / "assets"
    manifest_path = assets_dir / "assets_manifest.json"
    alignment_path = ch_dir / "alignment.json"
    srt_path = ch_dir / "chapter_01.srt"
    ass_path = ch_dir / "chapter_01.ass"
    render_dir = ch_dir / "render"
    output_mp4 = render_dir / "chapter_01.mp4"

    logger.info("1. Loading chapter script...")
    with open(script_path, "r", encoding="utf-8") as f:
        script = ChapterScript.model_validate(json.load(f))

    logger.info("2. Loading audio manifest...")
    with open(durations_path, "r", encoding="utf-8") as f:
        audio_manifest = ChapterAudioManifest.model_validate(json.load(f))

    logger.info("3. Loading assets manifest...")
    with open(manifest_path, "r", encoding="utf-8") as f:
        asset_manifest_data = json.load(f)

    asset_map = {
        a["sentence_index"]: {
            "asset_path": a["asset_path"],
            "asset_type": a["asset_type"],
            "scene_group": a.get("scene_group"),
            "visual_mode": a.get("visual_mode"),
            "atmosphere": a.get("atmosphere"),
        }
        for a in asset_manifest_data.get("assets", [])
    }

    logger.info("4. Calculating mathematical timeline alignment & word timings...")
    alignment = align_chapter(
        project_id=proj_id,
        chapter_script=script,
        audio_manifest=audio_manifest,
        asset_map=asset_map,
    )
    save_alignment(alignment, alignment_path)
    generate_srt(alignment, srt_path, use_raw_text=True)
    generate_ass(alignment, ass_path, style_preset="cinematic_gold")
    logger.info("Alignment saved -> %s (Total duration: %.2fs)", alignment_path, alignment.total_duration)

    logger.info("5. Rendering Chapter 1 video with dynamic burned subtitles...")
    engine = VideoEngine(fps=30, target_resolution=(1920, 1080))
    rendered_file = engine.render_chapter(
        alignment=alignment,
        output_chapter_mp4=output_mp4,
        subtitles_path=ass_path,
        srt_path=srt_path,
        burn_subtitles=True,
    )
    logger.info("SUCCESS: Chapter 1 rendered to %s (Size: %.2f MB)", rendered_file, rendered_file.stat().st_size / (1024 * 1024))

if __name__ == "__main__":
    main()
