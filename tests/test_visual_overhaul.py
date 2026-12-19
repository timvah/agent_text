"""Integration and regression tests for Phases 1-3 visual pipeline overhaul."""

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image

from src.aligner import (
    AlignedSegment,
    AlignedWord,
    ChapterAlignment,
    chunk_words,
    generate_ass,
    generate_srt,
)
from src.asset_harvester import normalize_image_to_16_9
from src.drafter import ChapterScript, ScriptSentence, draft_chapter_script, draft_mock_chapter_script
from src.planner import ChapterPlan, calculate_chapter_count
from src.plate_compositor import (
    LiveFilmFinish,
    compute_perspective_coeffs,
    find_hardware_plate_and_meta,
    warp_image_to_quad,
)
from src.video_engine import (
    VideoEngine,
    compute_segment_cache_hash,
    render_living_plate_video,
)
from src.visual_director import VisualDirector, build_scene_plan
from src.voice_engine import ChapterAudioManifest, ClipMetadata


def _ffmpeg_probe_stderr(media_path: Path) -> str:
    res = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(media_path)], capture_output=True, text=True)
    return res.stderr


def _write_silence_wav(wav_path: Path, duration_s: float = 1.2, sr: int = 24000) -> None:
    import soundfile as sf

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.zeros(int(round(duration_s * sr)), dtype=np.float32)
    sf.write(str(wav_path), samples, sr, subtype="PCM_16")


def test_planner_chapter_count_60m_and_8m():
    assert calculate_chapter_count(60) == 8
    assert calculate_chapter_count(45) == 6
    assert calculate_chapter_count(8) == 4
    assert calculate_chapter_count(6) == 3


def test_drafter_mock_and_live_preserve_visual_schema():
    ch = ChapterPlan(
        chapter_index=2,
        title="Глава 2: Дукер № 3",
        target_word_count=900,
        target_duration_seconds=450,
        core_tension="Потеря давления в штреке",
        narrative_beats=["Спуск в колодец", "Приборы показывают сдвиг", "Срыв связи"],
        visual_palette=["rain", "svema", "interior"],
        voice_tone="hollow_archival",
        ambient_bed={"track": "marsh_night", "volume_db": -24},
    )

    mock_script = draft_mock_chapter_script(ch, visual_style="Svema 35mm documentary")
    assert len(mock_script.sentences) > 0
    for sent in mock_script.sentences:
        assert sent.speaker in ("narrator", "character", "radio", "engineer", "dispatcher")
        assert sent.visual_mode in ("atmospheric_plate", "instrument", "topo_map", "dossier")
        assert isinstance(sent.scene_group, str) and len(sent.scene_group) > 0
        assert isinstance(sent.visual_params, dict)

    payload = {
        "sentences": [
            {
                "sentence_index": 0,
                "raw_text": "В 1994 году приёмник «Ангара-1» зафиксировал несущую.",
                "spoken_text": "В тысяча девятьсот девяносто четвёртом году приёмник Ангара-один зафиксировал несущую.",
                "speaker": "radio",
                "visual_query": "angara radio transceiver glow night cabin",
                "motion_type": "zoom_in",
                "pause_after_seconds": 0.8,
                "visual_mode": "instrument",
                "scene_group": "ch02_radio_loop",
                "visual_params": {
                    "subtype": "radio_transceiver",
                    "atmosphere": "interior",
                    "camera_angle": "closeup_scope",
                },
            }
        ]
    }
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload, ensure_ascii=False)))]
                )
            )
        )
    )
    live_script = draft_chapter_script(ch, visual_style="Svema 1994", client=fake_client)
    assert len(live_script.sentences) == 1
    s0 = live_script.sentences[0]
    assert s0.speaker == "radio"
    assert s0.visual_mode == "instrument"
    assert s0.scene_group == "ch02_radio_loop"
    assert s0.visual_params.get("subtype") == "radio_transceiver"
    assert s0.visual_params.get("camera_angle") == "closeup_scope"


def test_visual_director_long_group_split_and_continuity(tmp_path: Path, monkeypatch):
    sentences = [
        ScriptSentence(
            sentence_index=i,
            raw_text=f"Сигнал несущей продолжался на частоте сто сорок семь {i}.",
            spoken_text=f"Сигнал несущей продолжался {i}.",
            visual_query="angara radio oscilloscope",
            motion_type="zoom_in",
            pause_after_seconds=0.5,
            speaker="dispatcher",
            visual_mode="instrument",
            scene_group="grp_radio_long",
            visual_params={"subtype": "radio_transceiver", "atmosphere": "interior"},
        )
        for i in range(4)
    ] + [
        ScriptSentence(
            sentence_index=4,
            raw_text="Первый замер шурфа номер семь.",
            spoken_text="Первый замер шурфа номер семь.",
            visual_query="borehole probe depth meter",
            visual_mode="instrument",
            scene_group="grp_probe_1",
            visual_params={"subtype": "borehole_probe", "atmosphere": "interior"},
        ),
        ScriptSentence(
            sentence_index=5,
            raw_text="Повторный спуск термокосы в тот же шурф.",
            spoken_text="Повторный спуск термокосы в тот же шурф.",
            visual_query="borehole probe re-entry",
            visual_mode="instrument",
            scene_group="grp_probe_2",
            visual_params={"subtype": "borehole_probe", "atmosphere": "interior"},
        ),
    ]

    clips = [
        ClipMetadata(
            sentence_index=i,
            duration_seconds=10.5 if i < 4 else 5.0,
            pause_after_seconds=0.5,
            audio_path=str(tmp_path / f"s_{i:03d}.wav"),
            sample_rate=24000,
        )
        for i in range(6)
    ]
    manifest = ChapterAudioManifest(
        chapter_index=2,
        audio_file=str(tmp_path / "audio_mastered_with_sfx.wav"),
        total_duration=sum(c.duration_seconds + c.pause_after_seconds for c in clips),
        clips=clips,
    )
    script = ChapterScript(chapter_index=2, chapter_title="Test Ch2", sentences=sentences)

    blocks = build_scene_plan(script, audio_manifest=manifest, max_scene_duration=32.0)
    radio_blocks = [b for b in blocks if b.subtype == "radio_transceiver"]
    assert len(radio_blocks) >= 2
    assert all(b.duration <= 32.0 for b in radio_blocks)
    angles = [b.params.get("camera_angle") for b in radio_blocks]
    assert angles[0] == "wide_desk"
    assert len(set(angles)) >= 2

    probe_blocks = [b for b in blocks if b.subtype == "borehole_probe"]
    assert len(probe_blocks) == 2
    assert probe_blocks[1].params.get("start_depth") == 4.7

    # Verify VisualDirector feeds speech-only audio_mastered.wav instead of SFX mix
    speech_wav = tmp_path / "audio_mastered.wav"
    sfx_wav = tmp_path / "audio_mastered_with_sfx.wav"
    _write_silence_wav(speech_wav, duration_s=1.0)
    _write_silence_wav(sfx_wav, duration_s=1.0)

    seen_audio_paths = []

    def _fake_render_instrument(output_path, instrument_type, duration, params=None, fps=30, audio_path=None, audio_start=0.0):
        seen_audio_paths.append(Path(audio_path) if audio_path else None)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.2", "-c:v", "libx264", str(output_path)],
            check=True,
            capture_output=True,
        )
        return output_path

    monkeypatch.setattr("src.visual_director.render_instrument", _fake_render_instrument)
    short_manifest = ChapterAudioManifest(
        chapter_index=2,
        audio_file=str(sfx_wav),
        total_duration=5.0,
        clips=clips[:1],
    )
    short_script = ChapterScript(chapter_index=2, chapter_title="Speech Source Check", sentences=sentences[:1])
    director = VisualDirector()
    director.produce_chapter_visuals(
        project_id="mologa_wetlands_1994",
        chapter_script=short_script,
        output_dir=tmp_path / "out",
        audio_manifest=short_manifest,
        allow_network=False,
    )
    assert len(seen_audio_paths) == 1
    assert seen_audio_paths[0] is not None
    assert seen_audio_paths[0].name == "audio_mastered.wav"


def test_plate_compositor_homography_sidecar_and_finish():
    found = find_hardware_plate_and_meta("mologa_wetlands_1994", "radio_transceiver")
    assert found is not None
    plate_path, meta = found
    assert plate_path.exists()
    assert "oscilloscope" in meta.screen_quads
    assert "s_meter" in meta.meters
    assert len(meta.lamps) >= 1
    assert "wide_desk" in meta.camera_crops

    quad = [[40, 30], [180, 40], [190, 140], [30, 130]]
    coeffs = compute_perspective_coeffs((100, 80), quad)
    assert len(coeffs) == 8 and all(np.isfinite(coeffs))

    patch = Image.new("RGBA", (100, 80), (40, 220, 120, 255))
    warped = warp_image_to_quad(patch, quad, (240, 180))
    assert warped.size == (240, 180)
    assert warped.getpixel((110, 85))[1] > 180
    assert warped.getpixel((5, 5))[3] == 0

    finish = LiveFilmFinish(width=160, height=90, num_frames=45, grain_strength=6.0)
    base = np.full((90, 160, 3), 120, dtype=np.uint8)
    f0 = np.asarray(finish.apply(base, 0), dtype=np.int16)
    f1 = np.asarray(finish.apply(base, 1), dtype=np.int16)
    f45 = np.asarray(finish.apply(base, 45), dtype=np.int16)
    assert not np.array_equal(f0, f1)
    assert np.array_equal(f0, f45)


def test_harvester_archival_matte_no_bright_blur_bars(tmp_path: Path):
    src_4_3 = tmp_path / "archival_4_3.jpg"
    out_16_9 = tmp_path / "framed_16_9.jpg"
    Image.new("RGB", (800, 600), (235, 240, 245)).save(src_4_3, quality=92)

    size = normalize_image_to_16_9(src_4_3, out_16_9, target_size=(640, 360))
    assert size == (640, 360)
    out_img = Image.open(out_16_9).convert("RGB")
    assert out_img.size == (640, 360)
    # Sidebars should be dark archival desk matte, never bright blurred pillarbox
    edge_px = out_img.getpixel((12, 180))
    assert max(edge_px) < 60
    center_px = out_img.getpixel((320, 180))
    assert min(center_px) > 190


def test_aligner_ass_no_bold_prepositions_and_srt_raw_split(tmp_path: Path):
    words = [
        AlignedWord(word="Мы", start=0.0, end=0.3, duration=0.3),
        AlignedWord(word="вышли", start=0.3, end=0.7, duration=0.4),
        AlignedWord(word="к", start=0.7, end=0.8, duration=0.1),
        AlignedWord(word="в", start=0.8, end=0.9, duration=0.1),
        AlignedWord(word="болото", start=0.9, end=1.4, duration=0.5),
    ]
    chunks = chunk_words(words, max_words=4)
    assert len(chunks) >= 2
    # Short trailing preposition "в" must stay attached to "болото"
    assert chunks[0][-1].word.lower() != "в"
    assert chunks[1][0].word.lower() == "в"

    long_raw = (
        "Осенью 1994 года на объекте № 3 водолазный колокол зафиксировал смещение грунта и рост давления."
    )
    seg = AlignedSegment(
        sentence_index=0,
        text="Осенью тысяча девятьсот девяносто четвёртого года на объекте номер три...",
        raw_text=long_raw,
        start=0.0,
        end=6.0,
        duration=6.0,
        pause_after=0.5,
        visual_query="bog autumn",
        asset_path="dummy.jpg",
        words=words,
    )
    alignment = ChapterAlignment(
        project_id="mologa_wetlands_1994",
        chapter_index=1,
        audio_file="audio.wav",
        total_duration=6.5,
        segments=[seg],
    )

    ass_path = generate_ass(alignment, tmp_path / "subs.ass")
    ass_txt = ass_path.read_text(encoding="utf-8")
    assert "\\b1" not in ass_txt
    assert "\\b0" not in ass_txt

    srt_path = generate_srt(alignment, tmp_path / "subs.srt")
    srt_txt = srt_path.read_text(encoding="utf-8")
    assert "1994" in srt_txt
    assert "тысяча девятьсот" not in srt_txt
    # Exceeding 84 chars produces 2 SRT cues cleanly bounded within 0..6s
    assert "\n2\n" in srt_txt


def test_video_engine_living_still_bt709_srt_mux_and_cache_hash(tmp_path: Path):
    plate_img = tmp_path / "plate.png"
    Image.new("RGB", (320, 180), (42, 58, 70)).save(plate_img)
    meta_file = tmp_path / "plate.plate_meta.json"
    meta_file.write_text(
        json.dumps(
            {
                "plate_name": "plate",
                "plate_type": "atmospheric",
                "reference_resolution": [320, 180],
                "water_band_y": [0.65, 1.0],
                "mist_band_y": [0.40, 0.70],
                "lamps": [{"x": 160, "y": 80, "radius": 40, "color": [255, 180, 90], "flicker_hz": 2.0, "flicker_amp": 0.1}],
            }
        ),
        encoding="utf-8",
    )

    h1 = compute_segment_cache_hash(plate_img, 12, 10, (320, 180), "zoom_in", "atmospheric_plate", "mist", "libx264")
    h2 = compute_segment_cache_hash(plate_img, 13, 10, (320, 180), "zoom_in", "atmospheric_plate", "mist", "libx264")
    assert h1 != h2

    # Updating sidecar metadata must invalidate cache hash
    meta_file.write_text(meta_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
    h3 = compute_segment_cache_hash(plate_img, 12, 10, (320, 180), "zoom_in", "atmospheric_plate", "mist", "libx264")
    assert h1 != h3

    seg_mp4 = tmp_path / "living.mp4"
    render_living_plate_video(
        asset_file=plate_img,
        output_segment_path=seg_mp4,
        motion_type="pan_left_to_right",
        total_frames=12,
        fps=10,
        target_res=(320, 180),
        atmosphere="mist",
        encoder="libx264",
    )
    assert seg_mp4.exists()
    info_seg = _ffmpeg_probe_stderr(seg_mp4)
    assert "yuv420p(tv, bt709" in info_seg
    assert "yuvj420p" not in info_seg

    # Render tiny chapter with burn_subtitles=False and verify clean mov_text SRT muxing
    audio_wav = tmp_path / "audio_mastered.wav"
    _write_silence_wav(audio_wav, duration_s=2.0)

    seg0 = AlignedSegment(
        sentence_index=0,
        text="В тысяча девятьсот девяносто четвёртом.",
        raw_text="В 1994 году.",
        start=0.0,
        end=0.9,
        duration=0.9,
        pause_after=0.1,
        visual_query="bog dusk",
        asset_path=str(plate_img),
        asset_type="image",
        motion_type="zoom_in",
        visual_mode="atmospheric_plate",
        atmosphere="mist",
    )
    seg1 = AlignedSegment(
        sentence_index=1,
        text="Давление упало.",
        raw_text="Давление упало.",
        start=1.0,
        end=1.8,
        duration=0.8,
        pause_after=0.2,
        visual_query="bog mist",
        asset_path=str(plate_img),
        asset_type="image",
        motion_type="zoom_out",
        visual_mode="atmospheric_plate",
        atmosphere="svema",
    )
    alignment = ChapterAlignment(
        project_id="test_proj",
        chapter_index=1,
        audio_file=str(audio_wav),
        total_duration=2.0,
        segments=[seg0, seg1],
    )
    srt_path = generate_srt(alignment, tmp_path / "chapter_01.srt")
    out_mp4 = tmp_path / "chapter_01.mp4"
    engine = VideoEngine(fps=10, target_resolution=(320, 180))
    engine.render_chapter(
        alignment=alignment,
        output_chapter_mp4=out_mp4,
        srt_path=srt_path,
        burn_subtitles=False,
    )
    assert out_mp4.exists()
    info_ch = _ffmpeg_probe_stderr(out_mp4)
    assert "yuv420p(tv, bt709" in info_ch
    assert "mov_text" in info_ch

    ext_srt = subprocess.run(
        ["ffmpeg", "-y", "-i", str(out_mp4), "-map", "0:s:0", "-f", "srt", "pipe:1"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "1994" in ext_srt.stdout
    assert "{\\" not in ext_srt.stdout


def test_speed_optimizations_24fps_living_loop_and_mechanical_cache(tmp_path: Path):
    from src.config_loader import load_settings
    from src.video_engine import ensure_living_still_loop

    settings = load_settings()
    assert settings.default_fps == 24

    plate_img = tmp_path / "loop_plate.png"
    Image.new("RGB", (320, 180), (35, 50, 62)).save(plate_img)
    loop_dir = tmp_path / "living_loops"

    loop1 = ensure_living_still_loop(
        asset_file=plate_img,
        atmosphere="rain",
        fps=24,
        target_res=(320, 180),
        loop_seconds=4.0,
        cache_dir=loop_dir,
        encoder="libx264",
    )
    assert loop1.exists()
    mtime_before = loop1.stat().st_mtime_ns

    loop2 = ensure_living_still_loop(
        asset_file=plate_img,
        atmosphere="rain",
        fps=24,
        target_res=(320, 180),
        loop_seconds=4.0,
        cache_dir=loop_dir,
        encoder="libx264",
    )
    assert loop1 == loop2
    assert loop2.stat().st_mtime_ns == mtime_before
    info = _ffmpeg_probe_stderr(loop1)
    assert "yuv420p(tv, bt709" in info
    assert "24 fps" in info


def test_visual_director_infers_instrument_subtypes_and_preserves_hooks():
    sentences = [
        ScriptSentence(
            sentence_index=0,
            raw_text="Слышишь? Там внизу что-то работает.",
            spoken_text="Слышишь? Там внизу что-то работает.",
            visual_query="hydrologist kneeling borehole pipe reeds mist",
            speaker="character_shock",
            visual_mode="atmospheric_plate",
            scene_group="ch01_hook_probe",
            visual_params={"subtype": "romanov_pit7_probe", "atmosphere": "mist"},
        ),
        ScriptSentence(
            sentence_index=1,
            raw_text="Одинокий гидролог зафиксировал подземный ритм.",
            spoken_text="Одинокий гидролог зафиксировал подземный ритм.",
            visual_query="hydrologist cabin desk dim bulb chart",
            speaker="narrator",
            visual_mode="atmospheric_plate",
            scene_group="ch01_hook_cabin",
            visual_params={"subtype": "romanov_cabin_interior", "atmosphere": "interior"},
        ),
        ScriptSentence(
            sentence_index=2,
            raw_text="Начинаю осмотр приборов.",
            spoken_text="Начинаю осмотр приборов.",
            visual_query="cassette recorder tape reels spinning vintage",
            speaker="character",
            visual_mode="instrument",
            scene_group="ch01_sc02_instrument",
            visual_params={"atmosphere": "interior"},
        ),
        ScriptSentence(
            sentence_index=3,
            raw_text="Смотрю на секундную стрелку командирских часов.",
            spoken_text="Смотрю на секундную стрелку командирских часов.",
            visual_query="close up stop watch ticking second hand",
            speaker="character",
            visual_mode="instrument",
            scene_group="ch01_sc03_instrument",
            visual_params={"atmosphere": "svema"},
        ),
        ScriptSentence(
            sentence_index=4,
            raw_text="Подключаю сигнальный провод к самописцу Н-349.",
            spoken_text="Подключаю сигнальный провод к самописцу Н-349.",
            visual_query="galvanometer pen drawing smooth line paper",
            speaker="character",
            visual_mode="instrument",
            scene_group="ch01_sc04_instrument",
            visual_params={"atmosphere": "interior"},
        ),
    ]
    script = ChapterScript(chapter_index=1, chapter_title="Test Hook & Subtypes", sentences=sentences)
    blocks = build_scene_plan(script)
    assert len(blocks) == 5
    assert blocks[0].subtype == "romanov_pit7_probe"
    assert blocks[1].subtype == "romanov_cabin_interior"
    assert blocks[2].subtype == "cassette_deck"
    assert blocks[3].subtype == "stopwatch"
    assert blocks[4].subtype == "seismograph_n349"


def test_photoreal_hardware_and_living_window_rain(tmp_path: Path):
    from src.evidence_renderer import render_dossier, render_instrument, render_topo_map
    from src.video_engine import _LivingSceneRenderer

    for mode, subtype in (
        ("instrument", "stopwatch"),
        ("instrument", "seismograph_n349"),
        ("instrument", "barograph"),
        ("dossier", "methane_vs_impact"),
        ("topo_map", "genshtab"),
    ):
        out_mp4 = tmp_path / f"{subtype}.mp4"
        if mode == "instrument":
            render_instrument(out_mp4, subtype, duration=0.4, params={"project_id": "mologa_wetlands_1994"}, fps=10)
        elif mode == "dossier":
            render_dossier(out_mp4, duration=0.4, params={"project_id": "mologa_wetlands_1994", "schematic": subtype}, fps=10)
        else:
            render_topo_map(out_mp4, duration=0.4, fps=10)
        assert out_mp4.exists() and out_mp4.stat().st_size > 4096
        assert "yuv420p(tv, bt709" in _ffmpeg_probe_stderr(out_mp4)

    plate = tmp_path / "win_plate.png"
    Image.new("RGB", (320, 180), (20, 24, 28)).save(plate)
    (tmp_path / "win_plate.plate_meta.json").write_text(
        json.dumps({
            "plate_name": "win_plate",
            "reference_resolution": [320, 180],
            "water_band_y": [0.5, 1.0],
            "water_band_x": [0.5, 1.0],
            "screen_quads": {"window_rain": {"points": [[20, 20], [140, 20], [140, 120], [20, 120]], "opacity": 0.4, "blend_mode": "screen"}},
        }),
        encoding="utf-8",
    )
    renderer = _LivingSceneRenderer(plate, target_res=(320, 180), atmosphere="interior", loop_seconds=2.0)
    f0 = renderer.render_scene_frame(0.0)
    f1 = renderer.render_scene_frame(0.5)
    assert f0.shape == (180, 320, 3)
    assert not np.array_equal(f0, f1)
