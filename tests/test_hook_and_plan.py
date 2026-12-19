import tempfile
from pathlib import Path

import numpy as np

from src.aligner import AlignedSegment, ChapterAlignment, generate_ass
from src.config_loader import load_settings
from src.drafter import ChapterScript, ScriptSentence
from src.sound_library import (
    AmbientBedConfig,
    AudioMixer,
    ChapterSoundDesign,
    FoleyCue,
    ProceduralAudioGenerator,
    SoundLibrary,
)
from src.video_engine import compute_segment_cache_hash
from src.visual_director import build_scene_plan
from src.voice_engine import VoiceEngine


def test_transition_sfx_generators():
    sr = 48000
    for fn in (
        ProceduralAudioGenerator.generate_tape_rewind_burst,
        ProceduralAudioGenerator.generate_sub_riser_sweep,
        ProceduralAudioGenerator.generate_film_splice_pop,
        ProceduralAudioGenerator.generate_crt_power_drop,
    ):
        arr = fn(sr=sr)
        assert arr.ndim == 2 and arr.shape[1] == 2
        assert len(arr) > 0
        assert np.max(np.abs(arr)) > 0.01


def test_audio_mixer_mute_windows_and_ambient_override():
    sr = 48000
    dur = 4.0
    n = int(sr * dur)
    t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
    speech = 0.3 * np.sin(2 * np.pi * 220.0 * t)
    ambient = 0.2 * np.ones((sr, 2), dtype=np.float32)
    override = 0.4 * np.ones((sr, 2), dtype=np.float32)

    mixed, stems = AudioMixer.mix_chapter_audio(
        speech_audio=speech,
        speech_sr=sr,
        speech_intervals=[(0.2, 1.5), (2.5, 3.8)],
        ambient_audio=ambient,
        ambient_config=AmbientBedConfig(track="ambient/swamp_autumn_rain_loop.wav"),
        mute_windows=[(1.6, 2.3)],
        ambient_overrides=[(0.0, 1.6, override, -16.0)],
    )
    i0 = int(1.65 * sr)
    i1 = int(2.25 * sr)
    assert np.all(mixed[i0:i1] == 0.0)
    assert np.all(stems["speech"][i0:i1] == 0.0)
    assert np.all(stems["ambient"][i0:i1] == 0.0)
    assert np.all(stems["foley"][i0:i1] == 0.0)


def test_foley_cue_trigger_at_zero_seconds(tmp_path):
    lib = SoundLibrary(sfx_dir=tmp_path / "sfx")
    sr = 48000
    speech = np.zeros(sr * 2, dtype=np.float32)
    speech_wav = tmp_path / "speech.wav"
    import soundfile as sf

    sf.write(str(speech_wav), speech, sr, subtype="PCM_16")
    out_wav = tmp_path / "mixed.wav"
    design = ChapterSoundDesign(
        chapter_index=1,
        foley_cues=[
            FoleyCue(
                cue_id="t0_hit",
                trigger_at_seconds=0.0,
                sample="transition/film_splice_pop.wav",
                volume_db=-6.0,
            )
        ],
    )
    lib.mix_chapter(
        speech_audio_path=speech_wav,
        speech_intervals=[(0.5, 1.5)],
        sound_design=design,
        output_path=out_wav,
    )
    data, _ = sf.read(str(out_wav), dtype="float32")
    assert np.max(np.abs(data[: int(0.1 * sr)])) > 0.01


def test_voice_engine_hook_silent_beat_and_tempo_bypass(tmp_path):
    settings = load_settings()
    engine = VoiceEngine(settings=settings, mock=True)
    silent_sent = ScriptSentence(
        sentence_index=0,
        raw_text="[BLACKOUT]",
        spoken_text="",
        visual_query="blackout",
        pause_after_seconds=0.70,
        speaker="narrator",
        scene_group="ch01_hook_blackout",
        visual_params={"fx_profile": "hook_blackout"},
    )
    meta = engine.synthesize_sentence(silent_sent, tmp_path / "clip_000.wav")
    assert meta.duration_seconds <= 0.02
    assert abs((meta.duration_seconds + meta.pause_after_seconds) - 0.70) < 0.02


def test_visual_director_hook_fx_and_instrument_run_break():
    sents = [
        ScriptSentence(
            sentence_index=0,
            raw_text="Слышишь?!",
            spoken_text="Слышишь?!",
            visual_query="probe",
            pause_after_seconds=0.1,
            speaker="character_shock",
            visual_mode="atmospheric_plate",
            scene_group="ch01_hook_probe",
            visual_params={"subtype": "romanov_pit7_probe", "fx_profile": "hook_impact"},
        ),
        ScriptSentence(
            sentence_index=1,
            raw_text="[BLACKOUT]",
            spoken_text="",
            visual_query="blackout",
            pause_after_seconds=0.7,
            speaker="narrator",
            visual_mode="atmospheric_plate",
            scene_group="ch01_hook_blackout",
            visual_params={"subtype": "hook_blackout", "fx_profile": "hook_blackout"},
        ),
    ]
    # Add 8 long radio sentences (~80s total) to verify instrument-run breaking
    for idx in range(2, 10):
        sents.append(
            ScriptSentence(
                sentence_index=idx,
                raw_text="Приём, база, на частоте три тысячи сто восемьдесят пять килогерц снова фиксируем странный импульс.",
                spoken_text="Приём, база, на частоте три тысячи сто восемьдесят пять килогерц снова фиксируем странный импульс.",
                visual_query="shortwave radio transceiver",
                pause_after_seconds=5.0,
                speaker="radio" if idx % 2 == 0 else "character_radio",
                visual_mode="instrument",
                visual_params={"subtype": "radio_transceiver"},
            )
        )

    script = ChapterScript(chapter_index=1, chapter_title="Test", sentences=sents)
    blocks = build_scene_plan(script, max_scene_duration=24.0)
    assert blocks[0].params.get("fx_profile") == "hook_impact"
    assert blocks[1].params.get("fx_profile") == "hook_blackout"

    # Ensure long instrument run was broken by at least one atmospheric_plate cutaway
    post_hook_modes = [b.visual_mode for b in blocks[2:]]
    assert "atmospheric_plate" in post_hook_modes


def test_cache_hash_fx_profile_and_ass_suppression(tmp_path):
    dummy = tmp_path / "plate.jpg"
    dummy.write_bytes(b"12345")
    h1 = compute_segment_cache_hash(dummy, 48, 24, (1920, 1080), "zoom_in", "atmospheric_plate", "mist", "libx264", "ch01_hook_probe", fx_profile="hook_impact")
    h2 = compute_segment_cache_hash(dummy, 48, 24, (1920, 1080), "zoom_in", "atmospheric_plate", "mist", "libx264", "ch01_hook_probe", fx_profile="hook_glitch_out")
    assert h1 != h2

    alignment = ChapterAlignment(
        project_id="test",
        chapter_index=1,
        audio_file="test.wav",
        total_duration=4.0,
        segments=[
            AlignedSegment(sentence_index=0, text="Слышишь?!", raw_text="Слышишь?!", start=0.0, end=1.0, duration=1.0, pause_after=0.1, fx_profile="hook_impact"),
            AlignedSegment(sentence_index=1, text="", raw_text="[BLACKOUT]", start=1.1, end=1.11, duration=0.01, pause_after=0.69, fx_profile="hook_blackout"),
            AlignedSegment(sentence_index=2, text="", raw_text="[TIMECARD]", start=1.8, end=1.81, duration=0.01, pause_after=2.19, fx_profile="hook_timecard"),
        ],
    )
    ass_file = tmp_path / "test.ass"
    generate_ass(alignment, ass_file)
    content = ass_file.read_text(encoding="utf-8")
    assert "Слышишь" in content
    assert "BLACKOUT" not in content
    assert "TIMECARD" not in content
