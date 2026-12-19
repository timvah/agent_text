"""Unit tests for Phase 2 Character Emotional Range, Voice Resolution, and Clip Caching."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.config_loader import load_settings
from src.drafter import (
    CHARACTER_SPEAKERS,
    VALID_SPEAKERS,
    ChapterScript,
    ScriptSentence,
    is_character_speaker,
    normalize_speaker,
)
from src.sound_library import AmbientBedConfig, ChapterSoundDesign, SoundLibrary
from src.voice_engine import (
    VoiceEngine,
    get_speaker_prosody_profile,
    resolve_speaker_voice,
)


class TestPhase2CharacterSystem(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.settings = load_settings()

    def tearDown(self):
        self.tmp.cleanup()

    def test_speaker_normalization_and_character_helper(self):
        for spk in VALID_SPEAKERS:
            self.assertEqual(normalize_speaker(spk), spk)
        for char_spk in CHARACTER_SPEAKERS:
            self.assertTrue(is_character_speaker(char_spk))
        self.assertFalse(is_character_speaker("narrator"))
        self.assertFalse(is_character_speaker("radio"))
        self.assertEqual(normalize_speaker("engineer_shock"), "character_shock")
        self.assertEqual(normalize_speaker("unknown_role"), "narrator")

    def test_resolve_speaker_voice_fallback_and_override(self):
        v_dir = self.root / "voices"
        v_dir.mkdir(parents=True, exist_ok=True)
        sr = 24000
        tone = np.zeros(sr, dtype=np.float32)
        sf.write(str(v_dir / "engineer.wav"), tone, sr, subtype="PCM_16")
        (v_dir / "engineer.txt").write_text("базовая фраза", encoding="utf-8")

        # When engineer_shock.wav is absent, falls back cleanly to engineer.wav
        wav_fb, txt_fb = resolve_speaker_voice("character_shock", self.settings, voices_dir=v_dir)
        self.assertEqual(wav_fb.name, "engineer.wav")
        self.assertEqual(txt_fb, "базовая фраза")

        # When engineer_shock.wav exists, resolves directly to it
        sf.write(str(v_dir / "engineer_shock.wav"), tone, sr, subtype="PCM_16")
        (v_dir / "engineer_shock.txt").write_text("срочная фраза!", encoding="utf-8")
        wav_sh, txt_sh = resolve_speaker_voice("character_shock", self.settings, voices_dir=v_dir)
        self.assertEqual(wav_sh.name, "engineer_shock.wav")
        self.assertEqual(txt_sh, "срочная фраза!")

    def test_prosody_profiles_bypass_slow_tempo_for_shock(self):
        shock_tempo, shock_params = get_speaker_prosody_profile("character_shock", self.settings)
        weary_tempo, weary_params = get_speaker_prosody_profile("character_weary", self.settings)
        narr_tempo, narr_params = get_speaker_prosody_profile("narrator", self.settings)

        self.assertGreater(shock_tempo, 1.0)
        self.assertIn("temperature", shock_params)
        self.assertLess(weary_tempo, 0.95)
        self.assertIn("subtalker_temperature", weary_params)
        self.assertEqual(narr_tempo, self.settings.tts_tempo)
        self.assertEqual(narr_params, {})

    def test_clip_content_hash_cache_hit_and_invalidation(self):
        engine = VoiceEngine(settings=self.settings, mock=True)
        clip_path = self.root / "clips" / "clip_000.wav"
        sent = ScriptSentence(
            sentence_index=0,
            raw_text="Что за чертовщина!",
            spoken_text="Что за чертовщина!",
            speaker="character_shock",
            pause_after_seconds=0.25,
        )

        meta1 = engine.synthesize_sentence(sent, clip_path)
        self.assertTrue(clip_path.exists())
        self.assertTrue(clip_path.with_suffix(".meta.json").exists())
        mtime1 = clip_path.stat().st_mtime_ns

        # Identical sentence & speaker hits cache without rewriting WAV
        meta2 = engine.synthesize_sentence(sent, clip_path)
        self.assertEqual(clip_path.stat().st_mtime_ns, mtime1)
        self.assertAlmostEqual(meta1.duration_seconds, meta2.duration_seconds, places=3)

        # Changing speaker invalidates cache and re-synthesizes
        sent_changed = sent.model_copy(update={"speaker": "character_weary"})
        engine.synthesize_sentence(sent_changed, clip_path)
        sidecar = json.loads(clip_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(sidecar["speaker"], "character_weary")

    def test_synthesize_chapter_with_all_character_registers_and_sfx(self):
        sfx_dir = self.root / "sfx"
        SoundLibrary(sfx_dir=sfx_dir, auto_init=True)
        self.settings.sfx_dir = sfx_dir

        script = ChapterScript(
            chapter_index=1,
            chapter_title="Test Soul Chapter",
            sentences=[
                ScriptSentence(
                    sentence_index=0,
                    raw_text="Слышишь? Там внизу что-то работает.",
                    spoken_text="Слышишь? Там внизу что-то работает.",
                    speaker="character_shock",
                    pause_after_seconds=0.25,
                ),
                ScriptSentence(
                    sentence_index=1,
                    raw_text="В бараке пахло сырым мхом и керосином.",
                    spoken_text="В бараке пахло сырым мхом и керосином.",
                    speaker="narrator",
                    pause_after_seconds=0.4,
                ),
                ScriptSentence(
                    sentence_index=2,
                    raw_text="Генератор заглох... ладно, пишем на ленту.",
                    spoken_text="Генератор заглох... ладно, пишем на ленту.",
                    speaker="character_weary",
                    pause_after_seconds=0.5,
                ),
                ScriptSentence(
                    sentence_index=3,
                    raw_text="Север-четыре, я Маяк-сорок два, приём.",
                    spoken_text="Север-четыре, я Маяк-сорок два, приём.",
                    speaker="character_radio",
                    pause_after_seconds=0.4,
                ),
                ScriptSentence(
                    sentence_index=4,
                    raw_text="Маяк-сорок два, слышу вас на тройку.",
                    spoken_text="Маяк-сорок два, слышу вас на тройку.",
                    speaker="radio",
                    pause_after_seconds=0.4,
                ),
            ],
        )

        engine = VoiceEngine(settings=self.settings, mock=True)
        audio_dir = self.root / "ch01" / "audio"
        design = ChapterSoundDesign(
            chapter_index=1,
            ambient_bed=AmbientBedConfig(track="ambient/swamp_autumn_rain_loop.wav"),
            foley_cues=[],
        )
        manifest = engine.synthesize_chapter(script, audio_dir, sound_design=design)
        self.assertEqual(len(manifest.clips), 5)
        self.assertTrue((audio_dir / "audio_mastered.wav").exists())
        self.assertTrue((audio_dir / "audio_mastered_with_sfx.wav").exists())


if __name__ == "__main__":
    unittest.main()
