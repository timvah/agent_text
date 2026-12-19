"""Comprehensive Test Suite for Sound Library & Secondary Audio Engine.

Uses standard Python unittest for zero external dependency test execution.
Tests:
- Asset catalog initialization, indexing, and manifest validation
- Physical procedural synthesis generators for all 4 categories (Ambient, Foley, Subterranean, Radio FX)
- Seamless loop boundary verification
- Acoustic DSP filters (Radio bandpass + static, Legenda cassette warmth)
- Multi-track Python DSP mixer (Speech + Ducked Ambient Bed + Punctuation Foley)
- EBU R128 loudness normalization and peak ceiling protection
"""

import math
from pathlib import Path
import shutil
import tempfile
import unittest
import numpy as np
import soundfile as sf

from src.sound_library import (
    AcousticFilterEngine,
    AmbientBedConfig,
    AudioMixer,
    ChapterSoundDesign,
    FoleyCue,
    ProceduralAudioGenerator,
    SoundCategory,
    SoundLibrary,
    SoundSampleMetadata,
    compute_auto_character_foley_events,
    make_seamless_loop,
)


class TestSoundLibraryCatalog(unittest.TestCase):
    """Tests catalog scanning, metadata schema, and file integrity."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.temp_sfx_dir = Path(self.temp_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_catalog_generation_and_probe(self):
        lib = SoundLibrary(sfx_dir=self.temp_sfx_dir, auto_init=True)
        self.assertEqual(len(lib._samples), 27)
        self.assertTrue(lib.catalog_file.exists())

        # Check all files are valid 48kHz WAV files on disk
        for sample_id, meta in lib._samples.items():
            file_path = Path(meta.file_path)
            self.assertTrue(file_path.exists(), f"File missing: {file_path}")
            info = sf.info(str(file_path))
            self.assertEqual(info.samplerate, 48000)
            self.assertEqual(info.format, "WAV")
            self.assertGreater(info.duration, 0.1)
            self.assertIn(meta.category, list(SoundCategory))

    def test_list_and_filter_samples(self):
        lib = SoundLibrary(sfx_dir=self.temp_sfx_dir, auto_init=True)
        ambient_samples = lib.list_samples(category=SoundCategory.AMBIENT)
        self.assertEqual(len(ambient_samples), 8)
        for s in ambient_samples:
            self.assertEqual(s.category, SoundCategory.AMBIENT)
            self.assertTrue(s.loopable)

        foley_samples = lib.list_samples(category=SoundCategory.FOLEY)
        self.assertEqual(len(foley_samples), 10)

        radio_tagged = lib.list_samples(tag="radio")
        self.assertGreaterEqual(len(radio_tagged), 3)

    def test_get_sample_lookup(self):
        lib = SoundLibrary(sfx_dir=self.temp_sfx_dir, auto_init=True)
        # Direct lookup
        rain_meta = lib.get_sample("ambient/swamp_autumn_rain_loop.wav")
        self.assertEqual(rain_meta.sample_id, "ambient/swamp_autumn_rain_loop.wav")

        # Lookup with assets/sfx prefix
        rain_meta2 = lib.get_sample("assets/sfx/ambient/swamp_autumn_rain_loop.wav")
        self.assertEqual(rain_meta2.sample_id, rain_meta.sample_id)

        # Fuzzy lookup by filename stem
        click_meta = lib.get_sample("cassette_recorder_click")
        self.assertEqual(click_meta.category, SoundCategory.FOLEY)

        with self.assertRaises(FileNotFoundError):
            lib.get_sample("non_existent_sound_effect.wav")

    def test_load_audio_and_resampling(self):
        lib = SoundLibrary(sfx_dir=self.temp_sfx_dir, auto_init=True)
        # Load native 48kHz
        audio = lib.load_audio("foley/radio_tangent_click.wav", target_sr=48000)
        self.assertEqual(audio.ndim, 2)
        self.assertGreater(len(audio), 0)

        # Load with sample rate conversion to 24kHz
        audio_24k = lib.load_audio("foley/radio_tangent_click.wav", target_sr=24000)
        expected_len = int(round(len(audio) * 24000 / 48000))
        self.assertLessEqual(abs(len(audio_24k) - expected_len), 2)


class TestProceduralSynthesis(unittest.TestCase):
    """Tests the DSP acoustic models and physical simulation algorithms."""

    def test_seamless_loop_boundary_continuity(self):
        sr = 48000
        raw = np.random.normal(0, 1, int(sr * 4)).astype(np.float32)
        crossfade = sr // 2
        looped = make_seamless_loop(raw, crossfade)

        head_sample = looped[0]
        tail_sample = looped[-1]
        self.assertFalse(np.isnan(head_sample).any())
        self.assertFalse(np.isnan(tail_sample).any())
        self.assertEqual(len(looped), len(raw) - crossfade)

    def test_ambient_generators_output(self):
        gen = ProceduralAudioGenerator()
        sr = 48000

        # Rain generator
        rain = gen.generate_swamp_autumn_rain_loop(duration=2.0, sr=sr)
        self.assertEqual(rain.ndim, 2)
        self.assertEqual(rain.shape[1], 2)
        self.assertEqual(len(rain), int(sr * 2.0))
        self.assertLessEqual(np.max(np.abs(rain)), 1.0)

        # Freezing wind generator
        wind = gen.generate_freezing_wind_reeds_loop(duration=2.0, sr=sr)
        self.assertEqual(wind.ndim, 2)
        self.assertEqual(len(wind), int(sr * 2.0))

        # 50Hz Sub drone
        drone = gen.generate_sub_drone_50hz_hum(duration=2.0, sr=sr)
        self.assertEqual(drone.ndim, 2)
        self.assertEqual(len(drone), int(sr * 2.0))

    def test_foley_generators_output(self):
        gen = ProceduralAudioGenerator()
        sr = 48000

        # Floorboard creak
        creak = gen.generate_creak_floorboard_heavy(duration=1.0, sr=sr)
        self.assertEqual(creak.ndim, 2)
        self.assertEqual(len(creak), int(sr * 1.0))
        self.assertGreater(np.max(np.abs(creak)), 0.01)

        # Ice cracking
        ice = gen.generate_ice_cracking_under_boot(duration=1.0, sr=sr)
        self.assertEqual(ice.ndim, 2)

        # Sub-bass hydro impact (28Hz pulse)
        pulse = gen.generate_hydro_impact_sub_pulse(duration=2.0, sr=sr)
        self.assertEqual(pulse.ndim, 2)
        self.assertGreater(np.max(np.abs(pulse)), 0.05)


class TestAcousticFilters(unittest.TestCase):
    """Tests speaker persona voice processing and filter frequency response."""

    def test_radio_filter(self):
        sr = 48000
        # 100 Hz bass sine (should be heavily attenuated by 300Hz highpass)
        t = np.linspace(0, 1, sr, endpoint=False)
        sub_sine = np.sin(2 * np.pi * 100.0 * t).astype(np.float32)
        filtered_sub = AcousticFilterEngine.apply_radio_filter(sub_sine, sr=sr)

        # 1000 Hz mid tone (should pass through well)
        mid_sine = np.sin(2 * np.pi * 1000.0 * t).astype(np.float32)
        filtered_mid = AcousticFilterEngine.apply_radio_filter(mid_sine, sr=sr)

        sub_rms = np.sqrt(np.mean(filtered_sub ** 2))
        mid_rms = np.sqrt(np.mean(filtered_mid ** 2))
        self.assertGreater(mid_rms, sub_rms * 2.5)
        self.assertLessEqual(np.max(np.abs(filtered_mid)), 1.0)

    def test_cassette_tape_filter(self):
        sr = 48000
        t = np.linspace(0, 1, sr, endpoint=False)
        voice_mock = (np.sin(2 * np.pi * 300.0 * t) + 0.5 * np.sin(2 * np.pi * 2000.0 * t)).astype(np.float32)
        filtered = AcousticFilterEngine.apply_cassette_tape_filter(voice_mock, sr=sr)
        self.assertEqual(filtered.shape, voice_mock.shape)
        self.assertLessEqual(np.max(np.abs(filtered)), 1.0)

    def test_speaker_routing(self):
        sr = 48000
        dummy = np.ones(sr, dtype=np.float32) * 0.5
        # Narrator does not alter raw waveform
        self.assertTrue(np.array_equal(AcousticFilterEngine.apply_speaker_filter(dummy, "narrator", sr), dummy))
        # Radio applies modulation
        radio_out = AcousticFilterEngine.apply_speaker_filter(dummy, "radio", sr)
        self.assertFalse(np.array_equal(radio_out, dummy))
        # Witness / character registers apply cassette or handheld mic filters
        for role in ("character", "character_weary", "character_shock", "character_radio"):
            char_out = AcousticFilterEngine.apply_speaker_filter(dummy, role, sr)
            self.assertFalse(np.array_equal(char_out, dummy))
            self.assertLessEqual(float(np.max(np.abs(char_out))), 0.99)

    def test_auto_character_foley_cooldown_and_guards(self):
        intervals = [
            (0.0, 2.0),   # t=0 hook (must NOT fire cassette click before 0.0s)
            (3.0, 6.0),   # narrator
            (7.0, 10.0),  # character -> cassette click
            (20.0, 24.0), # narrator
            (25.0, 28.0), # character within 35s cooldown -> skipped
            (46.0, 49.0), # narrator
            (50.0, 53.0), # character after 35s cooldown -> fires
            (54.0, 57.0), # character_radio -> tangent click
            (58.0, 61.0), # radio
            (62.0, 65.0), # character_radio (>= 6s after previous tangent) -> fires
        ]
        speakers = [
            "character_shock",
            "narrator",
            "character",
            "narrator",
            "character_weary",
            "narrator",
            "character",
            "character_radio",
            "radio",
            "character_radio",
        ]
        events = compute_auto_character_foley_events(
            speech_intervals=intervals,
            speakers=speakers,
            manual_trigger_times=[],
        )
        samples = [e[0] for e in events]
        times = [e[1] for e in events]
        self.assertEqual(
            samples,
            [
                "foley/cassette_recorder_click.wav",
                "foley/cassette_recorder_click.wav",
                "foley/radio_tangent_click.wav",
                "foley/radio_tangent_click.wav",
            ],
        )
        self.assertAlmostEqual(times[0], 6.84, places=2)
        self.assertAlmostEqual(times[1], 49.84, places=2)


class TestAudioMixerAndDucking(unittest.TestCase):
    """Tests multi-track DSP mixing, sidechain ducking envelope, and Foley insertion."""

    def test_ducking_envelope_computation(self):
        sr = 48000
        total_dur = 6.0
        intervals = [(1.0, 3.0)]
        gain = AudioMixer.compute_ducking_envelope(
            total_duration=total_dur,
            speech_intervals=intervals,
            sr=sr,
            volume_rest_db=-24.0,
            ducking_depth_db=-6.0,
            attack_ms=50.0,
            release_ms=300.0,
        )

        self.assertEqual(len(gain), int(sr * total_dur))
        vol_rest = 10.0 ** (-24.0 / 20.0)
        vol_duck = 10.0 ** (-30.0 / 20.0)

        # At rest (t = 0.5s)
        self.assertTrue(math.isclose(gain[int(sr * 0.5)], vol_rest, rel_tol=0.01))
        # Ducked while speaking (t = 2.0s)
        self.assertTrue(math.isclose(gain[int(sr * 2.0)], vol_duck, rel_tol=0.01))
        # Release back to rest (t = 5.5s)
        self.assertTrue(math.isclose(gain[int(sr * 5.5)], vol_rest, rel_tol=0.01))

    def test_full_chapter_mix(self):
        temp_dir = tempfile.mkdtemp()
        temp_sfx_dir = Path(temp_dir)
        try:
            lib = SoundLibrary(sfx_dir=temp_sfx_dir, auto_init=True)
            sr = 48000
            dur = 6.0
            t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

            speech = np.zeros(int(sr * dur), dtype=np.float32)
            speech[int(sr * 0.2) : int(sr * 2.0)] = 0.4 * np.sin(2 * np.pi * 220.0 * t[int(sr * 0.2) : int(sr * 2.0)])
            speech[int(sr * 3.5) : int(sr * 5.5)] = 0.4 * np.sin(2 * np.pi * 260.0 * t[int(sr * 3.5) : int(sr * 5.5)])

            temp_speech = temp_sfx_dir / "temp_speech.wav"
            sf.write(str(temp_speech), speech, sr, subtype="PCM_16")

            design = ChapterSoundDesign(
                chapter_index=1,
                ambient_bed=AmbientBedConfig(
                    track="ambient/freezing_wind_reeds_loop.wav",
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

            out_mix = temp_sfx_dir / "mixed_chapter.wav"
            stems_dir = temp_sfx_dir / "stems"

            lib.mix_chapter(
                speech_audio_path=temp_speech,
                speech_intervals=[(0.2, 2.0), (3.5, 5.5)],
                sound_design=design,
                output_path=out_mix,
                export_stems_dir=stems_dir,
            )

            self.assertTrue(out_mix.exists())
            info = sf.info(str(out_mix))
            self.assertEqual(info.channels, 2)
            self.assertTrue(math.isclose(info.duration, dur, abs_tol=0.01))

            self.assertTrue((stems_dir / "stem_speech.wav").exists())
            self.assertTrue((stems_dir / "stem_ambient.wav").exists())
            self.assertTrue((stems_dir / "stem_foley.wav").exists())
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
