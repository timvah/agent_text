"""Unit tests for the Hybrid Evidence Desk, Svema subtitles, and VisualDirector."""

import tempfile
from pathlib import Path
import unittest

from src.aligner import AlignedSegment, ChapterAlignment, SUBTITLE_PRESETS, generate_ass
from src.drafter import ChapterScript, ScriptSentence
from src.evidence_renderer import render_dossier, render_instrument, render_topo_map
from src.video_engine import build_svema_post_filter
from src.visual_director import VisualDirector, build_scene_plan


class TestVisualDirectorAndEvidence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_scene_plan_groups_consecutive_sentences(self):
        script = ChapterScript(
            chapter_index=1,
            chapter_title="Test Chapter",
            sentences=[
                ScriptSentence(
                    sentence_index=0,
                    raw_text="Осенние сумерки накрыли торфяное болото.",
                    spoken_text="Осенние сумерки накрыли торфяное болото.",
                    visual_query="autumn peat bog dense mist",
                    speaker="narrator",
                ),
                ScriptSentence(
                    sentence_index=1,
                    raw_text="Вокруг простирались моховые топи под холодным дождем.",
                    spoken_text="Вокруг простирались моховые топи под холодным дождем.",
                    visual_query="vast wetland autumn rain",
                    speaker="narrator",
                ),
                ScriptSentence(
                    sentence_index=2,
                    raw_text="Север-четыре, я Маяк-сорок два, прием.",
                    spoken_text="Север-четыре, я Маяк-сорок два, приём.",
                    visual_query="radio transmitter dials",
                    speaker="character",
                ),
                ScriptSentence(
                    sentence_index=3,
                    raw_text="Маяк-сорок два, слышу вас на тройку.",
                    spoken_text="Маяк-сорок два, слышу вас на тройку.",
                    visual_query="female radio dispatcher",
                    speaker="radio",
                ),
            ],
        )
        blocks = build_scene_plan(script)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].visual_mode, "atmospheric_plate")
        self.assertEqual(blocks[0].sentence_indices, [0, 1])
        self.assertEqual(blocks[1].visual_mode, "instrument")
        self.assertEqual(blocks[1].subtype, "radio_transceiver")
        self.assertEqual(blocks[1].sentence_indices, [2, 3])

    def test_scene_plan_groups_character_radio_and_shock_on_transceiver(self):
        script = ChapterScript(
            chapter_index=1,
            chapter_title="Radio Tension",
            sentences=[
                ScriptSentence(
                    sentence_index=0,
                    raw_text="Север-четыре, я Маяк-сорок два, приём.",
                    spoken_text="Север-четыре, я Маяк-сорок два, приём.",
                    visual_query="radio transmitter dials",
                    speaker="character_radio",
                ),
                ScriptSentence(
                    sentence_index=1,
                    raw_text="Маяк-сорок два, слышу вас на тройку.",
                    spoken_text="Маяк-сорок два, слышу вас на тройку.",
                    visual_query="female radio dispatcher",
                    speaker="radio",
                ),
                ScriptSentence(
                    sentence_index=2,
                    raw_text="Здесь работает принудительный механический импульс!",
                    spoken_text="Здесь работает принудительный механический импульс!",
                    visual_query="radio oscilloscope waveform",
                    speaker="character_shock",
                ),
            ],
        )
        blocks = build_scene_plan(script)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].subtype, "radio_transceiver")
        self.assertEqual(blocks[0].sentence_indices, [0, 1, 2])
        self.assertEqual([sp[2] for sp in blocks[0].params["speaker_spans"]], [
            "character_radio",
            "radio",
            "character_shock",
        ])

    def test_evidence_renderers_produce_valid_mp4s(self):
        topo = render_topo_map(self.out / "topo.mp4", duration=0.5)
        baro = render_instrument(self.out / "baro.mp4", "barograph", duration=0.5)
        dos = render_dossier(self.out / "dos.mp4", duration=0.5)
        for p in (topo, baro, dos):
            self.assertTrue(p.exists())
            self.assertGreater(p.stat().st_size, 4096)

    def test_documentary_svema_subtitle_preset_non_uppercase(self):
        self.assertIn("documentary_svema", SUBTITLE_PRESETS)
        seg = AlignedSegment(
            sentence_index=0,
            text="Проверка документальных титров.",
            raw_text="Проверка документальных титров.",
            start=0.0,
            end=2.5,
            duration=2.5,
        )
        aln = ChapterAlignment(
            project_id="test",
            chapter_index=1,
            audio_file="a.wav",
            total_duration=2.9,
            segments=[seg],
        )
        ass_path = generate_ass(aln, self.out / "sub.ass", style_preset="documentary_svema")
        txt = ass_path.read_text(encoding="utf-8")
        self.assertIn("Проверка", txt)
        self.assertNotIn("ПРОВЕРКА", txt)

    def test_svema_post_filter_modes(self):
        f_ext = build_svema_post_filter(12.0, atmosphere="rain", visual_mode="atmospheric_plate")
        f_ev = build_svema_post_filter(12.0, atmosphere="interior", visual_mode="instrument")
        self.assertIn("vignette=", f_ext)
        self.assertIn("noise=alls=6", f_ext)
        self.assertIn("noise=alls=3", f_ev)


if __name__ == "__main__":
    unittest.main()
