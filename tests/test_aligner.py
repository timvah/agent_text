"""Unit tests for deterministic mathematical alignment and dynamic ASS subtitles."""

import tempfile
from pathlib import Path
import unittest

from src.aligner import (
    AlignedSegment,
    AlignedWord,
    ChapterAlignment,
    align_words_acoustic,
    chunk_words,
    generate_ass,
    generate_srt,
    seconds_to_ass_time,
    seconds_to_srt_time,
    SUBTITLE_PRESETS,
)


class TestAlignerSubtitles(unittest.TestCase):
    """Tests for word alignment, ASS subtitle generator, and styling presets."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_seconds_to_ass_time(self):
        self.assertEqual(seconds_to_ass_time(0.0), "0:00:00.00")
        self.assertEqual(seconds_to_ass_time(1.234), "0:00:01.23")
        self.assertEqual(seconds_to_ass_time(65.50), "0:01:05.50")
        self.assertEqual(seconds_to_ass_time(3665.99), "1:01:05.99")

    def test_seconds_to_srt_time(self):
        self.assertEqual(seconds_to_srt_time(0.0), "00:00:00,000")
        self.assertEqual(seconds_to_srt_time(1.234), "00:00:01,234")
        self.assertEqual(seconds_to_srt_time(65.50), "00:01:05,500")

    def test_acoustic_word_alignment_bounds(self):
        text = "Двадцать четвертого октября 1994 года станция номер сорок два замолчала."
        seg_start = 10.0
        duration = 5.0

        words = align_words_acoustic(text, seg_start, duration)
        self.assertEqual(len(words), len(text.split()))

        self.assertAlmostEqual(words[0].start, seg_start, places=2)
        self.assertAlmostEqual(words[-1].end, seg_start + duration, places=2)

        # Monotonically increasing check
        for i in range(len(words) - 1):
            self.assertLessEqual(words[i].start, words[i].end)
            self.assertAlmostEqual(words[i].end, words[i + 1].start, places=2)

    def test_chunk_words_respects_limits_and_punctuation(self):
        words = [
            AlignedWord(word="Первое", start=0.0, end=0.5, duration=0.5),
            AlignedWord(word="второе,", start=0.5, end=1.0, duration=0.5),
            AlignedWord(word="третье", start=1.0, end=1.5, duration=0.5),
            AlignedWord(word="четвертое.", start=1.5, end=2.0, duration=0.5),
            AlignedWord(word="Пятое", start=2.0, end=2.5, duration=0.5),
            AlignedWord(word="шестое", start=2.5, end=3.0, duration=0.5),
        ]

        chunks = chunk_words(words, max_words=3)
        self.assertTrue(len(chunks) >= 2)
        # Check that no chunk exceeds max_words
        for c in chunks:
            self.assertLessEqual(len(c), 3)

    def test_generate_ass_file_content(self):
        segment = AlignedSegment(
            sentence_index=0,
            text="Осенние сумерки сгустились над болотом.",
            raw_text="Осенние сумерки сгустились над болотом.",
            start=0.0,
            end=4.0,
            duration=4.0,
            pause_after=0.4,
            words=align_words_acoustic("Осенние сумерки сгустились над болотом.", 0.0, 4.0),
        )

        alignment = ChapterAlignment(
            project_id="test_project",
            chapter_index=1,
            audio_file="audio.wav",
            total_duration=4.4,
            segments=[segment],
        )

        ass_path = self.output_dir / "chapter_01.ass"
        generate_ass(alignment, ass_path, style_preset="cinematic_gold")

        self.assertTrue(ass_path.exists())
        content = ass_path.read_text(encoding="utf-8")

        self.assertIn("[Script Info]", content)
        self.assertIn("[V4+ Styles]", content)
        self.assertIn("DynamicSub", content)
        self.assertIn("DejaVu Sans", content)
        # Check that highlight color is embedded
        gold_color = SUBTITLE_PRESETS["cinematic_gold"]["highlight_colour"]
        self.assertIn(gold_color, content)
        self.assertIn("Dialogue: 0,", content)

    def test_generate_ass_presets(self):
        presets = ["cinematic_gold", "cyber_cyan", "minimalist_pop", "electric_lime"]
        for p in presets:
            self.assertIn(p, SUBTITLE_PRESETS)
            cfg = SUBTITLE_PRESETS[p]
            self.assertTrue(cfg["highlight_colour"].startswith("&H"))
            self.assertTrue(cfg["primary_colour"].startswith("&H"))

    def test_generate_srt_backward_compatibility(self):
        segment = AlignedSegment(
            sentence_index=0,
            text="Первое предложение главы.",
            raw_text="Первое предложение главы.",
            start=0.0,
            end=3.0,
            duration=3.0,
            pause_after=0.5,
        )
        alignment = ChapterAlignment(
            project_id="test_project",
            chapter_index=1,
            audio_file="audio.wav",
            total_duration=3.5,
            segments=[segment],
        )
        srt_path = self.output_dir / "chapter_01.srt"
        generate_srt(alignment, srt_path)

        self.assertTrue(srt_path.exists())
        content = srt_path.read_text(encoding="utf-8")
        self.assertIn("00:00:00,000 --> 00:00:03,250", content)
        self.assertIn("Первое предложение главы.", content)


if __name__ == "__main__":
    unittest.main()
