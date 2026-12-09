import unittest

from vox_tts_adapter import estimate_sentence_timings, split_tts_text


class VoxSentenceTimingTests(unittest.TestCase):
    def test_empty_input_returns_empty_list(self):
        self.assertEqual(estimate_sentence_timings([], 1200), [])

    def test_timing_covers_full_audio_duration(self):
        sentences = ["Привет.", "Это вторая фраза!"]
        result = estimate_sentence_timings(sentences, 2400)

        self.assertEqual([item["text"] for item in result], sentences)
        self.assertEqual(result[0]["start_ms"], 0)
        self.assertEqual(result[-1]["start_ms"] + result[-1]["duration_ms"], 2400)
        self.assertTrue(all(item["duration_ms"] >= 0 for item in result))

    def test_single_sentence_uses_full_duration(self):
        result = estimate_sentence_timings(["Одна фраза."], 937)
        self.assertEqual(result, [{
            "text": "Одна фраза.",
            "start_ms": 0,
            "duration_ms": 937,
        }])


class VoxDuplexChunkingTests(unittest.TestCase):
    def test_groups_two_complete_sentences_per_chunk(self):
        text = "Первое предложение. Второе предложение! Третье? Четвёртое…"
        self.assertEqual(
            split_tts_text(text),
            ["Первое предложение. Второе предложение!", "Третье? Четвёртое…"],
        )

    def test_preserves_closing_quotes_with_sentence(self):
        text = 'Она сказала: "Готово!" Потом вышла. Ещё факт.'
        self.assertEqual(
            split_tts_text(text),
            ['Она сказала: "Готово!" Потом вышла.', "Ещё факт."],
        )

    def test_does_not_split_decimal_numbers(self):
        text = "Значение 3.14 верное. Следующее предложение."
        self.assertEqual(
            split_tts_text(text),
            ["Значение 3.14 верное. Следующее предложение."],
        )

    def test_newlines_are_safe_chunk_boundaries(self):
        self.assertEqual(
            split_tts_text("Первый пункт\nВторой пункт\nТретий пункт"),
            ["Первый пункт Второй пункт", "Третий пункт"],
        )

    def test_custom_sentence_count(self):
        text = "Раз. Два. Три."
        self.assertEqual(
            split_tts_text(text, max_sentences=1),
            ["Раз.", "Два.", "Три."],
        )

    def test_empty_text_returns_no_chunks(self):
        self.assertEqual(split_tts_text("  "), [])


if __name__ == "__main__":
    unittest.main()
