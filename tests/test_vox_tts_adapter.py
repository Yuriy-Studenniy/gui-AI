import unittest

from vox_tts_adapter import estimate_sentence_timings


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


if __name__ == "__main__":
    unittest.main()
