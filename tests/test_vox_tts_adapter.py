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



class VoxHttpChunkStreamingTests(unittest.TestCase):
    def test_speaks_chunks_through_reused_output_queue(self):
        from threading import Event
        from unittest.mock import patch
        from vox_tts_adapter import VoxTTSClient

        class FakeProcess:
            def poll(self):
                return None

        class FakeResponse:
            def __init__(self):
                self.headers = {"X-Vox-Sample-Rate": "24000"}
                self.closed = False

            def iter_content(self, chunk_size):
                self.assert_chunk_size = chunk_size
                yield b"\\x00\\x00" * 2400

            def close(self):
                self.closed = True

        class FakePlayer:
            instances = []

            def __init__(self, sample_rate, sounddevice_module=None):
                self.sample_rate = sample_rate
                self._received_samples = 0
                self._started_event = Event()
                self.start_calls = 0
                self.finish_calls = 0
                self.abort_calls = 0
                self.pushed = []
                type(self).instances.append(self)

            def push(self, data):
                self.pushed.append(data)
                self._received_samples += len(data) // 2

            def _start_stream(self):
                self.start_calls += 1
                self._started_event.set()

            def finish_input(self):
                self.finish_calls += 1

            def abort(self):
                self.abort_calls += 1

        client = VoxTTSClient()
        client._started = True
        client.process = FakeProcess()
        client.selected_profile = "test_profile"
        client.selected_voice_id = "voice_a"

        responses = []
        calls = []

        def fake_request(method, path, payload=None, **kwargs):
            calls.append((method, path, payload, kwargs))
            response = FakeResponse()
            responses.append(response)
            return response

        client._request = fake_request
        FakePlayer.instances.clear()
        with patch("vox_tts_adapter._PCM16OutputQueue", FakePlayer):
            client.stream_speak("Первое предложение. Второе предложение! Третье?")

        self.assertEqual(len(calls), 2)
        self.assertTrue(all(call[0] == "POST" and call[1] == "/v1/speak" for call in calls))
        self.assertEqual(
            [call[2]["text"] for call in calls],
            ["Первое предложение. Второе предложение!", "Третье?"],
        )
        self.assertTrue(all(call[2]["profile"] == "test_profile" for call in calls))
        self.assertTrue(all(call[2]["voice_id"] == "voice_a" for call in calls))
        self.assertEqual(len(FakePlayer.instances), 1)
        self.assertEqual(FakePlayer.instances[0].finish_calls, 1)
        self.assertEqual(FakePlayer.instances[0].start_calls, 1)
        self.assertTrue(all(response.closed for response in responses))


if __name__ == "__main__":
    unittest.main()
