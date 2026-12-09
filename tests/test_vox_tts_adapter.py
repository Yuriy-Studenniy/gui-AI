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
    def test_speaks_completed_chunks_through_v6_pygame_mixer(self):
        import io
        import wave
        from types import SimpleNamespace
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

        class FakeSound:
            def get_length(self):
                return 0.1

        class FakeChannel:
            def __init__(self, number):
                self.number = number
                self.played = []
                self.stopped = False

            def get_busy(self):
                return False

            def play(self, sound):
                self.played.append(sound)

            def stop(self):
                self.stopped = True

        class FakeMixer:
            def __init__(self):
                self.channel = None
                self.audio_formats = []

            def get_init(self):
                return (48000, -16, 1)

            def get_num_channels(self):
                return 8

            def Channel(self, number):
                self.channel = FakeChannel(number)
                return self.channel

            def Sound(self, *, file):
                self.assert_wave = True
                with wave.open(file, "rb") as wav_file:
                    self.audio_formats.append((
                        wav_file.getframerate(),
                        wav_file.getnchannels(),
                        wav_file.getsampwidth(),
                        wav_file.getnframes(),
                    ))
                return FakeSound()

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
        fake_mixer = FakeMixer()
        fake_pygame = SimpleNamespace(mixer=fake_mixer)
        client.stream_speak(
            "Первое предложение. Второе предложение! Третье?",
            pygame_module=fake_pygame,
        )

        self.assertEqual(len(calls), 2)
        self.assertTrue(all(call[0] == "POST" and call[1] == "/v1/speak" for call in calls))
        self.assertEqual(
            [call[2]["text"] for call in calls],
            ["Первое предложение. Второе предложение!", "Третье?"],
        )
        self.assertTrue(all(call[2]["profile"] == "test_profile" for call in calls))
        self.assertTrue(all(call[2]["voice_id"] == "voice_a" for call in calls))
        self.assertEqual(fake_mixer.channel.number, 7)
        self.assertEqual(len(fake_mixer.channel.played), 2)
        self.assertEqual(fake_mixer.audio_formats, [
            (24000, 1, 2, 2400),
            (24000, 1, 2, 2400),
        ])
        self.assertTrue(all(response.closed for response in responses))


if __name__ == "__main__":
    unittest.main()
