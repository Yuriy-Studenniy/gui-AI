import unittest

from vox_tts_adapter import DEFAULT_MODEL_NAME, estimate_sentence_timings, split_tts_text, VoxTTSClient, _DuplexUnavailable, _PygamePCMStreamPlayer


class VoxModelDefaultTests(unittest.TestCase):
    def test_defaults_to_qwen_06b_base_q8(self):
        self.assertEqual(DEFAULT_MODEL_NAME, "Qwen3-TTS-0.6B-Base-Q8.tmod")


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

        class FakeProcess:
            def poll(self):
                return None

        class FakeResponse:
            def __init__(self):
                self.headers = {"X-Vox-Sample-Rate": "24000"}
                self.closed = False

            def iter_content(self, chunk_size):
                self.assert_chunk_size = chunk_size
                yield b"\x00\x00" * 2400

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
        with patch(
            "vox_tts_adapter._LocalWebSocket",
            side_effect=_DuplexUnavailable("test: endpoint unavailable"),
        ):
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


class VoxDuplexStreamingTests(unittest.TestCase):
    def test_speaks_full_reply_in_one_duplex_session(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch

        class FakeProcess:
            def poll(self):
                return None

        class FakeChannel:
            def __init__(self, number):
                self.number = number
                self.stopped = False

            def stop(self):
                self.stopped = True

            def get_busy(self):
                return False

        class FakeMixer:
            def __init__(self):
                self.channel = None

            def get_init(self):
                return (48000, -16, 1)

            def get_num_channels(self):
                return 8

            def Channel(self, number):
                self.channel = FakeChannel(number)
                return self.channel

        class FakeWebSocket:
            instances = []

            def __init__(self, url):
                self.url = url
                self.sent = []
                self.closed = False
                self.incoming = [
                    ("text", json.dumps({
                        "type": "ready", "sample_rate": 24000, "format": "pcm16"
                    }).encode("utf-8")),
                    ("binary", b"\x01\x00" * 12000),
                    ("binary", b"\x02\x00" * 12000),
                    ("text", json.dumps({
                        "type": "done", "utterances": 1,
                        "stats": {"audio_samples": 24000}
                    }).encode("utf-8")),
                ]
                self.__class__.instances.append(self)

            def send_json(self, payload):
                self.sent.append(payload)

            def recv_message(self):
                if not self.incoming:
                    raise AssertionError("Unexpected extra WebSocket read")
                return self.incoming.pop(0)

            def close(self):
                self.closed = True

        class FakePlayer:
            instances = []

            def __init__(self, mixer, sample_rate, channel, **kwargs):
                self.mixer = mixer
                self.sample_rate = sample_rate
                self.channel = channel
                self.kwargs = kwargs
                self.frames = []
                self.finished = False
                self.waited = False
                self.aborted = False
                self.__class__.instances.append(self)

            def push(self, data):
                self.frames.append(data)

            def finish_input(self):
                self.finished = True

            def wait(self):
                self.waited = True

            def abort(self):
                self.aborted = True

        client = VoxTTSClient()
        client._started = True
        client.process = FakeProcess()
        client.base_url = "http://127.0.0.1:8123"
        client.secret = "secret with chars"
        client.model_name = "Qwen3-TTS-1.7B-Base-Q8"
        client.selected_profile = "profile one"
        client.selected_voice_id = "voice_a"

        mixer = FakeMixer()
        pygame = SimpleNamespace(mixer=mixer)
        with patch("vox_tts_adapter._LocalWebSocket", FakeWebSocket), patch(
            "vox_tts_adapter._PygamePCMStreamPlayer", FakePlayer
        ):
            client.stream_speak(
                "Короткое. А это уже гораздо более длинное предложение, "
                "которое должно остаться в той же самой сессии. И последнее.",
                pygame_module=pygame,
            )

        self.assertEqual(len(FakeWebSocket.instances), 1)
        ws = FakeWebSocket.instances[0]
        self.assertIn("ws://127.0.0.1:8123/v1/duplex?", ws.url)
        self.assertIn("token=secret%20with%20chars", ws.url)
        self.assertIn("model=Qwen3-TTS-1.7B-Base-Q8", ws.url)
        self.assertTrue(ws.closed)
        self.assertEqual([msg["type"] for msg in ws.sent], ["start", "text", "end"])
        self.assertEqual(ws.sent[0]["voice"], "profile one:voice_a")
        self.assertEqual(ws.sent[0]["commit"], "manual")
        self.assertEqual(ws.sent[0]["format"], "pcm16")
        self.assertEqual(ws.sent[0]["language"], "russian")
        self.assertGreater(ws.sent[0]["seed"], 0)
        self.assertIn("гораздо более длинное предложение", ws.sent[1]["text"])
        self.assertEqual(len(FakePlayer.instances), 1)
        player = FakePlayer.instances[0]
        self.assertEqual(player.sample_rate, 24000)
        self.assertEqual(player.kwargs["initial_buffer_ms"], 1100)
        self.assertEqual(player.frames, [b"\x01\x00" * 12000, b"\x02\x00" * 12000])
        self.assertTrue(player.finished)
        self.assertTrue(player.waited)
        self.assertFalse(player.aborted)


class VoxPygamePCMPlayerTests(unittest.TestCase):
    def test_buffers_pcm_and_plays_wav_segments_through_one_channel(self):
        import wave

        class FakeSound:
            def __init__(self, sample_rate, frames):
                self.sample_rate = sample_rate
                self.frames = frames

        class FakeChannel:
            def __init__(self):
                self.played = []
                self.stopped = False

            def play(self, sound):
                self.played.append(sound)

            def get_busy(self):
                return False

            def stop(self):
                self.stopped = True

        class FakeMixer:
            def __init__(self):
                self.formats = []

            def Sound(self, *, file):
                with wave.open(file, "rb") as wav_file:
                    fmt = (
                        wav_file.getframerate(),
                        wav_file.getnchannels(),
                        wav_file.getsampwidth(),
                        wav_file.getnframes(),
                    )
                self.formats.append(fmt)
                return FakeSound(fmt[0], fmt[3])

        mixer = FakeMixer()
        channel = FakeChannel()
        player = _PygamePCMStreamPlayer(
            mixer,
            1000,
            channel,
            segment_ms=50,
            initial_buffer_ms=100,
        )
        # Split one 60-sample PCM stream across odd-sized network frames.
        player.push(b"\x01")
        player.push(b"\x00" * 119)
        player.finish_input()
        player.wait()

        self.assertEqual(mixer.formats, [(1000, 1, 2, 50), (1000, 1, 2, 10)])
        self.assertEqual(len(channel.played), 2)
        self.assertFalse(channel.stopped)



if __name__ == "__main__":
    unittest.main()
