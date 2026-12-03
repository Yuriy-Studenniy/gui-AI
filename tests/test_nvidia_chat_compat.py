import json
import os
import tempfile
import unittest

from nvidia_chat_compat import (
    DEFAULT_REASONING_EFFORT,
    NVIDIA_MODEL,
    MAX_OUTPUT_TOKENS,
    REASONING_EFFORT_LABEL_TO_VALUE,
    build_nvidia_chat_payload,
    load_reasoning_effort_preference,
    normalize_reasoning_effort,
    save_reasoning_effort_preference,
)


class KimiK31ProChatCompatTests(unittest.TestCase):
    def setUp(self):
        self.messages = [{"role": "user", "content": "Проверь запрос"}]

    def test_payload_uses_exact_kimi_k31_pro_model_and_supported_fields(self):
        payload = build_nvidia_chat_payload(
            self.messages,
            {"temperature": 1.0, "num_predict": 16384},
            reasoning_effort="low",
        )

        self.assertEqual(NVIDIA_MODEL, "moonshotai/kimi-k3.1-pro")
        self.assertEqual(payload["model"], "moonshotai/kimi-k3.1-pro")
        self.assertEqual(payload["messages"], self.messages)
        self.assertIs(payload["stream"], False)
        self.assertEqual(payload["temperature"], 1.0)
        self.assertEqual(payload["max_tokens"], 16384)
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertNotIn("top_p", payload)
        self.assertNotIn("top_k", payload)
        self.assertNotIn("reasoning_budget", payload)
        self.assertNotIn("chat_template_kwargs", payload)

    def test_only_low_high_and_max_reasoning_are_supported(self):
        self.assertEqual(
            set(REASONING_EFFORT_LABEL_TO_VALUE.values()),
            {"low", "high", "max"},
        )
        for effort in ("low", "high", "max"):
            with self.subTest(effort=effort):
                payload = build_nvidia_chat_payload(
                    self.messages,
                    {"num_predict": 2048},
                    reasoning_effort=effort,
                )
                self.assertEqual(payload["reasoning_effort"], effort)

    def test_none_and_legacy_medium_migrate_to_low_not_disabled(self):
        self.assertEqual(normalize_reasoning_effort("none"), "low")
        self.assertEqual(normalize_reasoning_effort("medium"), "low")
        self.assertEqual(normalize_reasoning_effort("unsupported"), "low")
        self.assertEqual(normalize_reasoning_effort(None), DEFAULT_REASONING_EFFORT)

    def test_temperature_is_clamped_to_documented_range(self):
        low = build_nvidia_chat_payload(
            self.messages, {"temperature": -0.5}, reasoning_effort="low"
        )
        high = build_nvidia_chat_payload(
            self.messages, {"temperature": 1.7}, reasoning_effort="high"
        )
        self.assertEqual(low["temperature"], 0.0)
        self.assertEqual(high["temperature"], 1.0)

    def test_max_tokens_maps_from_num_predict_and_caps_at_65536(self):
        payload = build_nvidia_chat_payload(
            self.messages,
            {"num_predict": 100000},
            reasoning_effort="max",
        )
        self.assertEqual(payload["max_tokens"], MAX_OUTPUT_TOKENS)

        exact = build_nvidia_chat_payload(
            self.messages,
            {"max_tokens": 777},
            reasoning_effort="high",
        )
        self.assertEqual(exact["max_tokens"], 777)

    def test_ollama_only_sampling_parameters_are_not_forwarded(self):
        payload = build_nvidia_chat_payload(
            self.messages,
            {
                "temperature": 0.7,
                "top_p": 0.92,
                "top_k": 40,
                "repeat_penalty": 1.1,
                "num_ctx": 8192,
                "num_batch": 512,
                "num_gpu": 99,
                "num_keep": 1024,
                "num_predict": 2048,
            },
        )
        self.assertEqual(payload["temperature"], 0.7)
        self.assertEqual(payload["max_tokens"], 2048)
        for key in ("top_p", "top_k", "repeat_penalty", "num_ctx", "num_batch", "num_gpu", "num_keep"):
            self.assertNotIn(key, payload)

    def test_reasoning_preference_is_persisted_and_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "kimi_k31_reasoning.json")
            save_reasoning_effort_preference(path, "max")
            self.assertEqual(
                load_reasoning_effort_preference(path),
                "max",
            )
            with open(path, "r", encoding="utf-8") as file:
                self.assertEqual(json.load(file), {"reasoning_effort": "max"})

    def test_legacy_nemotron_preference_is_migrated(self):
        with tempfile.TemporaryDirectory() as directory:
            current_path = os.path.join(directory, "kimi.json")
            legacy_path = os.path.join(directory, "reasoning_mode.json")
            with open(legacy_path, "w", encoding="utf-8") as file:
                json.dump({"effort": "high"}, file)
            self.assertEqual(
                load_reasoning_effort_preference(current_path, legacy_path),
                "high",
            )
            with open(legacy_path, "w", encoding="utf-8") as file:
                json.dump({"effort": "none"}, file)
            self.assertEqual(
                load_reasoning_effort_preference(current_path, legacy_path),
                "low",
            )

    def test_invalid_reasoning_effort_cannot_be_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "kimi.json")
            with self.assertRaises(ValueError):
                save_reasoning_effort_preference(path, "none")


if __name__ == "__main__":
    unittest.main()
