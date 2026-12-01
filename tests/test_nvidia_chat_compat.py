import unittest

from nvidia_chat_compat import build_nvidia_chat_payload


class NvidiaChatCompatTests(unittest.TestCase):
    def test_payload_uses_documented_reasoning_control(self):
        payload = build_nvidia_chat_payload(
            "nvidia/nemotron-3-ultra-550b-a55b",
            [{"role": "user", "content": "Привет"}],
        )

        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertNotIn("chat_template_kwargs", payload)
        self.assertEqual(payload["stream"], False)

    def test_payload_preserves_generation_options(self):
        payload = build_nvidia_chat_payload(
            "test-model",
            [{"role": "user", "content": "test"}],
            {
                "temperature": 0.7,
                "top_p": 0.92,
                "num_predict": 2048,
            },
        )

        self.assertEqual(payload["temperature"], 0.7)
        self.assertEqual(payload["top_p"], 0.92)
        self.assertEqual(payload["max_tokens"], 2560)
        self.assertEqual(payload["reasoning_effort"], "none")

    def test_payload_supports_all_documented_reasoning_modes(self):
        for effort, budget in (("none", None), ("medium", 4096), ("high", 16384)):
            with self.subTest(effort=effort):
                payload = build_nvidia_chat_payload(
                    "nvidia/nemotron-3-ultra-550b-a55b",
                    [{"role": "user", "content": "Проверь режим"}],
                    {"num_predict": 2048},
                    reasoning_effort=effort,
                )
                self.assertEqual(payload["reasoning_effort"], effort)
                if budget is None:
                    self.assertNotIn("reasoning_budget", payload)
                    self.assertEqual(payload["max_tokens"], 2560)
                else:
                    self.assertEqual(payload["reasoning_budget"], budget)
                    self.assertEqual(payload["max_tokens"], 2560 + budget)

    def test_invalid_reasoning_mode_falls_back_to_none(self):
        payload = build_nvidia_chat_payload(
            "test-model",
            [{"role": "user", "content": "test"}],
            reasoning_effort="unsupported",
        )
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertNotIn("reasoning_budget", payload)



if __name__ == "__main__":
    unittest.main()
