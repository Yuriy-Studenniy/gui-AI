import unittest
from model_provider import DEFAULT_MODEL_SETTINGS, build_ollama_chat_payload, build_openai_compatible_payload, extract_ollama_content, normalize_model_settings, _ollama_url

class ModelProviderTests(unittest.TestCase):
    def test_unknown_provider_defaults_to_nvidia(self):
        value = normalize_model_settings({"provider":"bad","nvidia_model":"custom/model"})
        self.assertEqual(value["provider"],"nvidia")
        self.assertEqual(value["nvidia_model"],"custom/model")
    def test_defaults_include_both_backends(self):
        value = normalize_model_settings({})
        self.assertEqual(value["nvidia_model"],DEFAULT_MODEL_SETTINGS["nvidia_model"])
        self.assertEqual(value["ollama_base_url"],"http://localhost:11434")
    def test_generic_nvidia_payload_omits_nemotron_reasoning_fields(self):
        payload = build_openai_compatible_payload(
            "nvidia/some-chat-model",
            [{"role": "user", "content": "hello"}],
            {"temperature": 0.3, "top_p": 0.8, "num_predict": 128},
        )
        self.assertEqual(payload["model"], "nvidia/some-chat-model")
        self.assertEqual(payload["temperature"], 0.3)
        self.assertEqual(payload["top_p"], 0.8)
        self.assertEqual(payload["max_tokens"], 640)
        self.assertNotIn("reasoning_effort", payload)
        self.assertNotIn("reasoning_budget", payload)

    def test_ollama_payload_filters_options(self):
        messages = [{"role":"user","content":"Привет"}]
        payload = build_ollama_chat_payload("qwen3:8b",messages,{"temperature":0.7,"num_ctx":4096,"reasoning_effort":"high"})
        self.assertEqual(payload["options"],{"temperature":0.7,"num_ctx":4096})
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["messages"],messages)
    def test_ollama_urls(self):
        self.assertEqual(_ollama_url("http://localhost:11434","chat"),"http://localhost:11434/api/chat")
        self.assertEqual(_ollama_url("http://localhost:11434/api","tags"),"http://localhost:11434/api/tags")
        self.assertEqual(_ollama_url("http://localhost:11434/api/chat","chat"),"http://localhost:11434/api/chat")
    def test_extract_response_content(self):
        self.assertEqual(extract_ollama_content({"message":{"content":" привет "}}),"привет")
        self.assertEqual(extract_ollama_content({}),"")
    def test_empty_model_is_rejected(self):
        with self.assertRaises(ValueError):
            build_ollama_chat_payload("",[{"role":"user","content":"x"}])

if __name__ == "__main__": unittest.main()
