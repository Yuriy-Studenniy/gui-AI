import unittest
from unittest.mock import Mock

from memory_embeddings import (
    DEFAULT_MODEL,
    EmbeddingProviderError,
    EmbeddingSettings,
    MemoryEmbeddingService,
    NvidiaNimEmbeddingProvider,
    memory_embedding_hash,
    memory_embedding_text,
)
from personal_memory_store import PersonalMemoryStore


class FakeProvider:
    model_id = "fake-multilingual-v1"

    def __init__(self):
        self.calls = []
        self.passage_vectors = {}

    def embed(self, texts, *, input_type):
        self.calls.append((tuple(texts), input_type))
        if input_type == "query":
            return ((1.0, 0.0, 0.0),)
        return tuple(self.passage_vectors.get(text, (0.0, 1.0, 0.0)) for text in texts)


class MemoryEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.store = PersonalMemoryStore(":memory:")
        self.provider = FakeProvider()
        self.service = MemoryEmbeddingService(self.provider, index_batch_size=8)

    def tearDown(self):
        self.store.close()

    def add_memory(self, title, summary, content, *, status="active", significance=.8):
        return self.store.create_memory(
            "episode", title, summary, content,
            source_type="user_report", status=status,
            confidence=.9, significance=significance,
        )

    def test_environment_is_off_by_default_and_requires_explicit_opt_in(self):
        self.assertIsNone(EmbeddingSettings.from_environment({}))
        self.assertIsNone(EmbeddingSettings.from_environment({
            "V_MEMORY_EMBEDDINGS_ENABLED": "1",
        }))
        settings = EmbeddingSettings.from_environment({
            "V_MEMORY_EMBEDDINGS_ENABLED": "true",
            "V_MEMORY_EMBEDDINGS_API_KEY": "test-key",
        })
        self.assertIsNotNone(settings)
        self.assertEqual(settings.model, DEFAULT_MODEL)
        self.assertEqual(settings.base_url, "https://integrate.api.nvidia.com/v1")

    def test_local_endpoint_can_be_configured_without_api_key(self):
        settings = EmbeddingSettings.from_environment({
            "V_MEMORY_EMBEDDINGS_ENABLED": "1",
            "V_MEMORY_EMBEDDINGS_BASE_URL": "http://localhost:8000/v1",
        })
        self.assertIsNotNone(settings)
        self.assertEqual(settings.base_url, "http://localhost:8000/v1")

    def test_embedding_client_uses_query_and_passage_modes(self):
        post = Mock()
        response_query = Mock()
        response_query.json.return_value = {"data": [{"index": 0, "embedding": [4.0, 0.0]}]}
        response_passage = Mock()
        response_passage.json.return_value = {
            "data": [
                {"index": 1, "embedding": [0.0, 3.0]},
                {"index": 0, "embedding": [4.0, 0.0]},
            ]
        }
        post.side_effect = [response_query, response_passage]
        provider = NvidiaNimEmbeddingProvider(api_key="secret", post=post)
        query = provider.embed(["question"], input_type="query")
        passage = provider.embed(["document-a", "document-b"], input_type="passage")
        self.assertEqual(query, ((1.0, 0.0),))
        self.assertEqual(passage, ((1.0, 0.0), (0.0, 1.0)))
        self.assertEqual(post.call_args_list[0].kwargs["json"]["input_type"], "query")
        self.assertEqual(post.call_args_list[1].kwargs["json"]["input_type"], "passage")
        self.assertEqual(post.call_args_list[0].args[0],
                         "https://integrate.api.nvidia.com/v1/embeddings")
        self.assertEqual(post.call_args_list[0].kwargs["headers"]["Authorization"], "Bearer secret")

    def test_invalid_embedding_response_is_rejected(self):
        post = Mock()
        response = Mock()
        response.json.return_value = {"data": [{"index": 0, "embedding": [0.0, 0.0]}]}
        post.return_value = response
        provider = NvidiaNimEmbeddingProvider(api_key="secret", post=post)
        with self.assertRaises(EmbeddingProviderError):
            provider.embed(["query"], input_type="query")

    def test_semantic_search_indexes_curated_memories_and_finds_meaning(self):
        relevant = self.add_memory(
            "Стратегия против морозного стража",
            "Огненная способность ослабляет холодного противника.",
            "В глубокой пещере жар быстро разрушает ледяную защиту стража.",
        )
        unrelated = self.add_memory(
            "Музыкальное оборудование",
            "Подбор синтезатора для электронной музыки.",
            "Обсуждались тембры, MIDI и секвенсоры.",
        )
        self.provider.passage_vectors[memory_embedding_text(relevant)] = (1.0, 0.0, 0.0)
        self.provider.passage_vectors[memory_embedding_text(unrelated)] = (0.0, 1.0, 0.0)
        matches = self.service.search(self.store, "How do I neutralize the ice sentinel?", limit=10)
        ids = [item.memory["memory_id"] for item in matches]
        self.assertIn(relevant["memory_id"], ids)
        self.assertNotIn(unrelated["memory_id"], ids)
        self.assertAlmostEqual(matches[0].similarity, 1.0)
        self.assertEqual([call[1] for call in self.provider.calls], ["query", "passage"])

    def test_embedding_index_persists_in_sqlite(self):
        memory = self.add_memory("Старая запись", "Краткое описание", "Полный текст.")
        self.provider.passage_vectors[memory_embedding_text(memory)] = (1.0, 0.0, 0.0)
        self.service.search(self.store, "semantic question")
        saved = self.store.get_memory_embedding_hashes(self.provider.model_id)
        self.assertIn(memory["memory_id"], saved)
        self.assertEqual(len(self.store.list_memory_embeddings(self.provider.model_id)), 1)

    def test_indexing_is_incremental_and_bounded(self):
        self.provider.passage_vectors = {}
        for index in range(11):
            self.add_memory(f"Запись {index}", f"Сводка {index}", f"Текст {index}.")
        for _ in range(3):
            self.service.search(self.store, "semantic question")
        saved = self.store.get_memory_embedding_hashes(self.provider.model_id)
        self.assertEqual(len(saved), 11)
        passage_batches = [call for call in self.provider.calls if call[1] == "passage"]
        self.assertTrue(all(len(call[0]) <= 8 for call in passage_batches))

    def test_empty_query_does_not_call_provider(self):
        self.assertEqual(self.service.search(self.store, "  "), ())
        self.assertEqual(self.provider.calls, [])

    def test_memory_text_hash_changes_with_indexed_content(self):
        memory = self.add_memory("Название", "Описание", "Содержание")
        original = memory_embedding_hash(memory)
        altered = dict(memory, summary="Новое описание")
        self.assertNotEqual(original, memory_embedding_hash(altered))
        self.assertIn("Название", memory_embedding_text(memory))


    def test_query_provider_failure_uses_cooldown_instead_of_retrying_each_turn(self):
        class FailingProvider:
            model_id = "failing-model"
            def __init__(self):
                self.calls = 0
            def embed(self, texts, *, input_type):
                self.calls += 1
                raise RuntimeError("offline")

        provider = FailingProvider()
        service = MemoryEmbeddingService(provider)
        self.assertEqual(service.search(self.store, "first query"), ())
        self.assertEqual(service.search(self.store, "second query"), ())
        self.assertEqual(provider.calls, 1)

    def test_runtime_uses_existing_nvidia_key_only_when_setting_is_enabled(self):
        from personal_experience_runtime import PersonalExperienceRuntime

        runtime = PersonalExperienceRuntime(":memory:", embedding_api_key="test-key")
        disabled = runtime._new_activation(self.store)
        self.assertIsNone(disabled.embedding_service)

        self.assertEqual(
            runtime.configure_semantic_search(enabled=True, api_key="test-key"),
            "enabled",
        )
        enabled = runtime._new_activation(self.store)
        self.assertIsInstance(enabled.embedding_service, MemoryEmbeddingService)
        self.assertEqual(enabled.embedding_service.provider.api_key, "test-key")

        self.assertEqual(
            runtime.configure_semantic_search(enabled=False, api_key="test-key"),
            "disabled",
        )
        disabled_again = runtime._new_activation(self.store)
        self.assertIsNone(disabled_again.embedding_service)

    def test_semantic_search_setting_requires_a_real_existing_script_key(self):
        from personal_experience_runtime import PersonalExperienceRuntime

        runtime = PersonalExperienceRuntime(":memory:")
        self.assertEqual(
            runtime.configure_semantic_search(enabled=True, api_key="нет"),
            "missing_api_key",
        )
        self.assertIsNone(runtime._new_activation(self.store).embedding_service)



    def test_remote_http_embedding_endpoint_is_rejected(self):
        settings = EmbeddingSettings.from_environment({
            "V_MEMORY_EMBEDDINGS_ENABLED": "1",
            "V_MEMORY_EMBEDDINGS_BASE_URL": "http://embedding.example/v1",
            "V_MEMORY_EMBEDDINGS_API_KEY": "test-key",
        })
        self.assertIsNone(settings)



if __name__ == "__main__":
    unittest.main()
