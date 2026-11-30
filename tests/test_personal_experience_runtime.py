import os
import tempfile
import unittest

from personal_experience_runtime import PersonalExperienceRuntime
from personal_memory_store import PersonalMemoryStore


class PersonalExperienceRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.temp_dir.name, "personal_experience.sqlite3")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_missing_database_is_not_created_by_activation(self):
        runtime = PersonalExperienceRuntime(self.path)
        self.assertFalse(runtime.configured)
        self.assertIsNone(runtime.activate_text("Raven снова зашёл в лобби"))
        self.assertFalse(os.path.exists(self.path))
        runtime.close()

    def test_existing_database_is_opened_lazily_and_activates_person_memory(self):
        store = PersonalMemoryStore(self.path)
        person = store.register_entity("person", "Алексей", aliases=["Raven"])
        store.create_memory(
            "relationship", "Алексей помог в миссии",
            "Алексей помог V завершить совместную миссию.",
            "Во время совместной игры Алексей показал механику и помог отбиться от противников.",
            source_type="environment_observation", status="active",
            confidence=.9, significance=.9, entities=[person["entity_id"]])
        store.close()

        runtime = PersonalExperienceRuntime(self.path)
        self.assertTrue(runtime.configured)
        result = runtime.activate_text("Raven снова зашёл в лобби")
        self.assertIsNotNone(result)
        self.assertEqual(result.identity_resolutions[0]["status"], "matched")
        self.assertEqual(len(result.memories), 1)
        self.assertIn("Алексей помог в миссии", result.render_context())
        runtime.close()

    def test_corrupted_database_is_fail_open_for_chat_and_not_retried(self):
        with open(self.path, "wb") as file:
            file.write(b"not a sqlite database")
        runtime = PersonalExperienceRuntime(self.path)
        self.assertIsNone(runtime.activate_text("старый разговор"))
        self.assertIsNone(runtime.activate_text("ещё один разговор"))
        runtime.close()

    def test_empty_query_does_not_open_store(self):
        runtime = PersonalExperienceRuntime(self.path)
        self.assertIsNone(runtime.activate_text("   "))
        self.assertFalse(os.path.exists(self.path))
        runtime.close()


if __name__ == "__main__":
    unittest.main()
