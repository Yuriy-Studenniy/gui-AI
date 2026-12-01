import os
import tempfile
import unittest

from personal_experience_runtime import PersonalExperienceRuntime
from personal_memory_store import PersonalMemoryStore


class PersonalExperienceRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.temp_dir.name, "personal_experience.sqlite3")
        self.runtime = PersonalExperienceRuntime(self.path)

    def tearDown(self):
        self.runtime.close()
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

    def test_runtime_exposes_explicit_identity_confirmation(self):
        person = self.runtime.register_entity(
            "person", "Raven", namespace="minecraft:server-a",
            metadata={"identity_status": "observed_unconfirmed"},
        )
        confirmed = self.runtime.confirm_entity_identity(
            person["entity_id"], "Алексей",
            confirmation_source="user_report", source_ref="chat-42",
        )
        self.assertEqual(confirmed["metadata"]["identity_status"], "confirmed")
        self.assertEqual(
            self.runtime.resolve_entity_alias("Raven", namespace="discord")["status"],
            "matched",
        )

    def test_runtime_can_mark_identity_question_as_actually_asked(self):
        person = self.runtime.register_entity(
            "person", "Raven", namespace="minecraft:server-a",
            metadata={"identity_status": "observed_unconfirmed"},
        )
        self.runtime.queue_pending_identity_confirmation(
            person["entity_id"], "Raven", namespace="minecraft:server-a")
        self.assertTrue(self.runtime.mark_identity_question_asked(
            person["entity_id"], "Raven", namespace="minecraft:server-a"))
        self.assertIsNotNone(self.runtime.list_pending_identity_confirmations()[0]["question_asked_at"])

    def test_runtime_pending_identity_question_can_be_confirmed(self):
        person = self.runtime.register_entity(
            "person", "Raven", namespace="minecraft:server-a",
            metadata={"identity_status": "observed_unconfirmed"},
        )
        pending = self.runtime.queue_pending_identity_confirmation(
            person["entity_id"], "Raven", namespace="minecraft:server-a",
        )
        self.assertEqual(len(self.runtime.list_pending_identity_confirmations()), 1)
        result = self.runtime.confirm_pending_identity(
            pending["pending_id"], "Алексей",
            confirmation_source="user_report", source_ref="reply-1", confidence=.96,
        )
        self.assertTrue(result["confirmed"])
        self.assertEqual(self.runtime.list_pending_identity_confirmations(), [])

    def test_persistence_requires_explicit_reviewer(self):
        runtime = PersonalExperienceRuntime(self.path)
        with self.assertRaises(ValueError):
            runtime.process_observation(object(), reviewer=None)
        self.assertFalse(os.path.exists(self.path))
        runtime.close()

    def test_explicit_reviewed_observation_is_the_only_runtime_write_path(self):
        from experience_engine import ExperienceJudgement, ExperienceObservation

        runtime = PersonalExperienceRuntime(self.path)
        person = None
        # Entity creation is also explicit and therefore intentionally creates the database.
        runtime._get_activation()
        self.assertFalse(os.path.exists(self.path))
        person = runtime.register_entity("person", "Алексей", aliases=["Raven"])

        observation = ExperienceObservation(
            event_type="shared_milestone",
            summary="Алексей помог V завершить совместное задание.",
            source_type="environment_observation",
            source_ref="game-session-1",
            confidence=.9,
            entities=({"entity_id": person["entity_id"], "role": "participant"},),
            importance=.9,
            novelty=.8,
            future_relevance=.7,
            relationship_impact=.9,
        )
        result = runtime.process_observation(
            observation,
            reviewer=lambda request: ExperienceJudgement(
                create_memory=True, memory_type="relationship",
                title="Алексей помог V", summary="Алексей помог V в совместной игре.",
                content="Во время совместной игры Алексей помог V пройти сложный участок.",
                confidence=.88, significance=.8,
            ),
        )
        self.assertEqual(result.status, "memory_created")
        self.assertTrue(runtime.configured)
        activated = runtime.activate_text("Raven снова зашёл в лобби")
        self.assertIsNotNone(activated)
        self.assertEqual(activated.memories[0].memory["title"], "Алексей помог V")
        runtime.close()


if __name__ == "__main__":
    unittest.main()
