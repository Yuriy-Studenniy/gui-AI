import tempfile
import unittest

from minecraft_presence_adapter import prepare_minecraft_presence_observation
from personal_experience_runtime import PersonalExperienceRuntime
from personal_memory_store import PersonalMemoryStore


class MinecraftPresenceAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = self.temp_dir.name + "/personal.sqlite3"
        self.runtime = PersonalExperienceRuntime(self.path)

    def tearDown(self):
        self.runtime.close()
        self.temp_dir.cleanup()

    def test_new_player_is_recorded_as_unconfirmed_not_as_known_friend(self):
        observation, resolutions = prepare_minecraft_presence_observation(
            self.runtime, ["Raven"], "minecraft:server-a"
        )
        self.assertIsNotNone(observation)
        self.assertEqual(resolutions[0]["status"], "new_unconfirmed")
        self.assertEqual(len(observation.entities), 1)
        entity_id = observation.entities[0]["entity_id"]
        entity = self.runtime.resolve_entity_alias("Raven", namespace="minecraft:server-a")
        self.assertEqual(entity["status"], "matched")
        self.assertEqual(entity["candidates"][0]["entity_id"], entity_id)
        self.assertEqual(entity["candidates"][0]["metadata"]["identity_status"], "observed_unconfirmed")
        pending = self.runtime.list_pending_identity_confirmations()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["observed_alias"], "Raven")

    def test_known_global_person_is_resolved_and_alias_is_scoped_to_minecraft(self):
        person = self.runtime.register_entity("person", "Алексей Иванов", aliases=["Alex"])
        observation, resolutions = prepare_minecraft_presence_observation(
            self.runtime, ["Alex"], "minecraft:server-a"
        )
        self.assertEqual(resolutions[0]["status"], "matched")
        self.assertEqual(observation.entities[0]["entity_id"], person["entity_id"])
        scoped = self.runtime.resolve_entity_alias("Alex", namespace="minecraft:server-a")
        self.assertEqual(scoped["status"], "matched")
        self.assertEqual(scoped["candidates"][0]["entity_id"], person["entity_id"])

    def test_same_nickname_on_two_other_servers_remains_ambiguous(self):
        store = PersonalMemoryStore(self.path)
        first = store.register_entity("person", "Первый Shadow", aliases=["Shadow"],
                                      namespace="minecraft:server-a")
        second = store.register_entity("person", "Второй Shadow", aliases=["Shadow"],
                                       namespace="minecraft:server-b")
        store.close()
        observation, resolutions = prepare_minecraft_presence_observation(
            self.runtime, ["Shadow"], "minecraft:server-c"
        )
        self.assertEqual(resolutions[0]["status"], "ambiguous")
        self.assertEqual(observation.entities, ())
        self.assertEqual(
            {item["entity_id"] for item in resolutions[0]["candidates"]},
            {first["entity_id"], second["entity_id"]},
        )

    def test_same_name_in_two_namespaces_is_not_cross_merged(self):
        first, _ = prepare_minecraft_presence_observation(
            self.runtime, ["Raven"], "minecraft:server-a"
        )
        second, resolutions = prepare_minecraft_presence_observation(
            self.runtime, ["Raven"], "minecraft:server-b"
        )
        self.assertEqual(resolutions[0]["status"], "new_unconfirmed")
        self.assertNotEqual(first.entities[0]["entity_id"], second.entities[0]["entity_id"])

    def test_confirmed_identity_can_resolve_nickname_in_another_environment(self):
        first, _ = prepare_minecraft_presence_observation(
            self.runtime, ["Raven"], "minecraft:server-a"
        )
        entity_id = first.entities[0]["entity_id"]
        self.runtime.confirm_entity_identity(
            entity_id, "Алексей Иванов",
            confirmation_source="user_report", source_ref="chat-answer-1", confidence=.98,
        )
        second, resolutions = prepare_minecraft_presence_observation(
            self.runtime, ["Raven"], "minecraft:server-b"
        )
        self.assertEqual(resolutions[0]["status"], "matched")
        self.assertEqual(resolutions[0]["identity_status"], "confirmed")
        self.assertEqual(second.entities[0]["entity_id"], entity_id)

    def test_returning_player_resolves_to_existing_unconfirmed_entity(self):
        first, first_resolution = prepare_minecraft_presence_observation(
            self.runtime, ["Raven"], "minecraft:server-a"
        )
        second, second_resolution = prepare_minecraft_presence_observation(
            self.runtime, ["Raven"], "minecraft:server-a"
        )
        self.assertEqual(first_resolution[0]["status"], "new_unconfirmed")
        self.assertEqual(second_resolution[0]["status"], "matched")
        self.assertEqual(first.entities[0]["entity_id"], second.entities[0]["entity_id"])

    def test_empty_batch_does_not_create_database(self):
        observation, resolutions = prepare_minecraft_presence_observation(
            self.runtime, [" ", ""], "minecraft:server-a"
        )
        self.assertIsNone(observation)
        self.assertEqual(resolutions, ())
        self.assertFalse(self.runtime.configured)


if __name__ == "__main__":
    unittest.main()
