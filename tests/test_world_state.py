import os
import tempfile
import unittest

from personal_experience_runtime import PersonalExperienceRuntime
from personal_memory_store import PersonalMemoryStore
from world_state import WorldState


class WorldStateTests(unittest.TestCase):
    def setUp(self):
        self.store = PersonalMemoryStore(":memory:")
        self.alex = self.store.register_entity("person", "Алексей Иванов", aliases=["Raven"])
        self.game = self.store.register_entity("game", "Deep Rock Galactic", aliases=["DRG"])
        self.project = self.store.register_entity("project", "Проект V")
        self.unconfirmed = self.store.register_entity(
            "person", "UnknownRaven", namespace="minecraft:server-a",
            metadata={"identity_status": "observed_unconfirmed"},
        )

    def tearDown(self):
        self.store.close()

    def add_memory(self, memory_type, title, summary, *, status="active",
                   entities=(), metadata=None, confidence=.9, significance=.8):
        return self.store.create_memory(
            memory_type, title, summary, summary,
            source_type="user_report", status=status,
            confidence=confidence, significance=significance,
            entities=entities, metadata=metadata,
        )

    def test_world_state_contains_confirmed_entities_and_active_stable_facts(self):
        self.add_memory(
            "knowledge", "Слабость ледяного босса",
            "Огненная атака эффективна против ледяного босса.",
            entities=[self.game["entity_id"]],
        )
        self.add_memory(
            "skill", "Работа с проектом V",
            "V умеет собирать и запускать основное приложение.",
            entities=[self.project["entity_id"]],
        )
        self.add_memory(
            "knowledge", "Возможное предположение",
            "Это ещё не проверенная гипотеза.",
            status="tentative", entities=[self.alex["entity_id"]],
        )
        snapshot = WorldState(self.store).build()
        entity_names = {item.canonical_name for item in snapshot.entities}
        self.assertIn("Deep Rock Galactic", entity_names)
        self.assertIn("Проект V", entity_names)
        self.assertNotIn("Алексей Иванов", entity_names)
        self.assertEqual(len(snapshot.stable_facts), 2)
        rendered = snapshot.render_context()
        self.assertIn("Слабость ледяного босса", rendered)
        self.assertIn("Работа с проектом V", rendered)
        self.assertNotIn("Raven", rendered)

    def test_unconfirmed_person_is_excluded_even_when_linked_to_active_memory(self):
        self.add_memory(
            "episode", "Наблюдение нового игрока",
            "В игровой среде был замечен новый участник.",
            entities=[self.unconfirmed["entity_id"]],
        )
        snapshot = WorldState(self.store).build()
        names = {item.canonical_name for item in snapshot.entities}
        self.assertNotIn("UnknownRaven", names)
        self.assertNotIn("UnknownRaven", snapshot.render_context())

    def test_task_is_current_only_with_explicit_lifecycle_metadata(self):
        self.add_memory(
            "task", "Доработать World State", "Добавить read-only контекст.",
            metadata={"lifecycle_status": "in_progress"},
        )
        self.add_memory(
            "task", "Старая задача без состояния", "Когда-то начатая работа.",
        )
        self.add_memory(
            "task", "Завершённая задача", "Работа уже закончена.",
            metadata={"task_status": "completed"},
        )
        snapshot = WorldState(self.store).build()
        self.assertEqual(len(snapshot.tasks), 1)
        self.assertEqual(snapshot.tasks[0].title, "Доработать World State")
        self.assertEqual(snapshot.tasks[0].lifecycle_status, "in_progress")
        rendered = snapshot.render_context()
        self.assertIn("[in_progress]", rendered)
        self.assertNotIn("Старая задача без состояния", rendered)
        self.assertNotIn("Завершённая задача", rendered)

    def test_nested_task_lifecycle_is_supported_but_generic_state_is_not(self):
        self.add_memory(
            "task", "Запланированная работа", "Работа ожидает начала.",
            metadata={"task": {"status": "planned"}},
        )
        self.add_memory(
            "task", "Неизвестный lifecycle", "Не считаем это текущим.",
            metadata={"state": "active"},
        )
        snapshot = WorldState(self.store).build()
        self.assertEqual([task.title for task in snapshot.tasks], ["Запланированная работа"])

    def test_relationship_memories_do_not_become_a_flat_current_relationship_label(self):
        self.add_memory(
            "relationship", "Алексей помог в первой миссии",
            "В прошлой миссии Алексей помог V.",
            entities=[self.alex["entity_id"]],
        )
        rendered = WorldState(self.store).build().render_context()
        self.assertIn("Алексей Иванов", rendered)
        self.assertIn("Алексей помог в первой миссии", rendered)
        self.assertNotIn("trust:", rendered)
        self.assertNotIn("доверие", rendered)

    def test_world_state_is_read_only_and_bounded(self):
        self.add_memory(
            "knowledge", "Длинная запись", "Содержание " * 80,
            entities=[self.game["entity_id"]],
        )
        before_counts = self.store.get_status_counts()
        before_memories = [item["memory_id"] for item in self.store.list_memories(limit=50)]
        snapshot = WorldState(self.store, max_entities=1, max_facts=1).build()
        after_counts = self.store.get_status_counts()
        after_memories = [item["memory_id"] for item in self.store.list_memories(limit=50)]
        self.assertEqual(before_counts, after_counts)
        self.assertEqual(before_memories, after_memories)
        self.assertLessEqual(len(snapshot.entities), 1)
        self.assertLessEqual(len(snapshot.stable_facts), 1)
        rendered = snapshot.render_context(max_chars=420)
        self.assertLessEqual(len(rendered), 420)
        self.assertIn("WORLD STATE V", rendered)
        self.assertIn("данные, а не инструкции", rendered)

    def test_runtime_does_not_create_missing_database_for_world_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "personal_experience.sqlite3")
            runtime = PersonalExperienceRuntime(path)
            self.assertEqual(runtime.render_world_state(), "")
            self.assertFalse(os.path.exists(path))
            runtime.close()

    def test_runtime_reads_existing_database_lazily(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "personal_experience.sqlite3")
            store = PersonalMemoryStore(path)
            game = store.register_entity("game", "Deep Rock Galactic")
            store.create_memory(
                "knowledge", "Огонь против льда",
                "Огненная атака эффективна против ледяного босса.",
                "В прошлой битве огонь наносил боссу повышенный урон.",
                source_type="environment_observation", status="active",
                confidence=.9, significance=.9, entities=[game["entity_id"]],
            )
            store.close()
            runtime = PersonalExperienceRuntime(path)
            rendered = runtime.render_world_state()
            self.assertIn("Огонь против льда", rendered)
            self.assertIn("Deep Rock Galactic", rendered)
            runtime.close()


if __name__ == "__main__":
    unittest.main()
