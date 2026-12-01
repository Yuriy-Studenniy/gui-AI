import os
import sqlite3
import tempfile
import unittest

from memory_activation import ActivatedMemory, MemoryActivationResult
from personal_memory_store import PersonalMemoryStore


class MemoryRelationsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.temp_dir.name, "personal_experience.sqlite3")
        self.store = PersonalMemoryStore(self.path)

    def tearDown(self):
        self.store.close()
        self.temp_dir.cleanup()

    def create_pair(self):
        first = self.store.create_memory(
            "knowledge", "Старое расписание", "Встреча начинается утром.",
            "Сохранённое ранее расписание указывает время 09:00.",
            source_type="user_report", status="active",
        )
        second = self.store.create_memory(
            "knowledge", "Новое расписание", "Встреча начинается вечером.",
            "Позднее подтверждённое расписание указывает время 18:00.",
            source_type="user_report", status="active",
        )
        return first, second

    def test_contradiction_marks_both_memories_contested_and_keeps_provenance(self):
        first, second = self.create_pair()
        relation = self.store.relate_memories(
            first["memory_id"], second["memory_id"], "contradicts",
            reason="Воспоминания содержат разное время начала встречи.",
        )
        self.assertTrue(relation["created"])
        self.assertEqual(self.store.get_memory(first["memory_id"])["status"], "contested")
        self.assertEqual(self.store.get_memory(second["memory_id"])["status"], "contested")

        first_relations = self.store.list_memory_relations(first["memory_id"])
        self.assertEqual(len(first_relations), 1)
        self.assertEqual(first_relations[0]["direction"], "outgoing")
        self.assertEqual(first_relations[0]["related_memory_id"], second["memory_id"])
        second_relations = self.store.list_memory_relations(second["memory_id"])
        self.assertEqual(second_relations[0]["direction"], "incoming")
        self.assertEqual(second_relations[0]["related_title"], first["title"])

        first_status_history = self.store.get_memory_status_history(first["memory_id"])
        self.assertEqual(first_status_history[-1]["new_status"], "contested")
        self.assertIn("Contradicts memory", first_status_history[-1]["reason"])

    def test_contradiction_reason_is_passed_to_memory_activation_context(self):
        first, second = self.create_pair()
        self.store.relate_memories(
            first["memory_id"], second["memory_id"], "contradicts",
            reason="Это разные версии времени, нужна дополнительная проверка.",
        )
        memory = self.store.get_memory(first["memory_id"])
        rendered = MemoryActivationResult(
            query="",
            memories=(ActivatedMemory(memory=memory, score=.8),),
            identity_resolutions=(),
        ).render_context()
        self.assertIn("есть противоречие с", rendered)
        self.assertIn(second["title"], rendered)
        self.assertIn("нужна дополнительная проверка", rendered)

    def test_superseded_by_retires_only_old_record(self):
        old, new = self.create_pair()
        relation = self.store.relate_memories(
            old["memory_id"], new["memory_id"], "superseded_by",
            reason="Новая запись подтверждена более поздним сообщением.",
        )
        self.assertTrue(relation["created"])
        self.assertEqual(self.store.get_memory(old["memory_id"])["status"], "superseded")
        self.assertEqual(self.store.get_memory(new["memory_id"])["status"], "active")
        self.assertEqual(self.store.search_memories("сохранённое ранее"), [])
        self.assertEqual(
            [x["memory_id"] for x in self.store.search_memories("позднее подтверждённое")],
            [new["memory_id"]],
        )

    def test_duplicate_of_is_explicit_and_does_not_merge_records(self):
        duplicate, canonical = self.create_pair()
        relation = self.store.relate_memories(
            duplicate["memory_id"], canonical["memory_id"], "duplicate_of",
            reason="Две записи описывают один и тот же факт.",
        )
        self.assertEqual(relation["relation_type"], "duplicate_of")
        self.assertEqual(self.store.get_memory(duplicate["memory_id"])["status"], "superseded")
        self.assertEqual(self.store.get_memory(canonical["memory_id"])["status"], "active")
        self.assertIsNotNone(self.store.get_memory(duplicate["memory_id"]))
        self.assertEqual(len(self.store.list_memory_relations(duplicate["memory_id"])), 1)

    def test_supports_relation_does_not_change_memory_statuses(self):
        first, second = self.create_pair()
        relation = self.store.relate_memories(
            first["memory_id"], second["memory_id"], "supports",
            reason="Обе записи подтверждают один общий факт.",
        )
        self.assertEqual(relation["status"], "active")
        self.assertEqual(self.store.get_memory(first["memory_id"])["status"], "active")
        self.assertEqual(self.store.get_memory(second["memory_id"])["status"], "active")

    def test_duplicate_active_relation_is_idempotent(self):
        first, second = self.create_pair()
        first_result = self.store.relate_memories(
            first["memory_id"], second["memory_id"], "supports",
            reason="Подтверждение.",
        )
        second_result = self.store.relate_memories(
            first["memory_id"], second["memory_id"], "supports",
            reason="Повторная доставка.",
        )
        self.assertTrue(first_result["created"])
        self.assertFalse(second_result["created"])
        self.assertEqual(first_result["relation_id"], second_result["relation_id"])
        self.assertEqual(len(self.store.get_memory_relation_history(first_result["relation_id"])), 1)

    def test_retracted_relation_remains_auditable_and_does_not_auto_restore_status(self):
        first, second = self.create_pair()
        relation = self.store.relate_memories(
            first["memory_id"], second["memory_id"], "contradicts",
            reason="Первичная оценка выявила противоречие.",
        )
        self.assertTrue(self.store.retract_memory_relation(
            relation["relation_id"], reason="Проверка показала, что это разные периоды."
        ))
        listed = self.store.list_memory_relations(first["memory_id"])
        self.assertEqual(listed[0]["status"], "retracted")
        self.assertEqual(
            self.store.list_memory_relations(first["memory_id"], include_retracted=False), []
        )
        # Retracting a relation is not proof that either memory is true.
        self.assertEqual(self.store.get_memory(first["memory_id"])["status"], "contested")
        history = self.store.get_memory_relation_history(relation["relation_id"])
        self.assertEqual([x["new_status"] for x in history], ["active", "retracted"])
        self.assertEqual(history[-1]["old_status"], "active")

    def test_reactivated_relation_adds_history_instead_of_overwriting(self):
        first, second = self.create_pair()
        relation = self.store.relate_memories(
            first["memory_id"], second["memory_id"], "contradicts",
            reason="Подозрение на противоречие.",
        )
        self.store.retract_memory_relation(
            relation["relation_id"], reason="Временно снято до проверки."
        )
        reactivated = self.store.relate_memories(
            first["memory_id"], second["memory_id"], "contradicts",
            reason="Повторная сверка подтвердила конфликт.",
        )
        self.assertFalse(reactivated["created"])
        self.assertEqual(reactivated["status"], "active")
        self.assertEqual(
            [x["new_status"] for x in self.store.get_memory_relation_history(relation["relation_id"])],
            ["active", "retracted", "active"],
        )

    def test_relation_history_is_append_only(self):
        first, second = self.create_pair()
        relation = self.store.relate_memories(
            first["memory_id"], second["memory_id"], "supports",
            reason="Проверка аудита.",
        )
        history = self.store.get_memory_relation_history(relation["relation_id"])
        self.assertEqual(len(history), 1)
        with self.assertRaises(sqlite3.IntegrityError):
            self.store._db.execute(
                "UPDATE memory_relation_history SET reason='rewritten' WHERE relation_id=?",
                (relation["relation_id"],),
            )
        self.store._db.rollback()
        with self.assertRaises(sqlite3.IntegrityError):
            self.store._db.execute(
                "DELETE FROM memory_relation_history WHERE relation_id=?",
                (relation["relation_id"],),
            )
        self.store._db.rollback()
        self.assertEqual(len(self.store.get_memory_relation_history(relation["relation_id"])), 1)

    def test_rejects_self_missing_invalid_and_reasonless_relations(self):
        first, second = self.create_pair()
        with self.assertRaises(ValueError):
            self.store.relate_memories(
                first["memory_id"], first["memory_id"], "supports", reason="same"
            )
        with self.assertRaises(KeyError):
            self.store.relate_memories(
                first["memory_id"], "missing", "supports", reason="missing"
            )
        with self.assertRaises(ValueError):
            self.store.relate_memories(
                first["memory_id"], second["memory_id"], "unknown", reason="bad type"
            )
        with self.assertRaises(ValueError):
            self.store.relate_memories(
                first["memory_id"], second["memory_id"], "supports", reason=" "
            )
        with self.assertRaises(ValueError):
            self.store.retract_memory_relation(1, reason=" ")


if __name__ == "__main__":
    unittest.main()
