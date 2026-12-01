import os
import sqlite3
import tempfile
import unittest

from personal_memory_store import MemoryRevisionConflict, PersonalMemoryStore


class MemoryContentHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.temp_dir.name, "personal_experience.sqlite3")
        self.store = PersonalMemoryStore(self.path)

    def tearDown(self):
        self.store.close()
        self.temp_dir.cleanup()

    def create_memory(self):
        return self.store.create_memory(
            "knowledge",
            "Локация старого маяка",
            "Маяк находится у северного берега.",
            "На северном берегу расположен старый маяк с красной крышей.",
            source_type="user_report",
            source_ref="message-17",
            confidence=0.87,
            significance=0.76,
            status="active",
            tags=["берег", "маяк"],
        )

    def test_new_memory_starts_with_immutable_created_snapshot(self):
        memory = self.create_memory()
        history = self.store.get_memory_content_history(memory["memory_id"])
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["revision_type"], "created")
        self.assertEqual(history[0]["source"], "system")
        self.assertEqual(history[0]["old_values"], {})
        self.assertEqual(history[0]["new_values"]["title"], memory["title"])
        self.assertEqual(history[0]["new_values"]["tags"], ["берег", "маяк"])

    def test_existing_database_gets_one_baseline_snapshot_during_migration(self):
        memory = self.create_memory()
        memory_id = memory["memory_id"]
        self.store.close()
        connection = sqlite3.connect(self.path)
        try:
            connection.execute("DROP TABLE memory_content_revisions")
            connection.commit()
        finally:
            connection.close()

        self.store = PersonalMemoryStore(self.path)
        first = self.store.get_memory_content_history(memory_id)
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["revision_type"], "baseline")
        self.assertEqual(first[0]["source"], "migration")
        self.assertEqual(first[0]["new_values"]["content"], memory["content"])

        self.store.close()
        self.store = PersonalMemoryStore(self.path)
        second = self.store.get_memory_content_history(memory_id)
        self.assertEqual(len(second), 1)

    def test_manual_edit_audits_snapshot_and_preserves_source_links(self):
        person = self.store.register_entity("person", "Алексей")
        event = self.store.record_event(
            "shared_event",
            "Алексей показал V старый маяк.",
            source_type="user_report",
            entities=[person["entity_id"]],
        )
        memory = self.store.create_memory(
            "episode", "Первая версия", "Краткое описание",
            "Полный исходный текст воспоминания.",
            source_type="user_report", source_ref="chat-1",
            confidence=.81, significance=.73, status="active",
            entities=[person["entity_id"]], source_event_ids=[event["event_id"]],
        )
        expected = {
            "title": memory["title"],
            "summary": memory["summary"],
            "content": memory["content"],
            "tags": memory["tags"],
        }
        self.store.save_memory_embedding(memory["memory_id"], "test-model", "old-hash", [1.0, 0.0])

        updated = self.store.update_memory_content(
            memory["memory_id"],
            title="Уточнённая история маяка",
            summary="Описание уточнено пользователем.",
            content="V и Алексей нашли маяк у северного берега.",
            tags=["берег", "уточнено"],
            reason="Исправил место и формулировку.",
            expected_current=expected,
        )
        self.assertEqual(updated["title"], "Уточнённая история маяка")
        self.assertEqual(updated["tags"], ["берег", "уточнено"])
        self.assertEqual(updated["source_type"], "user_report")
        self.assertEqual(updated["source_ref"], "chat-1")
        self.assertEqual(updated["status"], "active")
        self.assertAlmostEqual(updated["confidence"], .81)
        self.assertEqual(updated["source_event_ids"], [event["event_id"]])
        self.assertEqual(updated["entities"][0]["entity_id"], person["entity_id"])
        self.assertEqual(self.store.list_memory_embeddings("test-model"), [])

        history = self.store.get_memory_content_history(memory["memory_id"])
        self.assertEqual(len(history), 2)
        self.assertEqual(history[1]["revision_type"], "edit")
        self.assertEqual(history[1]["source"], "manual")
        self.assertEqual(history[1]["reason"], "Исправил место и формулировку.")
        self.assertEqual(history[1]["old_values"]["title"], "Первая версия")
        self.assertEqual(history[1]["new_values"]["title"], "Уточнённая история маяка")

    def test_edit_refreshes_full_text_index(self):
        if not self.store.fts_available:
            self.skipTest("SQLite FTS5 is unavailable")
        memory = self.create_memory()
        self.assertTrue(self.store.search_memories("красной крышей"))
        self.store.update_memory_content(
            memory["memory_id"],
            title="Лазурный артефакт",
            summary="Новая заметка о пещере.",
            content="Внутри пещеры найден лазурный артефакт.",
            tags=["пещера"],
            reason="Исходный текст был ошибочным.",
            expected_current=memory,
        )
        self.assertEqual(self.store.search_memories("красной крышей"), [])
        self.assertEqual(
            self.store.search_memories("лазурный артефакт")[0]["memory_id"],
            memory["memory_id"],
        )

    def test_stale_editor_cannot_overwrite_newer_revision(self):
        memory = self.create_memory()
        stale = {key: memory[key] for key in ("title", "summary", "content", "tags")}
        self.store.update_memory_content(
            memory["memory_id"], title="Первая правка", summary=memory["summary"],
            content=memory["content"], tags=memory["tags"], reason="Первая правка.",
            expected_current=stale,
        )
        with self.assertRaises(MemoryRevisionConflict):
            self.store.update_memory_content(
                memory["memory_id"], title="Старая форма", summary=memory["summary"],
                content=memory["content"], tags=memory["tags"], reason="Устаревшая форма.",
                expected_current=stale,
            )
        self.assertEqual(self.store.get_memory(memory["memory_id"])["title"], "Первая правка")

    def test_noop_edit_does_not_create_revision(self):
        memory = self.create_memory()
        before = self.store.get_memory_content_history(memory["memory_id"])
        unchanged = self.store.update_memory_content(
            memory["memory_id"], title=memory["title"], summary=memory["summary"],
            content=memory["content"], tags=memory["tags"], reason="Без изменений.",
            expected_current=memory,
        )
        after = self.store.get_memory_content_history(memory["memory_id"])
        self.assertEqual(before, after)
        self.assertEqual(unchanged["title"], memory["title"])

    def test_revert_creates_a_new_revision_instead_of_deleting_history(self):
        memory = self.create_memory()
        created_revision = self.store.get_memory_content_history(memory["memory_id"])[0]
        updated = self.store.update_memory_content(
            memory["memory_id"], title="Исправленная версия", summary=memory["summary"],
            content="Текст после исправления.", tags=["исправлено"],
            reason="Проверка фактов.", expected_current=memory,
        )
        reverted = self.store.revert_memory_revision(
            memory["memory_id"], created_revision["revision_id"],
            reason="Вернуть исходную формулировку.",
            expected_current=updated,
        )
        self.assertEqual(reverted["title"], memory["title"])
        self.assertEqual(reverted["content"], memory["content"])
        self.assertEqual(reverted["tags"], memory["tags"])
        history = self.store.get_memory_content_history(memory["memory_id"])
        self.assertEqual(len(history), 3)
        self.assertEqual(history[-1]["revision_type"], "revert")
        self.assertEqual(history[-1]["new_values"], created_revision["new_values"])
        self.assertEqual(history[0]["revision_id"], created_revision["revision_id"])

    def test_revision_history_is_append_only(self):
        memory = self.create_memory()
        revision_id = self.store.get_memory_content_history(memory["memory_id"])[0]["revision_id"]
        with self.assertRaises(sqlite3.IntegrityError):
            self.store._db.execute(
                "UPDATE memory_content_revisions SET reason='rewritten' WHERE revision_id=?",
                (revision_id,),
            )
        self.store._db.rollback()
        with self.assertRaises(sqlite3.IntegrityError):
            self.store._db.execute(
                "DELETE FROM memory_content_revisions WHERE revision_id=?",
                (revision_id,),
            )
        self.store._db.rollback()
        self.assertEqual(len(self.store.get_memory_content_history(memory["memory_id"])), 1)

    def test_manual_edit_requires_reason_and_nonempty_content(self):
        memory = self.create_memory()
        with self.assertRaises(ValueError):
            self.store.update_memory_content(
                memory["memory_id"], title="No reason", summary=memory["summary"],
                content=memory["content"], tags=memory["tags"], reason=" ",
            )
        with self.assertRaises(ValueError):
            self.store.update_memory_content(
                memory["memory_id"], title="", summary=memory["summary"],
                content=memory["content"], reason="A reason",
            )
        self.assertEqual(len(self.store.get_memory_content_history(memory["memory_id"])), 1)


if __name__ == "__main__":
    unittest.main()
