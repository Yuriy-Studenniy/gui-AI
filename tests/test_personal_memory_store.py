import os
import tempfile
import unittest

from personal_memory_store import PersonalMemoryStore


class PersonalMemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "personal_memory.sqlite3")
        self.store = PersonalMemoryStore(self.db_path)

    def tearDown(self):
        self.store.close()
        self.temp_dir.cleanup()

    def test_explicit_entity_and_aliases_survive_restart(self):
        entity = self.store.register_entity("person", "Алексей Иванов", aliases=["Лёха", "Alex"])
        entity_id = entity["entity_id"]
        self.store.close()
        reopened = PersonalMemoryStore(self.db_path)
        try:
            resolution = reopened.resolve_entity_alias("лЁХА")
            self.assertEqual(resolution["status"], "matched")
            self.assertEqual(resolution["candidates"][0]["entity_id"], entity_id)
        finally:
            reopened.close()

    def test_same_nickname_does_not_merge_two_people(self):
        first = self.store.register_entity("person", "Алексей", aliases=["Shadow"])
        second = self.store.register_entity("person", "Дмитрий", aliases=["Shadow"])
        result = self.store.resolve_entity_alias("shadow")
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual({x["entity_id"] for x in result["candidates"]},
                         {first["entity_id"], second["entity_id"]})

    def test_namespace_refines_alias_without_becoming_identity(self):
        first = self.store.register_entity("person", "Алексей", aliases=["Raven"], namespace="game-a")
        second = self.store.register_entity("person", "Дмитрий", aliases=["Raven"], namespace="game-b")
        self.assertEqual(self.store.resolve_entity_alias("Raven")["status"], "ambiguous")
        resolved = self.store.resolve_entity_alias("Raven", namespace="game-b")
        self.assertEqual(resolved["status"], "matched")
        self.assertEqual(resolved["candidates"][0]["entity_id"], second["entity_id"])
        self.assertNotEqual(first["entity_id"], second["entity_id"])

    def test_event_is_append_only_and_explicit_id_is_idempotent(self):
        person = self.store.register_entity("person", "Алексей")
        first = self.store.record_event(
            "first_meeting", "V познакомилась с Алексеем",
            source_type="environment_observation",
            entities=[{"entity_id": person["entity_id"], "role": "participant"}],
            event_id="event-1",
        )
        duplicate = self.store.record_event(
            "different_payload", "Эта запись не должна перезаписать событие",
            source_type="manual", event_id="event-1")
        self.assertEqual(first["event_id"], duplicate["event_id"])
        self.assertEqual(duplicate["event_type"], "first_meeting")
        self.assertEqual(duplicate["summary"], "V познакомилась с Алексеем")
        self.assertEqual(duplicate["entities"][0]["entity_id"], person["entity_id"])

    def test_curated_memory_links_back_to_multiple_immutable_events(self):
        person = self.store.register_entity("person", "Алексей")
        first = self.store.record_event("helped_player", "Алексей помог V в первой миссии",
                                        source_type="environment_observation", entities=[person["entity_id"]])
        second = self.store.record_event("shared_success", "Вместе завершили задание",
                                         source_type="environment_observation", entities=[person["entity_id"]])
        memory = self.store.create_memory(
            "relationship", "Совместная игра с Алексеем",
            "Алексей несколько раз помог V во время совместной игры.",
            "Первый раз он показал механику, позже они вместе завершили задание.",
            source_type="model_inference", confidence=0.76, significance=0.8,
            entities=[person["entity_id"]],
            source_event_ids=[first["event_id"], second["event_id"]])
        self.assertEqual(set(memory["source_event_ids"]), {first["event_id"], second["event_id"]})
        events = self.store.list_events(entity_ids=[person["entity_id"]])
        self.assertEqual({x["event_id"] for x in events}, {first["event_id"], second["event_id"]})

    def test_memory_rejects_nonexistent_source_event(self):
        with self.assertRaises(KeyError):
            self.store.create_memory("episode", "Без источника", "Сводка без реального события", "Подробности",
                                     source_type="model_inference", source_event_ids=["missing-event"])

    def test_memory_keeps_provenance_and_status_revision_history(self):
        memory = self.store.create_memory(
            "episode", "Первая совместная игра", "Алексей помог освоить механику",
            "Во время первой игры Алексей показал V, как пользоваться верстаком.",
            source_type="environment_observation", source_ref="event-42",
            confidence=0.88, significance=0.74, tags=["игра", "обучение"])
        self.assertEqual(memory["status"], "tentative")
        self.assertTrue(self.store.set_memory_status(memory["memory_id"], "active",
                                                     reason="подтверждено повторной встречей"))
        updated = self.store.get_memory(memory["memory_id"])
        self.assertEqual(updated["source_ref"], "event-42")
        self.assertEqual(updated["status"], "active")
        history = self.store.get_memory_status_history(memory["memory_id"])
        self.assertEqual([x["new_status"] for x in history], ["tentative", "active"])
        self.assertEqual(history[1]["old_status"], "tentative")

    def test_search_uses_full_text_index_or_safe_fallback(self):
        self.store.create_memory(
            "knowledge", "Слабость босса", "Ледяной босс уязвим к огню",
            "В прошлой битве огненная атака наносила боссу повышенный урон.",
            source_type="environment_observation", status="active", tags=["игра", "босс"])
        hits = self.store.search_memories("огненная атака босс", limit=10)
        self.assertEqual(len(hits), 1)
        self.assertIn("огнен", hits[0]["content"])

    def test_unicode_casefold_fallback_finds_cyrillic(self):
        self.store.create_memory(
            "knowledge", "Старое решение", "Решение про дверь и ключ",
            "Ранее V проверила, что ДВЕРЬ открывается специальным КЛЮЧОМ.",
            source_type="environment_observation", status="active")
        self.store._fts_available = False
        hits = self.store.search_memories("дверь ключом")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["title"], "Старое решение")

    def test_retracted_memory_is_not_returned_by_default_search(self):
        memory = self.store.create_memory(
            "observation", "Ошибочное предположение", "Первоначальная догадка оказалась неверной",
            "Сначала V предположила, что дверь открывается ключом.",
            source_type="model_inference", status="tentative")
        self.store.set_memory_status(memory["memory_id"], "retracted", reason="проверка показала обратное")
        self.assertEqual(self.store.search_memories("дверь ключом"), [])

    def test_relationship_dimensions_are_independent_and_unknown_until_evidence(self):
        person = self.store.register_entity("person", "Алексей")
        profile = self.store.get_relationship_profile(person["entity_id"])
        self.assertFalse(profile["dimensions"]["trust"]["known"])
        self.assertFalse(profile["dimensions"]["respect"]["known"])
        self.assertEqual(profile["dimensions"]["trust"]["value"], .5)
        self.assertEqual(profile["dimensions"]["trust"]["confidence"], 0.0)

        event = self.store.record_event(
            "first_meeting", "Алексей помог V",
            source_type="environment_observation", entities=[person["entity_id"]])
        self.store.apply_relationship_update(
            person["entity_id"], "trust", .2, confidence=.75,
            source_event_id=event["event_id"], rationale="Он выполнил обещание."
        )
        updated = self.store.get_relationship_profile(person["entity_id"])
        self.assertAlmostEqual(updated["dimensions"]["trust"]["value"], .65)
        self.assertAlmostEqual(updated["dimensions"]["trust"]["confidence"], .75)
        self.assertTrue(updated["dimensions"]["trust"]["known"])
        self.assertFalse(updated["dimensions"]["respect"]["known"])
        self.assertEqual(updated["dimensions"]["respect"]["value"], .5)

    def test_relationship_update_is_idempotent_per_dimension_and_event(self):
        person = self.store.register_entity("person", "Алексей")
        event = self.store.record_event(
            "helped", "Алексей помог V", source_type="environment_observation",
            entities=[person["entity_id"]])
        first = self.store.apply_relationship_update(
            person["entity_id"], "sympathy", .15, confidence=.8,
            source_event_id=event["event_id"], rationale="Полезное взаимодействие.")
        second = self.store.apply_relationship_update(
            person["entity_id"], "sympathy", .15, confidence=.8,
            source_event_id=event["event_id"], rationale="Повтор запроса.")
        self.assertTrue(first["applied"])
        self.assertFalse(second["applied"])
        self.assertEqual(second["reason"], "duplicate_source_event")
        self.assertEqual(self.store.get_relationship_profile(person["entity_id"])
                         ["dimensions"]["sympathy"]["evidence_count"], 1)

    def test_relationship_update_requires_event_linked_to_same_person(self):
        person = self.store.register_entity("person", "Алексей")
        other = self.store.register_entity("person", "Дмитрий")
        event = self.store.record_event(
            "helped", "Дмитрий помог V", source_type="environment_observation",
            entities=[other["entity_id"]])
        with self.assertRaises(ValueError):
            self.store.apply_relationship_update(
                person["entity_id"], "trust", .1, confidence=.8,
                source_event_id=event["event_id"])
        self.assertFalse(self.store.get_relationship_profile(person["entity_id"])
                         ["dimensions"]["trust"]["known"])

    def test_relationship_profile_is_only_available_for_people(self):
        game = self.store.register_entity("game", "Deep Rock Galactic")
        with self.assertRaises(ValueError):
            self.store.get_relationship_profile(game["entity_id"])

    def test_identity_confirmation_preserves_old_nickname_and_adds_global_name(self):
        person = self.store.register_entity(
            "person", "Raven", namespace="minecraft:server-a",
            metadata={"identity_status": "observed_unconfirmed"},
        )
        confirmed = self.store.confirm_entity_identity(
            person["entity_id"], "Алексей Иванов",
            aliases=["Лёха", "Alex"], confirmation_source="user_report",
            source_ref="user-message-17", confidence=.98,
        )
        self.assertEqual(confirmed["canonical_name"], "Алексей Иванов")
        self.assertEqual(confirmed["metadata"]["identity_status"], "confirmed")
        self.assertEqual(confirmed["metadata"]["identity_confirmation_source"], "user_report")
        self.assertEqual(self.store.resolve_entity_alias("Raven", namespace="discord")["status"], "matched")
        self.assertEqual(self.store.resolve_entity_alias("Алексей Иванов")["status"], "matched")
        self.assertEqual(self.store.resolve_entity_alias("Alex")["status"], "matched")
        history = self.store.get_entity_identity_history(person["entity_id"])
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["old_canonical_name"], "Raven")
        self.assertEqual(history[0]["new_canonical_name"], "Алексей Иванов")
        self.assertEqual(history[0]["source_ref"], "user-message-17")

    def test_identity_confirmation_never_merges_name_collision(self):
        first = self.store.register_entity(
            "person", "Raven", namespace="minecraft:server-a",
            metadata={"identity_status": "observed_unconfirmed"},
        )
        second = self.store.register_entity("person", "Алексей Иванов", aliases=["Alex"])
        self.store.confirm_entity_identity(
            first["entity_id"], "Алексей Иванов",
            confirmation_source="user_report", source_ref="user-message-21",
        )
        result = self.store.resolve_entity_alias("Алексей Иванов")
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(
            {item["entity_id"] for item in result["candidates"]},
            {first["entity_id"], second["entity_id"]},
        )
        self.assertNotEqual(first["entity_id"], second["entity_id"])

    def test_identity_confirmation_requires_person_and_trusted_source_type(self):
        game = self.store.register_entity("game", "Deep Rock Galactic")
        person = self.store.register_entity("person", "Raven")
        with self.assertRaises(ValueError):
            self.store.confirm_entity_identity(
                game["entity_id"], "Игрок", confirmation_source="user_report")
        with self.assertRaises(ValueError):
            self.store.confirm_entity_identity(
                person["entity_id"], "Алексей", confirmation_source="model_inference")

    def test_pending_identity_queue_is_idempotent_and_lists_only_unresolved_people(self):
        person = self.store.register_entity(
            "person", "Raven", namespace="minecraft:server-a",
            metadata={"identity_status": "observed_unconfirmed"},
        )
        first = self.store.queue_pending_identity_confirmation(
            person["entity_id"], "Raven", namespace="minecraft:server-a",
            source_ref="minecraft:server-a",
        )
        second = self.store.queue_pending_identity_confirmation(
            person["entity_id"], "RAVEN", namespace="minecraft:server-a",
        )
        pending = self.store.list_pending_identity_confirmations()
        self.assertEqual(first["pending_id"], second["pending_id"])
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["observed_alias"], "Raven")
        self.assertEqual(pending[0]["entity_id"], person["entity_id"])

    def test_pending_identity_is_not_answerable_until_question_is_marked_asked(self):
        person = self.store.register_entity(
            "person", "Raven", namespace="minecraft:server-a",
            metadata={"identity_status": "observed_unconfirmed"},
        )
        self.store.queue_pending_identity_confirmation(
            person["entity_id"], "Raven", namespace="minecraft:server-a")
        pending = self.store.list_pending_identity_confirmations()
        self.assertIsNone(pending[0]["question_asked_at"])
        self.assertTrue(self.store.mark_identity_question_asked(
            person["entity_id"], "Raven", namespace="minecraft:server-a"))
        pending = self.store.list_pending_identity_confirmations()
        self.assertIsNotNone(pending[0]["question_asked_at"])

    def test_new_presence_rearms_question_after_previous_question_was_not_answered(self):
        person = self.store.register_entity(
            "person", "Raven", namespace="minecraft:server-a",
            metadata={"identity_status": "observed_unconfirmed"},
        )
        first = self.store.queue_pending_identity_confirmation(
            person["entity_id"], "Raven", namespace="minecraft:server-a")
        self.store.mark_identity_question_asked(
            person["entity_id"], "Raven", namespace="minecraft:server-a")
        second = self.store.queue_pending_identity_confirmation(
            person["entity_id"], "Raven", namespace="minecraft:server-a")
        self.assertEqual(first["pending_id"], second["pending_id"])
        self.assertIsNone(self.store.list_pending_identity_confirmations()[0]["question_asked_at"])

    def test_pending_identity_confirmation_resolves_question_and_preserves_audit(self):
        person = self.store.register_entity(
            "person", "Raven", namespace="minecraft:server-a",
            metadata={"identity_status": "observed_unconfirmed"},
        )
        pending = self.store.queue_pending_identity_confirmation(
            person["entity_id"], "Raven", namespace="minecraft:server-a",
        )
        result = self.store.confirm_pending_identity(
            pending["pending_id"], "Алексей Иванов",
            aliases=["Alex"], confirmation_source="user_report",
            source_ref="user-chat-reply:sample-1", confidence=.97,
        )
        self.assertTrue(result["confirmed"])
        self.assertEqual(result["entity"]["metadata"]["identity_status"], "confirmed")
        self.assertEqual(self.store.list_pending_identity_confirmations(), [])
        history = self.store.get_entity_identity_history(person["entity_id"])
        self.assertEqual(history[0]["source_ref"], "user-chat-reply:sample-1")

    def test_recorded_event_registers_source_event_receipts(self):
        event = self.store.record_event(
            "minecraft_activity_episode", "V завершила добычу железа",
            source_type="environment_observation", source_ref="minecraft:server-a",
            details={"source_event_ids": ["session-a:1", "session-a:2"]},
            event_id="minecraft-batch-1",
        )
        self.assertEqual(
            self.store.get_processed_external_event_ids(["session-a:1", "session-a:2", "missing"]),
            {"session-a:1", "session-a:2"},
        )
        receipts = self.store.list_external_event_receipts()
        self.assertEqual(len(receipts), 2)
        self.assertTrue(all(x["experience_event_id"] == event["event_id"] for x in receipts))
        self.assertTrue(all(x["disposition"] == "recorded" for x in receipts))

    def test_rejected_source_event_receipts_are_idempotent_and_store_no_content(self):
        first = self.store.mark_external_event_ids_processed(
            ["session-a:1", "session-a:2"], disposition="rejected_by_v",
            source_ref="minecraft:server-a",
        )
        second = self.store.mark_external_event_ids_processed(
            ["session-a:1", "session-a:2"], disposition="rejected_by_v",
            source_ref="minecraft:server-a",
        )
        self.assertEqual(first, 2)
        self.assertEqual(second, 0)
        self.assertEqual(
            self.store.get_processed_external_event_ids(["session-a:1", "session-a:2"]),
            {"session-a:1", "session-a:2"},
        )
        receipts = self.store.list_external_event_receipts()
        self.assertTrue(all(x["experience_event_id"] is None for x in receipts))
        self.assertTrue(all(x["disposition"] == "rejected_by_v" for x in receipts))
        self.assertEqual(self.store.list_events(), [])

    def test_invalid_confidence_and_unknown_entity_are_rejected(self):
        with self.assertRaises(ValueError):
            self.store.register_entity("person", "Тест", confidence=1.5)
        with self.assertRaises(KeyError):
            self.store.record_event("interaction", "Событие с неизвестным участником",
                                    source_type="manual", entities=["missing-entity"])


    def test_memory_embeddings_are_persisted_by_model_and_memory(self):
        memory = self.store.create_memory(
            "knowledge", "Тестовое знание", "Краткая сводка", "Полное содержание",
            source_type="user_report", status="active", confidence=.9, significance=.7,
        )
        self.store.save_memory_embedding(
            memory["memory_id"], "test-model", "abc123", [1.0, 0.0, 0.5]
        )
        hashes = self.store.get_memory_embedding_hashes("test-model")
        self.assertEqual(hashes[memory["memory_id"]], "abc123")
        records = self.store.list_memory_embeddings("test-model")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["memory"]["memory_id"], memory["memory_id"])
        self.assertEqual(records[0]["embedding"], (1.0, 0.0, 0.5))

    def test_embedding_index_only_lists_missing_active_or_reviewable_memories(self):
        active = self.store.create_memory(
            "knowledge", "Active", "Active summary", "Active content",
            source_type="user_report", status="active",
        )
        self.store.create_memory(
            "knowledge", "Retracted", "Retracted summary", "Retracted content",
            source_type="user_report", status="retracted",
        )
        missing = self.store.list_memories_missing_embeddings("model", limit=10)
        self.assertEqual([item["memory_id"] for item in missing], [active["memory_id"]])

    def test_embedding_validation_rejects_non_finite_or_unknown_memory(self):
        memory = self.store.create_memory(
            "knowledge", "Valid", "Valid summary", "Valid content", source_type="user_report"
        )
        with self.assertRaises(ValueError):
            self.store.save_memory_embedding(
                memory["memory_id"], "model", "hash", [float("nan")]
            )
        with self.assertRaises(KeyError):
            self.store.save_memory_embedding("missing", "model", "hash", [1.0, 0.0])



    def test_memory_embeddings_survive_database_restart(self):
        memory = self.store.create_memory(
            "knowledge", "Персистентный вектор", "Сводка", "Содержание",
            source_type="manual", status="active",
        )
        self.store.save_memory_embedding(
            memory["memory_id"], "restart-model", "restart-hash", [0.25, 0.75]
        )
        self.store.close()
        self.store = PersonalMemoryStore(self.db_path)
        record = self.store.list_memory_embeddings("restart-model")
        self.assertEqual(len(record), 1)
        self.assertEqual(record[0]["text_hash"], "restart-hash")
        self.assertEqual(record[0]["embedding"], (0.25, 0.75))



if __name__ == "__main__":
    unittest.main()
