import unittest

from experience_engine import ExperienceEngine, ExperienceJudgement, ExperienceObservation
from personal_memory_store import PersonalMemoryStore


class ExperienceEngineTests(unittest.TestCase):
    def setUp(self):
        self.store = PersonalMemoryStore(":memory:")
        self.alex = self.store.register_entity("person", "Алексей", aliases=["Raven"])
        self.high_signal = ExperienceObservation(
            event_type="shared_milestone",
            summary="Алексей помог V завершить первую совместную миссию.",
            source_type="environment_observation",
            source_ref="game-session-1",
            confidence=0.8,
            entities=({"entity_id": self.alex["entity_id"], "role": "participant"},),
            importance=0.9,
            novelty=0.8,
            future_relevance=0.7,
            relationship_impact=0.9,
            recurrence=0.4,
            event_id="experience-1",
        )

    def tearDown(self):
        self.store.close()

    def test_low_signal_observation_is_not_written_or_reviewed(self):
        called = []
        engine = ExperienceEngine(self.store, lambda request: called.append(request), review_threshold=.22)
        observation = ExperienceObservation(
            event_type="minor_ui_change", summary="Кнопка слегка изменила цвет",
            source_type="environment_observation")
        result = engine.process(observation)
        self.assertEqual(result.status, "below_review_threshold")
        self.assertEqual(called, [])
        self.assertEqual(self.store.list_events(), [])
        self.assertEqual(self.store.list_memories(), [])

    def test_test_roleplay_and_hypothetical_contexts_are_excluded(self):
        for flag in ("test", "roleplay", "hypothetical", "quoted"):
            engine = ExperienceEngine(
                self.store,
                lambda request: ExperienceJudgement(keep_event=True),
                review_threshold=0.0,
            )
            observation = ExperienceObservation(
                event_type="conversation", summary="Сюжетная реплика",
                source_type="user_report", context_flags=(flag,), explicit_capture=True,
                importance=1, novelty=1, future_relevance=1,
            )
            result = engine.process(observation)
            self.assertEqual(result.status, "excluded_context")
        self.assertEqual(self.store.list_events(), [])

    def test_no_reviewer_never_auto_creates_permanent_memory(self):
        result = ExperienceEngine(self.store).process(
            ExperienceObservation(
                event_type="milestone", summary="Существенное событие",
                source_type="environment_observation",
                importance=1, novelty=1, future_relevance=1,
            )
        )
        self.assertEqual(result.status, "review_required")
        self.assertEqual(self.store.list_events(), [])
        self.assertEqual(self.store.list_memories(), [])

    def test_explicit_capture_bypasses_signal_prefilter_but_not_review(self):
        calls = []
        engine = ExperienceEngine(self.store, lambda request: calls.append(request) or None)
        result = engine.process(ExperienceObservation(
            event_type="explicit_memory_request", summary="V попросили запомнить эту встречу",
            source_type="user_report", explicit_capture=True,
        ))
        self.assertEqual(result.status, "review_pending")
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.store.list_events(), [])

    def test_reviewer_can_reject_without_persisting_event_or_memory(self):
        engine = ExperienceEngine(
            self.store,
            lambda request: ExperienceJudgement(rationale="Это был случайный тестовый диалог."),
        )
        result = engine.process(self.high_signal)
        self.assertEqual(result.status, "rejected_by_reviewer")
        self.assertEqual(self.store.list_events(), [])
        self.assertEqual(self.store.list_memories(), [])

    def test_event_can_be_kept_without_creating_a_curated_memory(self):
        engine = ExperienceEngine(
            self.store,
            lambda request: ExperienceJudgement(keep_event=True, rationale="Событие может быть полезно позже."),
        )
        result = engine.process(self.high_signal)
        self.assertEqual(result.status, "event_recorded")
        self.assertIsNotNone(result.event)
        self.assertEqual(result.memory, None)
        self.assertEqual(len(self.store.list_events(entity_ids=[self.alex["entity_id"]])), 1)
        self.assertEqual(self.store.list_memories(), [])

    def test_reviewer_gets_prior_events_and_can_create_tentative_memory(self):
        prior = self.store.record_event(
            "first_meeting", "V впервые встретила Алексея",
            source_type="environment_observation", entities=[self.alex["entity_id"]])
        self.store.apply_relationship_update(
            self.alex["entity_id"], "familiarity", .12, confidence=.9,
            source_event_id=prior["event_id"], rationale="Первое личное знакомство."
        )
        prior_memory = self.store.create_memory(
            "relationship", "Первое знакомство с Алексеем",
            "Алексей раньше уже помогал V.",
            "Во время знакомства Алексей показал V основы игры.",
            source_type="environment_observation", status="active",
            entities=[self.alex["entity_id"]],
        )
        requests = []

        def reviewer(request):
            requests.append(request)
            return ExperienceJudgement(
                keep_event=True, create_memory=True, memory_type="relationship",
                title="Алексей помог в совместной миссии",
                summary="Алексей помог V завершить совместную миссию.",
                content="Во время совместной игры Алексей помог разобраться с механикой и завершить задание.",
                confidence=0.99, significance=0.82, tags=("совместная игра", "помощь"),
                rationale="Повторное полезное взаимодействие может быть важно для отношений.",
            )

        result = ExperienceEngine(self.store, reviewer).process(self.high_signal)
        self.assertEqual(result.status, "memory_created")
        self.assertEqual(result.related_event_count, 1)
        self.assertEqual(requests[0].related_events[0]["event_id"], prior["event_id"])
        self.assertEqual(requests[0].related_memories[0]["memory_id"], prior_memory["memory_id"])
        self.assertEqual(requests[0].related_relationships[0]["entity_id"], self.alex["entity_id"])
        self.assertTrue(requests[0].related_relationships[0]["dimensions"]["familiarity"]["known"])
        self.assertIsNotNone(result.memory)
        self.assertEqual(result.memory["status"], "tentative")
        self.assertEqual(result.memory["confidence"], 0.8)  # Cannot exceed observation provenance.
        self.assertEqual(result.memory["source_event_ids"], ["experience-1"])
        self.assertEqual(result.memory["source_ref"], "experience-1")

    def test_create_memory_automatically_retains_its_source_event(self):
        engine = ExperienceEngine(
            self.store,
            lambda request: ExperienceJudgement(
                create_memory=True, memory_type="episode", title="Совместная миссия",
                summary="V и Алексей завершили задание.",
                content="Подробности события с участием Алексея.",
                confidence=.7, significance=.8,
            ),
        )
        result = engine.process(self.high_signal)
        self.assertEqual(result.status, "memory_created")
        self.assertIsNotNone(result.event)
        self.assertEqual(result.memory["source_event_ids"], ["experience-1"])

    def test_repeating_same_decision_is_idempotent(self):
        engine = ExperienceEngine(
            self.store,
            lambda request: ExperienceJudgement(
                create_memory=True, memory_type="episode", title="Первая совместная миссия",
                summary="V и Алексей завершили миссию.", content="Подробности миссии.",
                confidence=.8, significance=.8,
            ),
        )
        first = engine.process(self.high_signal)
        second = engine.process(self.high_signal)
        self.assertEqual(first.status, "memory_created")
        self.assertEqual(second.status, "duplicate_memory")
        self.assertEqual(len(self.store.list_events()), 1)
        self.assertEqual(len(self.store.list_memories()), 1)

    def test_reviewer_can_update_independent_relationship_dimensions(self):
        engine = ExperienceEngine(
            self.store,
            lambda request: ExperienceJudgement(
                keep_event=True,
                relationship_updates=(
                    {
                        "entity_id": self.alex["entity_id"],
                        "dimension": "trust",
                        "delta": .15,
                        "confidence": .8,
                        "rationale": "Алексей выполнил обещание.",
                    },
                    {
                        "entity_id": self.alex["entity_id"],
                        "dimension": "respect",
                        "delta": .08,
                        "confidence": .7,
                        "rationale": "Алексей терпеливо объяснил механику.",
                    },
                ),
                rationale="Два разных аспекта отношения получили отдельные основания.",
            ),
        )
        result = engine.process(self.high_signal)
        self.assertEqual(result.status, "relationship_updated")
        self.assertEqual(len(result.relationship_updates), 2)
        profile = self.store.get_relationship_profile(self.alex["entity_id"])
        self.assertTrue(profile["dimensions"]["trust"]["known"])
        self.assertTrue(profile["dimensions"]["respect"]["known"])
        self.assertFalse(profile["dimensions"]["sympathy"]["known"])
        self.assertAlmostEqual(profile["dimensions"]["trust"]["value"], .62)
        self.assertAlmostEqual(profile["dimensions"]["respect"]["value"], .556)
        self.assertEqual(len(self.store.get_relationship_history(self.alex["entity_id"])), 2)

    def test_reviewer_cannot_change_relationship_for_unmentioned_person(self):
        other = self.store.register_entity("person", "Дмитрий")
        engine = ExperienceEngine(
            self.store,
            lambda request: ExperienceJudgement(
                keep_event=True,
                relationship_updates=({
                    "entity_id": other["entity_id"],
                    "dimension": "trust",
                    "delta": .2,
                    "confidence": 1.0,
                },),
            ),
        )
        result = engine.process(self.high_signal)
        self.assertEqual(result.status, "review_failed")
        self.assertEqual(self.store.list_events(), [])
        self.assertFalse(self.store.get_relationship_profile(other["entity_id"])
                         ["dimensions"]["trust"]["known"])

    def test_reviewer_cannot_apply_relationship_dimensions_to_a_game(self):
        game = self.store.register_entity("game", "Deep Rock Galactic")
        observation = ExperienceObservation(
            event_type="game_session", summary="Сыграли миссию",
            source_type="environment_observation", entities=(game["entity_id"],),
            importance=1, novelty=1, future_relevance=1,
        )
        engine = ExperienceEngine(
            self.store,
            lambda request: ExperienceJudgement(
                keep_event=True,
                relationship_updates=({
                    "entity_id": game["entity_id"],
                    "dimension": "trust",
                    "delta": .1,
                    "confidence": .8,
                },),
            ),
        )
        result = engine.process(observation)
        self.assertEqual(result.status, "invalid_relationship_target")
        self.assertEqual(self.store.list_events(), [])

    def test_rejected_gameplay_source_events_are_marked_reviewed_without_storing_content(self):
        observation = ExperienceObservation(
            event_type="minecraft_activity_episode",
            summary="V добыла железную руду.",
            source_type="environment_observation",
            source_ref="minecraft:server-a",
            event_id="minecraft-batch-rejected",
            details={"source_event_ids": ["session-a:10", "session-a:11"]},
            importance=.6, novelty=.6, future_relevance=.7,
        )
        calls = []
        engine = ExperienceEngine(
            self.store,
            lambda request: calls.append(request) or ExperienceJudgement(
                rationale="Для личной истории это несущественно."
            ),
        )
        first = engine.process(observation)
        second = engine.process(observation)
        self.assertEqual(first.status, "rejected_by_reviewer")
        self.assertEqual(second.status, "duplicate_source_events")
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.store.list_events(), [])
        self.assertEqual(
            self.store.get_processed_external_event_ids(["session-a:10", "session-a:11"]),
            {"session-a:10", "session-a:11"},
        )

    def test_reviewer_failure_does_not_mark_source_events_processed(self):
        observation = ExperienceObservation(
            event_type="minecraft_activity_episode",
            summary="V скрафтила факелы.",
            source_type="environment_observation",
            source_ref="minecraft:server-a",
            details={"source_event_ids": ["session-a:20"]},
            importance=.6, novelty=.6, future_relevance=.7,
        )
        engine = ExperienceEngine(
            self.store, lambda request: (_ for _ in ()).throw(RuntimeError("model offline"))
        )
        result = engine.process(observation)
        self.assertEqual(result.status, "review_failed")
        self.assertEqual(self.store.get_processed_external_event_ids(["session-a:20"]), set())

    def test_existing_observation_event_id_skips_reviewer(self):
        observation = ExperienceObservation(
            event_type="minecraft_activity_episode",
            summary="V победила зомби.",
            source_type="environment_observation",
            event_id="minecraft-existing-event",
            details={"source_event_ids": ["session-a:existing"]},
            importance=.6, novelty=.6, future_relevance=.7,
        )
        self.store.record_event(
            observation.event_type, observation.summary,
            source_type=observation.source_type, event_id=observation.event_id,
        )
        calls = []
        result = ExperienceEngine(self.store, lambda request: calls.append(request)).process(observation)
        self.assertEqual(result.status, "duplicate_event")
        self.assertEqual(calls, [])
        self.assertEqual(
            self.store.get_processed_external_event_ids(["session-a:existing"]),
            {"session-a:existing"},
        )

    def test_memory_creation_failure_does_not_consume_gameplay_source_receipts(self):
        observation = ExperienceObservation(
            event_type="minecraft_activity_episode",
            summary="V погибла после опасного боя.",
            source_type="environment_observation",
            source_ref="minecraft:server-a",
            event_id="minecraft-batch-memory-retry",
            details={"source_event_ids": ["session-a:90"]},
            importance=.9, novelty=.8, future_relevance=.9,
        )
        original_create_memory = self.store.create_memory

        def fail_memory_creation(*args, **kwargs):
            raise RuntimeError("temporary storage failure")

        self.store.create_memory = fail_memory_creation
        engine = ExperienceEngine(
            self.store,
            lambda request: ExperienceJudgement(
                keep_event=True, create_memory=True, memory_type="episode",
                title="Опасная схватка", summary="V погибла в опасной схватке.",
                content="Во время боя V погибла, и этот эпизод следует помнить.",
                confidence=.9, significance=.9,
            ),
        )
        with self.assertRaises(RuntimeError):
            engine.process(observation)
        self.assertEqual(self.store.get_processed_external_event_ids(["session-a:90"]), set())
        self.store.create_memory = original_create_memory

        retry = ExperienceEngine(
            self.store,
            lambda request: ExperienceJudgement(
                keep_event=True, create_memory=True, memory_type="episode",
                title="Опасная схватка", summary="V погибла в опасной схватке.",
                content="Во время боя V погибла, и этот эпизод следует помнить.",
                confidence=.9, significance=.9,
            ),
        ).process(observation)
        self.assertEqual(retry.status, "memory_created")
        receipts = self.store.list_external_event_receipts()
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0]["experience_event_id"], "minecraft-batch-memory-retry")
        self.assertEqual(receipts[0]["disposition"], "memory_created")

    def test_invalid_reviewer_decision_is_rejected_without_writing(self):
        engine = ExperienceEngine(
            self.store,
            lambda request: {"keep_event": "yes", "create_memory": False},
        )
        result = engine.process(self.high_signal)
        self.assertEqual(result.status, "review_failed")
        self.assertEqual(self.store.list_events(), [])

    def test_reviewer_exception_does_not_break_the_pipeline_or_write_data(self):
        def broken_reviewer(_request):
            raise RuntimeError("model unavailable")

        result = ExperienceEngine(self.store, broken_reviewer).process(self.high_signal)
        self.assertEqual(result.status, "review_failed")
        self.assertIn("RuntimeError", result.reason)
        self.assertEqual(self.store.list_events(), [])

    def test_invalid_entity_reference_is_reported_without_persistence(self):
        observation = ExperienceObservation(
            event_type="meeting", summary="Unknown participant",
            source_type="environment_observation", entities=("missing-entity",),
            importance=1, novelty=1, future_relevance=1,
        )
        engine = ExperienceEngine(
            self.store,
            lambda request: ExperienceJudgement(keep_event=True),
        )
        result = engine.process(observation)
        self.assertEqual(result.status, "invalid_entity")
        self.assertEqual(self.store.list_events(), [])


if __name__ == "__main__":
    unittest.main()
