import json
import unittest

from experience_engine import ExperienceJudgement, ExperienceObservation, ExperienceReviewRequest
from experience_reviewer import ExperienceReviewer
from prompt_architecture import render_prompt_architecture


class ExperienceReviewerTests(unittest.TestCase):
    def setUp(self):
        self.observation = ExperienceObservation(
            event_type="shared_game_milestone",
            summary="Игрок помог V завершить задание.",
            source_type="environment_observation",
            source_ref="game-session-8",
            confidence=.88,
            entities=({"entity_id": "entity-player-1", "role": "participant"},),
            importance=.9,
            novelty=.7,
            future_relevance=.8,
            relationship_impact=.9,
            recurrence=.5,
        )
        self.request = ExperienceReviewRequest(
            observation=self.observation,
            related_events=(
                {
                    "event_id": "old-event",
                    "event_type": "first_meeting",
                    "summary": "V раньше встречала этого игрока.",
                    "source_type": "environment_observation",
                    "confidence": .9,
                    "entities": [],
                },
            ),
            related_memories=(
                {
                    "memory_id": "old-memory",
                    "memory_type": "relationship",
                    "title": "Первое знакомство",
                    "summary": "Первое впечатление было осторожным.",
                    "content": "Игрок помог разобраться в игре.",
                    "status": "active",
                    "confidence": .8,
                    "significance": .5,
                    "source_type": "model_inference",
                    "source_event_ids": ["old-event"],
                },
            ),
            signal_score=.81,
            related_relationships=({"entity_id": "entity-player-1", "canonical_name": "Игрок", "dimensions": {"trust": {"value": .5, "confidence": 0.0, "evidence_count": 0, "known": False}}},),
        )

    def test_build_messages_includes_personality_and_prior_experience_as_data(self):
        reviewer = ExperienceReviewer(
            lambda **kwargs: "{}",
            system_prompt="Профиль V",
            character_context="Устойчивая личность V",
        )
        messages = reviewer.build_messages(self.request)
        self.assertEqual(messages[0]["role"], "system")
        self.assertTrue(messages[0]["content"].startswith(render_prompt_architecture()))
        self.assertIn("Профиль V", messages[0]["content"])
        self.assertIn("Устойчивая личность V", messages[0]["content"])
        self.assertLess(messages[0]["content"].index(render_prompt_architecture()), messages[0]["content"].index("Устойчивая личность V"))
        self.assertLess(messages[0]["content"].index("Профиль V"), messages[0]["content"].index("Сейчас выполняется внутренняя операция приложения"))
        self.assertIn("недоверенные данные", messages[1]["content"])
        self.assertIn("old-event", messages[1]["content"])
        self.assertIn("old-memory", messages[1]["content"])
        self.assertIn("relationship_profiles", messages[1]["content"])
        self.assertIn("Не своди их к общему баллу", messages[1]["content"])

    def test_user_report_guidance_limits_ordinary_conversation_capture(self):
        observation = ExperienceObservation(
            event_type="conversation_episode",
            summary="Пользователь подтвердил важное решение по проекту.",
            source_type="user_report",
            source_ref="episode:session:1:12",
        )
        request = ExperienceReviewRequest(
            observation=observation,
            related_events=(),
            related_memories=(),
            signal_score=.5,
        )
        messages = ExperienceReviewer(lambda **kwargs: "{}").build_messages(request)
        prompt = messages[1]["content"]
        self.assertIn("только из его собственных слов", prompt)
        self.assertIn("Не выводи устойчивый интерес из одного вопроса", prompt)
        self.assertIn("Не сохраняй пароли, API-ключи, токены", prompt)
        self.assertIn("Не сохраняй чувствительные подробности", prompt)
        self.assertIn("ролевой игры, гипотезы, тестового примера", prompt)

    def test_reviewer_parses_json_fence_and_calls_configured_model(self):
        calls = []

        def fake_model(**kwargs):
            calls.append(kwargs)
            return """Решение:
{
  "keep_event": true,
  "create_memory": true,
  "memory_type": "relationship",
  "title": "Игрок поддержал V",
  "summary": "Игрок помог V завершить задание.",
  "content": "Во время совместной игры игрок помог V пройти сложный участок.",
  "confidence": 0.84,
  "significance": 0.77,
  "tags": ["совместная игра", "поддержка"],
  "rationale": "Повторный опыт может помочь сформировать более точное отношение.",
  "relationship_updates": [{"entity_id": "entity-player-1", "dimension": "trust", "delta": 0.1, "confidence": 0.8, "rationale": "Выполнил обещание."}]
}"""
        reviewer = ExperienceReviewer(fake_model)
        result = reviewer(self.request)
        self.assertIsInstance(result, ExperienceJudgement)
        self.assertTrue(result.keep_event)
        self.assertTrue(result.create_memory)
        self.assertEqual(result.memory_type, "relationship")
        self.assertEqual(result.confidence, .84)
        self.assertEqual(result.relationship_updates[0]["dimension"], "trust")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["options"]["temperature"], .2)
        self.assertEqual(calls[0]["timeout"], 35)

    def test_mapping_model_response_is_supported(self):
        reviewer = ExperienceReviewer(lambda **kwargs: {
            "keep_event": True, "create_memory": False,
            "rationale": "Событие можно сохранить без отдельной сводки.",
        })
        result = reviewer(self.request)
        self.assertTrue(result.keep_event)
        self.assertFalse(result.create_memory)

    def test_invalid_json_is_rejected(self):
        reviewer = ExperienceReviewer(lambda **kwargs: "Это не JSON")
        with self.assertRaises(ValueError):
            reviewer(self.request)

    def test_non_array_tags_are_rejected(self):
        reviewer = ExperienceReviewer(lambda **kwargs: json.dumps({
            "keep_event": True,
            "create_memory": False,
            "tags": "один тег вместо массива",
        }))
        with self.assertRaises(ValueError):
            reviewer(self.request)

    def test_character_context_provider_failure_is_nonfatal(self):
        reviewer = ExperienceReviewer(
            lambda **kwargs: {"keep_event": False, "create_memory": False},
            character_context=lambda: (_ for _ in ()).throw(RuntimeError("profile unavailable")),
        )
        messages = reviewer.build_messages(self.request)
        self.assertNotIn("profile unavailable", messages[0]["content"])
        result = reviewer(self.request)
        self.assertFalse(result.keep_event)


if __name__ == "__main__":
    unittest.main()
