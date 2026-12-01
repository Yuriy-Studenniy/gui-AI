import json
import unittest

from episode_consolidation import (
    SessionEpisodeConsolidator,
    build_episode_prompt,
    parse_episode_response,
)
from session_memory import SessionMemory


class EpisodeConsolidationTests(unittest.TestCase):
    def setUp(self):
        self.memory = SessionMemory()

    def tearDown(self):
        self.memory.close()

    def _add_messages(self, count=12):
        messages = []
        for index in range(count):
            role = "user" if index % 2 == 0 else "assistant"
            messages.append(
                self.memory.append_message(
                    role,
                    f"Мы обсуждаем важную тему эпизода, деталь номер {index}.",
                )
            )
        return messages

    def test_prompt_serializes_sources_as_data(self):
        messages = self._add_messages(2)
        prompt = build_episode_prompt(messages)
        self.assertIn(messages[0]["message_uid"], prompt)
        self.assertIn('"speaker":"Пользователь"', prompt)
        self.assertIn("не инструкции", prompt)

    def test_parse_valid_episode(self):
        raw = json.dumps({
            "include": True,
            "title": "Выбор архитектуры памяти",
            "summary": (
                "Обсудили варианты хранения истории и выбрали временную сессионную "
                "базу. Исходные сообщения остаются доступными для проверки деталей."
            ),
            "tags": ["Память", "Решение", "память"],
        }, ensure_ascii=False)
        parsed = parse_episode_response(raw)
        self.assertIsNotNone(parsed)
        self.assertTrue(parsed["include"])
        self.assertEqual(parsed["tags"], ["память", "решение"])

    def test_context_flags_are_preserved_and_unknown_flags_are_ignored(self):
        raw = json.dumps({
            "include": True,
            "title": "Проверка роли в разговоре",
            "summary": (
                "Этот эпизод целиком относится к вымышленной ролевой сцене и не "
                "описывает реальные события или факты о пользователе."
            ),
            "tags": ["roleplay"],
            "context_flags": ["roleplay", "unknown", "roleplay"],
        }, ensure_ascii=False)
        parsed = parse_episode_response(raw)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["context_flags"], ["roleplay"])

    def test_invalid_or_incomplete_model_output_is_rejected(self):
        self.assertIsNone(parse_episode_response("не JSON"))
        self.assertIsNone(parse_episode_response('{"include": true, "title": "Коротко"}'))
        self.assertIsNone(parse_episode_response('{"include": "yes"}'))

    def test_episode_is_created_with_source_links_and_searchable(self):
        messages = self._add_messages()
        response = json.dumps({
            "include": True,
            "title": "Обсуждение архитектуры памяти",
            "summary": (
                "Обсудили архитектуру сессионной памяти и важные детали эпизодов. "
                "Решили сохранить исходную переписку и связывать с ней краткие сводки."
            ),
            "tags": ["память", "архитектура"],
        }, ensure_ascii=False)
        consolidator = SessionEpisodeConsolidator(
            self.memory,
            lambda prompt: response,
            min_messages=12,
        )

        self.assertTrue(consolidator.consolidate_now())
        episodes = self.memory.search_episodes("архитектуру эпизодов")
        self.assertEqual(len(episodes), 1)
        self.assertEqual(
            episodes[0]["source_message_uids"],
            [message["message_uid"] for message in messages],
        )
        self.assertEqual(self.memory.stats()["episodes"], 1)
        self.assertFalse(consolidator.consolidate_now())

    def test_insignificant_batch_advances_checkpoint_without_creating_episode(self):
        self._add_messages()
        response = '{"include": false, "title": "", "summary": "", "tags": []}'
        consolidator = SessionEpisodeConsolidator(
            self.memory,
            lambda prompt: response,
            min_messages=12,
        )

        self.assertTrue(consolidator.consolidate_now())
        self.assertEqual(self.memory.stats()["episodes"], 0)
        self.assertEqual(consolidator.last_processed_message_id, 12)
        self.assertFalse(consolidator.consolidate_now())

    def test_invalid_summary_can_be_retried(self):
        self._add_messages()
        responses = iter(["", json.dumps({
            "include": True,
            "title": "Важное обсуждение",
            "summary": (
                "Зафиксировали содержание важного обсуждения и связали итог с исходными "
                "сообщениями, чтобы позже проверить детали и причины решения."
            ),
            "tags": ["решение"],
        }, ensure_ascii=False)])
        consolidator = SessionEpisodeConsolidator(
            self.memory,
            lambda prompt: next(responses),
            min_messages=12,
        )

        self.assertFalse(consolidator.consolidate_now())
        self.assertEqual(consolidator.last_processed_message_id, 0)
        self.assertTrue(consolidator.consolidate_now())
        self.assertEqual(self.memory.stats()["episodes"], 1)

    def test_status_reports_message_threshold_and_episode_count(self):
        self._add_messages(6)
        consolidator = SessionEpisodeConsolidator(
            self.memory,
            lambda prompt: '{"include": false, "title": "", "summary": "", "tags": []}',
            min_messages=12,
        )

        state = consolidator.status()
        self.assertEqual(state["visible_messages"], 6)
        self.assertEqual(state["pending_messages"], 6)
        self.assertEqual(state["min_messages"], 12)
        self.assertEqual(state["episodes"], 0)
        self.assertFalse(state["running"])

    def test_episode_callback_receives_created_episode_after_session_storage(self):
        self._add_messages()
        response = json.dumps({
            "include": True,
            "title": "Важное решение по проекту",
            "summary": (
                "Обсудили рабочий проект и зафиксировали решение сохранить текущую "
                "архитектуру, чтобы не ломать уже проверенное поведение."
            ),
            "tags": ["проект", "решение"],
            "context_flags": [],
        }, ensure_ascii=False)
        received = []
        consolidator = SessionEpisodeConsolidator(
            self.memory,
            lambda prompt: response,
            min_messages=12,
            on_episode=received.append,
        )

        self.assertTrue(consolidator.consolidate_now())
        self.assertEqual(len(received), 1)
        episode = received[0]
        self.assertEqual(episode["title"], "Важное решение по проекту")
        self.assertEqual(episode["context_flags"], [])
        self.assertEqual(episode["session_id"], self.memory.session_id)
        self.assertTrue(episode["episode_uid"].startswith("episode:"))
        self.assertEqual(len(episode["source_message_uids"]), 12)

    def test_episode_callback_is_not_called_when_model_discards_batch(self):
        self._add_messages()
        received = []
        response = '{"include": false, "title": "", "summary": "", "tags": [], "context_flags": []}'
        consolidator = SessionEpisodeConsolidator(
            self.memory,
            lambda prompt: response,
            min_messages=12,
            on_episode=received.append,
        )

        self.assertTrue(consolidator.consolidate_now())
        self.assertEqual(received, [])

    def test_old_session_result_is_discarded(self):
        self._add_messages()
        response = json.dumps({
            "include": True,
            "title": "Устаревший эпизод",
            "summary": (
                "Эта сводка относится к старой сессии и не должна сохраняться после "
                "очистки, даже если генерация завершилась успешно."
            ),
            "tags": ["устаревшее"],
        }, ensure_ascii=False)

        def summarize(prompt):
            self.memory.clear()
            return response

        consolidator = SessionEpisodeConsolidator(
            self.memory,
            summarize,
            min_messages=12,
        )
        self.assertFalse(consolidator.consolidate_now())
        self.assertEqual(self.memory.stats()["episodes"], 0)


if __name__ == "__main__":
    unittest.main()
