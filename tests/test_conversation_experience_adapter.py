import unittest

from conversation_experience_adapter import observation_from_session_episode


class ConversationExperienceAdapterTests(unittest.TestCase):
    def _episode(self):
        return {
            "episode_uid": "episode:session-1:1:12",
            "session_id": "session-1",
            "title": "Обсуждение текущего проекта",
            "summary": (
                "Пользователь рассказал о текущем проекте и подтвердил решение "
                "сохранить существующий способ запуска."
            ),
            "source_message_uids": ["message-1", "message-2", "message-2"],
            "tags": ["Проект", "Решение", "проект"],
            "context_flags": [],
            "started_at": "2026-12-02T00:00:00+00:00",
            "ended_at": "2026-12-02T00:05:00+00:00",
        }

    def test_builds_stable_user_report_observation_with_provenance(self):
        observation = observation_from_session_episode(self._episode())

        self.assertEqual(observation.event_type, "conversation_episode")
        self.assertEqual(observation.source_type, "user_report")
        self.assertEqual(observation.event_id, "episode:session-1:1:12")
        self.assertEqual(observation.source_ref, observation.event_id)
        self.assertEqual(observation.context_flags, ())
        self.assertEqual(observation.details["source_message_uids"], ["message-1", "message-2"])
        self.assertEqual(observation.tags, ("проект", "решение"))
        self.assertIn("Пользователь рассказал", observation.summary)

    def test_context_flags_are_forwarded_to_experience_engine(self):
        episode = self._episode()
        episode["context_flags"] = ["roleplay", "quoted", "roleplay"]

        observation = observation_from_session_episode(episode)

        self.assertEqual(observation.context_flags, ("roleplay", "quoted"))

    def test_rejects_episode_without_stable_identity_or_summary(self):
        episode = self._episode()
        episode.pop("episode_uid")
        with self.assertRaises(ValueError):
            observation_from_session_episode(episode)

        episode = self._episode()
        episode["summary"] = " "
        with self.assertRaises(ValueError):
            observation_from_session_episode(episode)


if __name__ == "__main__":
    unittest.main()
