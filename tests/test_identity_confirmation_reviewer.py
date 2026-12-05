import unittest
from datetime import datetime, timezone

from identity_confirmation_reviewer import (IdentityConfirmationDecision, IdentityConfirmationReviewer, identities_explicitly_questioned)
from prompt_architecture import render_prompt_architecture


class IdentityConfirmationReviewerTests(unittest.TestCase):
    def setUp(self):
        self.pending = [
            {
                "pending_id": "pending-raven",
                "entity_id": "entity-raven",
                "observed_alias": "Raven",
                "namespace": "minecraft:server-a",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "question_asked_at": datetime.now(timezone.utc).isoformat(),
            }
        ]

    def test_question_marker_requires_the_unconfirmed_nickname_in_v_response(self):
        resolutions = [
            {"name": "Raven", "entity_id": "entity-raven", "status": "new_unconfirmed"},
            {"name": "Alex", "entity_id": "entity-alex", "status": "matched", "identity_status": "confirmed"},
            {"name": "Shadow", "entity_id": "entity-shadow", "status": "ambiguous"},
            {"name": "Nova", "entity_id": "entity-nova", "status": "matched", "identity_status": "observed_unconfirmed"},
        ]
        self.assertEqual(
            identities_explicitly_questioned(resolutions, "А кто такой Raven?"),
            (("entity-raven", "Raven"),),
        )
        self.assertEqual(
            identities_explicitly_questioned(resolutions, "Кто это?"),
            (),
        )
        self.assertEqual(
            identities_explicitly_questioned(resolutions, "Raven уже знаком, а кто такая Nova？"),
            (("entity-nova", "Nova"),),
        )

    def test_only_runs_for_plausible_clarification_when_pending_exists(self):
        self.assertFalse(IdentityConfirmationReviewer.should_review("Привет, как дела?", self.pending))
        self.assertTrue(IdentityConfirmationReviewer.should_review("Это Алексей", self.pending))
        self.assertTrue(IdentityConfirmationReviewer.should_review("Raven — мой ник", self.pending))
        self.assertFalse(IdentityConfirmationReviewer.should_review("Это Алексей", []))

    def test_short_reply_is_considered_only_when_one_identity_is_pending(self):
        self.assertTrue(IdentityConfirmationReviewer.should_review("Алексей", self.pending))
        two = self.pending + [{
            "pending_id": "pending-shadow", "entity_id": "entity-shadow",
            "observed_alias": "Shadow", "namespace": "minecraft:server-a",
        }]
        self.assertFalse(IdentityConfirmationReviewer.should_review("Алексей", two))

    def test_short_reply_is_not_reviewed_before_v_asks_a_question(self):
        unasked = [dict(self.pending[0], question_asked_at=None)]
        self.assertFalse(IdentityConfirmationReviewer.should_review("Алексей", unasked))
        # Explicit nickname-to-name mapping can still be evaluated without a prior question.
        self.assertTrue(IdentityConfirmationReviewer.should_review("Raven — это Алексей", unasked))

    def test_old_pending_question_does_not_trigger_pronoun_based_cue_review(self):
        old = [dict(self.pending[0], question_asked_at="2020-01-01T00:00:00+00:00")]
        self.assertFalse(IdentityConfirmationReviewer.should_review("Это Алексей", old))
        self.assertTrue(IdentityConfirmationReviewer.should_review("Raven — это Алексей", old))

    def test_old_pending_question_does_not_trigger_short_reply_review(self):
        old = [dict(self.pending[0], question_asked_at="2020-01-01T00:00:00+00:00")]
        self.assertFalse(IdentityConfirmationReviewer.should_review("Алексей", old))
        self.assertTrue(IdentityConfirmationReviewer.should_review("Raven — это Алексей", old))

    def test_explicit_user_confirmation_is_parsed_and_scoped_to_pending_id(self):
        calls = []

        def fake_model(**kwargs):
            calls.append(kwargs)
            return """{
              "confirmed": true,
              "pending_id": "pending-raven",
              "canonical_name": "Алексей Иванов",
              "aliases": ["Лёха", "Alex"],
              "confidence": 0.96,
              "rationale": "Пользователь прямо связал ник Raven с именем Алексей Иванов."
            }"""

        reviewer = IdentityConfirmationReviewer(fake_model, system_prompt="Профиль V")
        result = reviewer.review("Raven — это Алексей Иванов, его зовут Лёха или Alex, он мой друг.", self.pending)
        self.assertIsInstance(result, IdentityConfirmationDecision)
        self.assertTrue(result.confirmed)
        self.assertEqual(result.canonical_name, "Алексей Иванов")
        self.assertEqual(result.aliases, ("Лёха", "Alex"))
        self.assertEqual(result.confidence, .96)
        self.assertEqual(calls[0]["options"]["temperature"], .1)
        self.assertEqual(calls[0]["timeout"], 25)
        self.assertTrue(calls[0]["messages"][0]["content"].startswith(render_prompt_architecture()))
        self.assertIn("Профиль V", calls[0]["messages"][0]["content"])
        self.assertLess(calls[0]["messages"][0]["content"].index(render_prompt_architecture()), calls[0]["messages"][0]["content"].index("Профиль V"))

    def test_unrelated_user_message_does_not_call_model(self):
        calls = []
        reviewer = IdentityConfirmationReviewer(lambda **kwargs: calls.append(kwargs))
        result = reviewer.review("Привет, как дела?", self.pending)
        self.assertFalse(result.confirmed)
        self.assertEqual(calls, [])

    def test_reviewer_can_decline_identity_confirmation(self):
        reviewer = IdentityConfirmationReviewer(lambda **kwargs: {
            "confirmed": False, "rationale": "Пользователь просто упомянул Алексея."
        })
        result = reviewer.review("Алексей сегодня играет с нами.", self.pending)
        self.assertFalse(result.confirmed)

    def test_reviewer_cannot_select_unlisted_pending_identity(self):
        reviewer = IdentityConfirmationReviewer(lambda **kwargs: {
            "confirmed": True, "pending_id": "other-id",
            "canonical_name": "Алексей", "confidence": .99, "aliases": [],
        })
        with self.assertRaises(ValueError):
            reviewer.review("Raven — это Алексей", self.pending)

    def test_low_confidence_does_not_confirm_identity(self):
        reviewer = IdentityConfirmationReviewer(lambda **kwargs: {
            "confirmed": True, "pending_id": "pending-raven",
            "canonical_name": "Алексей", "confidence": .5, "aliases": [],
        })
        result = reviewer.review("Raven — это Алексей", self.pending)
        self.assertFalse(result.confirmed)

    def test_reviewer_cannot_invent_a_name_absent_from_user_message(self):
        reviewer = IdentityConfirmationReviewer(lambda **kwargs: {
            "confirmed": True, "pending_id": "pending-raven",
            "canonical_name": "Алексей Иванов", "aliases": [],
            "confidence": .99, "rationale": "Модель догадалась по контексту.",
        })
        with self.assertRaises(ValueError):
            reviewer.review("Raven — это он", self.pending)

    def test_observed_nickname_cannot_be_reused_as_canonical_name(self):
        reviewer = IdentityConfirmationReviewer(lambda **kwargs: {
            "confirmed": True, "pending_id": "pending-raven",
            "canonical_name": "Raven", "aliases": [],
            "confidence": .99, "rationale": "Повторил тот же ник."
        })
        with self.assertRaises(ValueError):
            reviewer.review("Raven — мой ник", self.pending)

    def test_nickname_claim_does_not_allow_model_to_invent_users_real_name(self):
        reviewer = IdentityConfirmationReviewer(lambda **kwargs: {
            "confirmed": True, "pending_id": "pending-raven",
            "canonical_name": "Пользователь", "aliases": ["Raven"],
            "confidence": .99, "rationale": "Модель решила, что это ник пользователя.",
        })
        with self.assertRaises(ValueError):
            reviewer.review("Raven — мой ник", self.pending)

    def test_reviewer_keeps_only_aliases_explicitly_written_by_user(self):
        reviewer = IdentityConfirmationReviewer(lambda **kwargs: {
            "confirmed": True, "pending_id": "pending-raven",
            "canonical_name": "Алексей", "aliases": ["Лёха", "Неподтверждённый Discord ID"],
            "confidence": .99, "rationale": "Пользователь назвал Алексея и Лёху.",
        })
        result = reviewer.review("Raven — это Алексей, его зовут Лёха.", self.pending)
        self.assertTrue(result.confirmed)
        self.assertEqual(result.aliases, ("Лёха",))

    def test_invalid_confirmation_payload_is_rejected(self):
        reviewer = IdentityConfirmationReviewer(lambda **kwargs: {
            "confirmed": "yes", "pending_id": "pending-raven",
        })
        with self.assertRaises(ValueError):
            reviewer.review("Raven — это Алексей", self.pending)


if __name__ == "__main__":
    unittest.main()
