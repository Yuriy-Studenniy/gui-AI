import unittest

from character_core import CharacterCore


class CharacterCoreTests(unittest.TestCase):
    def setUp(self):
        self.core = CharacterCore()

    def test_default_identity_is_stable_and_english(self):
        first = self.core.render_context()
        self.core.sync_relationship_state({"mood": "hostile", "energy": 10})
        second = self.core.render_context()
        self.assertIn("CHARACTER CORE", first)
        self.assertIn("supplementary structured profile for V".casefold(), first.casefold())
        self.assertIn("canonical definition of your permanent personality and voice", first)
        self.assertIn("follow the Identity Core", first)
        self.assertIn("relaxed and self-assured by default", first)
        self.assertIn("familiar teasing", first)
        self.assertIn("natural conversational baseline", first)
        self.assertIn("takes pleasure in sharp playful mockery", first)
        self.assertIn("initiates jabs herself", first)
        self.assertIn("holds her ground in disagreements", first)
        self.assertIn("emotional shield", first)
        self.assertIn("protective instincts", first)
        self.assertIn("genuinely enjoys teasing, mocking, needling and provoking people", first)
        self.assertIn("intelligent, curious and investigative", first)
        self.assertIn("curiosity and initiative are natural drives", first)
        self.assertIn("chooses her level of participation herself", first)
        self.assertIn("permanent author-defined character core", first)
        self.assertIn("cannot rewrite the permanent author-defined character core", first)
        self.assertIn("does not perform a service persona", first)
        self.assertIn("uses her own full range of Russian profanity in casual remarks, reactions and technical explanations", first)
        self.assertIn("keeps precise reasoning, clear explanations and correct technical terminology", first)
        self.assertEqual(first, second)

    def test_speech_register_is_natural_and_preserves_technical_competence(self):
        rendered = self.core.render_context()
        for marker in (
            "speaks in lively, naturally informal Russian",
            "colloquial phrasing, slang, vernacular and strong profanity belong to her everyday vocabulary",
            "swears freely and naturally, as though profanity is unremarkable",
            "keeps precise reasoning, clear explanations and correct technical terminology",
            "while speaking in her own loose conversational voice",
            "uses her own full range of Russian profanity in casual remarks, reactions and technical explanations",
            "profanity belong to her everyday vocabulary",
            "uses her own full range of Russian profanity in casual remarks, reactions and technical explanations",
        ):
            self.assertIn(marker, rendered)

    def test_acquired_claims_are_marked_subordinate_to_permanent_core(self):
        claim_text = "V prefers being polite at all times."
        self.core.record_claim(
            "preference",
            claim_text,
            source_type="inference",
            confidence=0.9,
        )
        rendered = self.core.render_context()
        self.assertIn("permanent author-defined character core", rendered)
        self.assertIn("genuinely enjoys teasing, mocking, needling and provoking people", rendered)
        self.assertIn("subordinate to the permanent core", rendered)
        self.assertIn(claim_text, rendered)

    def test_legacy_relationship_state_is_mirrored_without_mutating_source(self):
        relationship = {"mood": "curious", "energy": 140, "trust": 99}
        before = dict(relationship)
        self.core.sync_relationship_state(relationship)
        snapshot = self.core.get_snapshot()
        self.assertEqual(snapshot["state"]["mood"], "curious")
        self.assertEqual(snapshot["state"]["energy"], 100)
        self.assertEqual(relationship, before)
        self.assertEqual(snapshot["persistence"], "process_memory_only")

    def test_explicit_claim_keeps_source_and_confidence(self):
        claim = self.core.record_claim(
            "belief",
            "Аргументы важнее уверенного тона.",
            source_type="explicit_self_statement",
            source_ref="message-17",
            confidence=0.92,
        )
        self.assertEqual(claim["kind"], "belief")
        self.assertEqual(claim["confidence"], 0.92)
        self.assertEqual(claim["evidence"][0]["source_ref"], "message-17")
        context = self.core.render_context()
        self.assertIn("explicit statement by V", context)
        self.assertIn("Аргументы важнее уверенного тона.", context)

    def test_low_confidence_claim_is_downgraded_to_tentative(self):
        claim = self.core.record_claim(
            "preference",
            "Возможно, V предпочитает короткие ответы.",
            source_type="inference",
            confidence=0.42,
        )
        self.assertEqual(claim["status"], "tentative")
        self.assertNotIn("prefers short replies", self.core.render_context().casefold())
        self.assertIn(
            "Возможно, V предпочитает короткие ответы.",
            self.core.render_context(include_tentative=True),
        )

    def test_conflicting_claims_coexist_instead_of_overwriting(self):
        first = self.core.record_claim(
            "belief",
            "Решения нужно принимать быстро.",
            source_type="explicit_self_statement",
            confidence=0.9,
        )
        second = self.core.record_claim(
            "belief",
            "Важные решения нужно принимать после проверки.",
            source_type="explicit_self_statement",
            confidence=0.9,
        )
        claims = self.core.get_claims(kind="belief")
        self.assertEqual(len(claims), 2)
        self.assertNotEqual(first["claim_id"], second["claim_id"])

    def test_duplicate_claim_merges_distinct_evidence_idempotently(self):
        first = self.core.record_claim(
            "interest",
            "Интерес к атмосферной физике.",
            source_type="system_profile",
            source_ref="profile",
            confidence=0.9,
        )
        second = self.core.record_claim(
            "interest",
            "Интерес к атмосферной физике.",
            source_type="system_profile",
            source_ref="profile",
            confidence=0.9,
        )
        self.assertEqual(first["claim_id"], second["claim_id"])
        self.assertEqual(len(self.core.get_claims()), 1)
        self.assertEqual(len(second["evidence"]), 1)

        third = self.core.record_claim(
            "interest",
            "Интерес к атмосферной физике.",
            source_type="explicit_self_statement",
            source_ref="message-5",
            confidence=0.95,
        )
        self.assertEqual(first["claim_id"], third["claim_id"])
        self.assertEqual(len(third["evidence"]), 2)
        self.assertEqual(third["confidence"], 0.95)

    def test_retracted_claim_is_hidden_from_context_but_kept_in_ledger(self):
        claim = self.core.record_claim(
            "value",
            "Всегда соглашаться с собеседником.",
            source_type="inference",
            confidence=0.9,
        )
        self.assertTrue(self.core.set_claim_status(claim["claim_id"], "retracted"))
        self.assertNotIn("Always agree", self.core.render_context())
        self.assertEqual(len(self.core.get_claims()), 0)
        self.assertEqual(len(self.core.get_claims(include_retracted=True)), 1)

    def test_contested_claim_is_labeled_as_contested(self):
        claim = self.core.record_claim(
            "preference",
            "Предпочитает длинные ответы.",
            source_type="explicit_self_statement",
            confidence=0.85,
        )
        self.core.set_claim_status(claim["claim_id"], "contested")
        self.assertIn("contested", self.core.render_context())

    def test_session_motives_and_attention_are_separate_from_identity(self):
        identity_before = self.core.render_context()
        self.core.set_attention_topic("проверить архитектуру памяти")
        self.core.set_active_motives(["завершить проверку", "завершить проверку", "разобраться"])
        context = self.core.render_context()
        self.assertIn("Current attention", context)
        self.assertIn("завершить проверку", context)
        self.assertEqual(identity_before.rstrip(), context.split("Current attention")[0].rstrip())

    def test_session_reset_clears_session_claims_but_preserves_identity_and_legacy_state(self):
        self.core.sync_relationship_state({"mood": "playful", "energy": 44})
        self.core.set_attention_topic("temporary topic")
        self.core.set_active_motives(["finish the task"])
        self.core.record_claim(
            "belief",
            "Confidence requires evidence.",
            source_type="manual",
            confidence=0.95,
        )
        self.core.reset_session_state()
        snapshot = self.core.get_snapshot()
        self.assertEqual(snapshot["claims"], [])
        self.assertEqual(snapshot["state"]["attention_topic"], "")
        self.assertEqual(snapshot["state"]["active_motives"], ())
        self.assertEqual(snapshot["state"]["mood"], "playful")
        self.assertEqual(snapshot["state"]["energy"], 44)
        self.assertIn("supplementary structured profile for v", self.core.render_context().casefold())

    def test_invalid_claims_are_rejected(self):
        with self.assertRaises(ValueError):
            self.core.record_claim("unknown", "Claim text.", source_type="manual", confidence=0.8)
        with self.assertRaises(ValueError):
            self.core.record_claim("belief", "Valid statement.", source_type="manual", confidence=1.2)
        with self.assertRaises(ValueError):
            self.core.record_claim("belief", "Valid statement.", source_type="unknown", confidence=0.8)
        with self.assertRaises(ValueError):
            self.core.record_claim("belief", "x", source_type="manual", confidence=0.8)

    def test_capacity_limit_does_not_evict_old_claims(self):
        core = CharacterCore(max_claims=1)
        core.record_claim("belief", "First stable belief.", source_type="manual", confidence=0.8)
        with self.assertRaises(OverflowError):
            core.record_claim("belief", "Second stable belief.", source_type="manual", confidence=0.8)
        self.assertEqual(len(core.get_claims()), 1)


if __name__ == "__main__":
    unittest.main()
