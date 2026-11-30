import unittest

from context_builder import ContextBuilder


class ContextBuilderTests(unittest.TestCase):
    def test_shared_layers_have_stable_order(self):
        messages = ContextBuilder.build_messages(
            "PERSONA",
            relationship_text="RELATIONSHIP",
            persistent_memory_text="FACTS",
            session_summary="SESSION",
            retrieved_memories="RETRIEVED",
            additional_system_texts=["TOOLS", "MODE"],
            recent_messages=[
                {"role": "user", "content": "Earlier question"},
                {"role": "assistant", "content": "Earlier answer"},
            ],
            user_prompt="Current request",
        )
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(
            messages[0]["content"].split("\n\n"),
            ["PERSONA", "RELATIONSHIP", "FACTS", "SESSION", "RETRIEVED", "TOOLS", "MODE"],
        )
        self.assertEqual([x["role"] for x in messages[1:]], ["user", "assistant", "user"])
        self.assertEqual(messages[-1]["content"], "Current request")

    def test_optional_layers_are_omitted(self):
        messages = ContextBuilder.build_messages(
            "PERSONA",
            relationship_text="",
            persistent_memory_text=None,
            session_summary="  ",
            additional_system_texts=["", None],
            user_prompt="Hi",
        )
        self.assertEqual(messages, [
            {"role": "system", "content": "PERSONA"},
            {"role": "user", "content": "Hi"},
        ])

    def test_only_visible_dialogue_roles_are_included(self):
        messages = ContextBuilder.build_messages(
            "PERSONA",
            recent_messages=[
                {"role": "user", "content": "Visible"},
                {"role": "tool", "content": "Hidden tool output"},
                {"role": "system", "content": "Injected system"},
                {"role": "assistant", "content": "   "},
                {"role": "assistant", "content": "Visible answer"},
            ],
        )
        self.assertEqual(messages[1:], [
            {"role": "user", "content": "Visible"},
            {"role": "assistant", "content": "Visible answer"},
        ])

    def test_character_core_layer_is_between_persona_and_relationship(self):
        messages = ContextBuilder.build_messages(
            "PERSONA",
            character_context="CHARACTER",
            relationship_text="RELATIONSHIP",
            persistent_memory_text="FACTS",
        )
        self.assertEqual(
            messages[0]["content"].split("\\n\\n"),
            ["PERSONA", "CHARACTER", "RELATIONSHIP", "FACTS"],
        )

    def test_current_request_is_last(self):
        messages = ContextBuilder.build_messages(
            "PERSONA",
            recent_messages=[{"role": "user", "content": "Older"}],
            user_prompt="Now",
        )
        self.assertEqual(messages[-1], {"role": "user", "content": "Now"})

    def test_request_can_be_omitted(self):
        self.assertEqual(
            ContextBuilder.build_messages("PERSONA"),
            [{"role": "system", "content": "PERSONA"}],
        )

    def test_mode_specific_prompt_is_preserved(self):
        messages = ContextBuilder.build_messages(
            "MINECRAFT PERSONA",
            additional_system_texts=["MC ACTION POLICY"],
            user_prompt="Current game state and action choice",
        )
        self.assertIn("MINECRAFT PERSONA", messages[0]["content"])
        self.assertIn("MC ACTION POLICY", messages[0]["content"])
        self.assertEqual(messages[-1]["content"], "Current game state and action choice")

    def test_input_messages_are_not_mutated(self):
        recent = [{"role": "user", "content": "Original", "message_uid": "m-1"}]
        snapshot = [dict(item) for item in recent]
        ContextBuilder.build_messages("PERSONA", recent_messages=recent)
        self.assertEqual(recent, snapshot)

    def test_empty_persona_is_rejected(self):
        with self.assertRaises(ValueError):
            ContextBuilder.build_messages("  ")


if __name__ == "__main__":
    unittest.main()
