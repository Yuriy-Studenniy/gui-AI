import unittest

from behavioral_core import render_behavioral_prompt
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
        system = messages[0]["content"]
        expected = [
            "PERSONA",
            "RELATIONSHIP",
            "FACTS",
            "SESSION",
            "RETRIEVED",
            "TOOLS",
            "MODE",
        ]
        positions = [system.index(item) for item in expected]
        self.assertEqual(positions, sorted(positions))
        self.assertTrue(system.endswith(render_behavioral_prompt()))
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
            behavioral_context="",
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

    def test_character_and_behavior_layers_are_distinct(self):
        behavior = render_behavioral_prompt()
        messages = ContextBuilder.build_messages(
            "PERSONA",
            character_context="CHARACTER",
            relationship_text="RELATIONSHIP",
            persistent_memory_text="FACTS",
        )
        system = messages[0]["content"]
        self.assertLess(system.index("PERSONA"), system.index("CHARACTER"))
        self.assertLess(system.index("CHARACTER"), system.index("RELATIONSHIP"))
        self.assertLess(system.index("RELATIONSHIP"), system.index("FACTS"))
        self.assertTrue(system.endswith(behavior))

    def test_current_request_is_last(self):
        messages = ContextBuilder.build_messages(
            "PERSONA",
            recent_messages=[{"role": "user", "content": "Older"}],
            user_prompt="Now",
        )
        self.assertEqual(messages[-1], {"role": "user", "content": "Now"})

    def test_request_can_be_omitted(self):
        messages = ContextBuilder.build_messages("PERSONA")
        self.assertEqual(messages[0]["role"], "system")
        self.assertTrue(messages[0]["content"].startswith("PERSONA\n\n"))
        self.assertTrue(messages[0]["content"].endswith(render_behavioral_prompt()))
        self.assertEqual(len(messages), 1)

    def test_mode_specific_prompt_is_preserved(self):
        messages = ContextBuilder.build_messages(
            "MINECRAFT PERSONA",
            additional_system_texts=["MC ACTION POLICY"],
            user_prompt="Current game state and action choice",
        )
        system = messages[0]["content"]
        self.assertIn("MINECRAFT PERSONA", system)
        self.assertIn("MC ACTION POLICY", system)
        self.assertTrue(system.endswith(render_behavioral_prompt()))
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
