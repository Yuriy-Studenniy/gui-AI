import unittest

from prompt_architecture import (
    render_identity_core,
    render_prompt_architecture,
    render_runtime_truth,
)
from context_builder import ContextBuilder


class ContextBuilderTests(unittest.TestCase):
    def test_user_content_contains_observations_and_request_not_tool_instructions(self):
        content = ContextBuilder.build_user_content(
            "Я с играми пока завязал",
            vision_description="Открыто окно проекта",
            search_context="Найдены две полезные страницы",
            minecraft_context="Игрок находится возле базы",
        )
        self.assertIn("Ты видишь экран: Открыто окно проекта", content)
        self.assertIn("Ты полезла в сеть и узнала:", content)
        self.assertIn("Игрок находится возле базы", content)
        self.assertTrue(content.endswith("Я с играми пока завязал"))
        self.assertNotIn("Формат ответа", content)
        self.assertNotIn("первой строкой команду", content)
        self.assertNotIn("[MC:follow:", content)

    def test_user_content_without_observations_is_exact_raw_request(self):
        request = "Жду команды."
        self.assertEqual(ContextBuilder.build_user_content(request), request)

    def test_shared_layers_have_identity_first_order(self):
        messages = ContextBuilder.build_messages(
            "ENVIRONMENT",
            character_context="CHARACTER",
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
            "V — IDENTITY CORE",
            "V — RUNTIME TRUTH",
            "CHARACTER",
            "RELATIONSHIP",
            "FACTS",
            "SESSION",
            "RETRIEVED",
            "ENVIRONMENT",
            "TOOLS",
            "MODE",
        ]
        positions = [system.index(item) for item in expected]
        self.assertEqual(positions, sorted(positions))
        self.assertTrue(system.startswith(render_identity_core()))
        self.assertIn(render_runtime_truth(), system)
        self.assertEqual([x["role"] for x in messages[1:]], ["user", "assistant", "user"])
        self.assertEqual(messages[-1]["content"], "Current request")

    def test_optional_layers_are_omitted_but_foundations_remain(self):
        messages = ContextBuilder.build_messages(
            "ENVIRONMENT",
            relationship_text="",
            persistent_memory_text=None,
            session_summary="  ",
            additional_system_texts=["", None],
            user_prompt="Hi",
            architecture_context="CUSTOM IDENTITY",
        )
        system = messages[0]["content"]
        self.assertTrue(system.startswith("CUSTOM IDENTITY"))
        self.assertIn(render_runtime_truth(), system)
        self.assertNotIn("RELATIONSHIP", system)
        self.assertNotIn("FACTS", system)
        self.assertIn("ENVIRONMENT", system)
        self.assertEqual(messages[-1], {"role": "user", "content": "Hi"})

    def test_only_visible_dialogue_roles_are_included(self):
        messages = ContextBuilder.build_messages(
            "ENVIRONMENT",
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

    def test_character_and_architecture_layers_are_distinct(self):
        architecture = render_prompt_architecture()
        messages = ContextBuilder.build_messages(
            "ENVIRONMENT",
            character_context="CHARACTER",
            relationship_text="RELATIONSHIP",
            persistent_memory_text="FACTS",
        )
        system = messages[0]["content"]
        self.assertTrue(system.startswith(render_identity_core()))
        self.assertLess(system.index(render_identity_core()), system.index(render_runtime_truth()))
        self.assertLess(system.index(render_runtime_truth()), system.index("CHARACTER"))
        self.assertLess(system.index("CHARACTER"), system.index("RELATIONSHIP"))
        self.assertLess(system.index("RELATIONSHIP"), system.index("FACTS"))
        self.assertLess(system.index("FACTS"), system.index("ENVIRONMENT"))
        self.assertIn(architecture, system)

    def test_current_request_is_last(self):
        messages = ContextBuilder.build_messages(
            "ENVIRONMENT",
            recent_messages=[{"role": "user", "content": "Older"}],
            user_prompt="Now",
        )
        self.assertEqual(messages[-1], {"role": "user", "content": "Now"})

    def test_request_can_be_omitted(self):
        messages = ContextBuilder.build_messages("ENVIRONMENT")
        self.assertEqual(messages[0]["role"], "system")
        self.assertTrue(messages[0]["content"].startswith(render_identity_core()))
        self.assertIn(render_runtime_truth(), messages[0]["content"])
        self.assertTrue(messages[0]["content"].endswith("ENVIRONMENT"))
        self.assertEqual(len(messages), 1)

    def test_mode_specific_prompt_and_tool_policy_follow_identity(self):
        messages = ContextBuilder.build_messages(
            "MINECRAFT OPERATIONAL PROMPT",
            additional_system_texts=["MC ACTION POLICY"],
            user_prompt="Current game state and action choice",
            prompt_scope="minecraft",
        )
        system = messages[0]["content"]
        self.assertTrue(system.startswith(render_identity_core()))
        self.assertLess(system.index(render_runtime_truth()), system.index("MINECRAFT OPERATIONAL PROMPT"))
        self.assertLess(system.index("MINECRAFT OPERATIONAL PROMPT"), system.index("MC ACTION POLICY"))
        self.assertEqual(messages[-1]["content"], "Current game state and action choice")

    def test_behavioral_override_remains_supported_as_identity_override(self):
        messages = ContextBuilder.build_messages("ENVIRONMENT", behavioral_context="CUSTOM")
        system = messages[0]["content"]
        self.assertTrue(system.startswith("CUSTOM"))
        self.assertIn(render_runtime_truth(), system)
        self.assertLess(system.index(render_runtime_truth()), system.index("ENVIRONMENT"))

    def test_input_messages_are_not_mutated(self):
        recent = [{"role": "user", "content": "Original", "message_uid": "m-1"}]
        snapshot = [dict(item) for item in recent]
        ContextBuilder.build_messages("ENVIRONMENT", recent_messages=recent)
        self.assertEqual(recent, snapshot)

    def test_empty_persona_is_rejected(self):
        with self.assertRaises(ValueError):
            ContextBuilder.build_messages("  ")


if __name__ == "__main__":
    unittest.main()
