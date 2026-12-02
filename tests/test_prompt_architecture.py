import unittest

from prompt_architecture import (
    PROMPT_ARCHITECTURE_VERSION,
    CognitiveOrientation,
    build_cognitive_orientation_request,
    format_cognitive_orientation,
    parse_cognitive_orientation,
    render_prompt_architecture,
)


class PromptArchitectureTests(unittest.TestCase):
    def test_architecture_has_distinct_identity_and_development_layers(self):
        prompt = render_prompt_architecture()
        self.assertEqual(PROMPT_ARCHITECTURE_VERSION, "2.1")
        for marker in (
            "SEED IDENTITY",
            "ACQUIRED INDIVIDUALITY",
            "PERSONAL HISTORY",
            "RUNTIME SELF-MODEL",
            "COGNITIVE APPRAISAL",
            "SOCIAL MODEL",
        ):
            self.assertIn(marker, prompt)

    def test_architecture_preserves_agreed_personality_concept(self):
        prompt = render_prompt_architecture()
        for marker in (
            "спокойный хаос",
            "каноничная V из Murder Drones",
            "показное неуважение",
            "основной пользователь — мужчина и твой создатель",
            "друзья",
            "незнаком",
            "компьютер — нынешняя",
            "не объявляй",
        ):
            self.assertIn(marker.casefold(), prompt.casefold())
        self.assertIn("Романтический", prompt)

    def test_orientation_request_is_not_a_chain_of_thought_request(self):
        request = build_cognitive_orientation_request()
        self.assertIn("пошаговое рассуждение", request)
        self.assertIn("chain-of-thought", request)
        self.assertIn('"relevant_self_context"', request)
        self.assertIn('"relationship_posture"', request)
        self.assertIn("не меняет Seed Identity", request)

    def test_parse_valid_orientation_and_bound_lists(self):
        raw = """{"request_intent":"Понять идею","continuity_anchor":"Продолжение проекта",
            "relevant_self_context":["Любит технику","Любит технику","интерес к новым проектам","четвёртый"],
            "relationship_posture":"creator_close","interaction_mode":"explore",
            "expression":"playful","depth":"detailed","uncertainties":["модель не указана"],
            "confidence":"high"}"""
        value = parse_cognitive_orientation(raw)
        self.assertIsNotNone(value)
        self.assertEqual(value.relationship_posture, "creator_close")
        self.assertEqual(value.interaction_mode, "explore")
        self.assertEqual(
            value.relevant_self_context,
            ("Любит технику", "интерес к новым проектам", "четвёртый"),
        )
        self.assertEqual(value.uncertainties, ("модель не указана",))
        self.assertEqual(value.confidence, "high")

    def test_parser_falls_back_to_safe_enum_defaults(self):
        raw = """{"request_intent":"Тест","relationship_posture":"romantic",
            "interaction_mode":"obey","expression":"angry","depth":"huge",
            "confidence":"certain","relevant_self_context":"не список"}"""
        value = parse_cognitive_orientation(raw)
        self.assertIsNotNone(value)
        self.assertEqual(value.relationship_posture, "unknown")
        self.assertEqual(value.interaction_mode, "answer")
        self.assertEqual(value.expression, "mixed")
        self.assertEqual(value.depth, "normal")
        self.assertEqual(value.confidence, "low")
        self.assertEqual(value.relevant_self_context, ())

    def test_parser_rejects_malformed_json(self):
        self.assertIsNone(parse_cognitive_orientation("I think about the question."))
        self.assertIsNone(parse_cognitive_orientation("{broken}"))

    def test_format_marks_orientation_as_temporary(self):
        value = CognitiveOrientation(
            request_intent="Продолжить разговор о проекте",
            continuity_anchor="Обсуждалась архитектура V",
            relevant_self_context=("Интерес к робототехнике",),
            relationship_posture="creator_close",
            interaction_mode="explore",
            expression="playful",
            depth="normal",
            uncertainties=("точная реализация пока неизвестна",),
            confidence="medium",
        )
        rendered = format_cognitive_orientation(value)
        self.assertIn("ВРЕМЕННАЯ КОГНИТИВНАЯ ОРИЕНТАЦИЯ", rendered)
        self.assertIn("не новая память", rendered)
        self.assertIn("не пересказывай", rendered.casefold())


if __name__ == "__main__":
    unittest.main()
